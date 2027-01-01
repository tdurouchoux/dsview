import logging
import os

import logfire
import openai
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel

from dsview.config import ModelConfig

from ..model_provider import (
    DISABLE_NATIVE_BATCH_ENV_VAR,
    BatchJobFailed,
    ModelProvider,
    native_batch_disabled,
    parse_completion_content,
    with_retry,
)
from .openai import OpenAIProvider

logger = logging.getLogger(__name__)

OPENROUTER_HOST = "https://openrouter.ai/api/v1"

BATCH_ENDPOINT = "/v1/chat/completions"
BATCH_TERMINAL_STATUSES = ("completed", "failed", "expired", "cancelled")

# The only routing preferences the batch API accepts
BATCH_PROVIDER_KEYS = {"only", "allow_fallbacks"}


class EmptyStructuredOutput(Exception):
    def __init__(self, model_name: str) -> None:
        super().__init__(f"Model {model_name} returned no structured output.")


class OpenRouterProvider(OpenAIProvider):
    PROVIDER_API_KEY_NAME = "OPENROUTER_API_KEY"

    def __init__(self, model_config: ModelConfig):
        # Skips OpenAIProvider.__init__, which builds its own clients. The key is
        # checked first, so that a missing one raises MissingAPIKey.
        ModelProvider.__init__(self, model_config)

        client_kwargs = {
            "base_url": model_config.host or OPENROUTER_HOST,
            "api_key": os.environ[self.PROVIDER_API_KEY_NAME],
        }
        self.client = OpenAI(**client_kwargs)
        self.async_client = AsyncOpenAI(**client_kwargs)

        logfire.instrument_openai(self.client)
        logfire.instrument_openai(self.async_client)

    def _request_kwargs(
        self, structured_output_class: type[BaseModel] | None = None
    ) -> dict:
        kwargs = self.model_config.model_specific_config

        if structured_output_class is None:
            return kwargs

        # Without it, OpenRouter may route to a host that ignores the schema
        extra_body = kwargs.get("extra_body", {})
        provider = {**extra_body.get("provider", {}), "require_parameters": True}

        return {**kwargs, "extra_body": {**extra_body, "provider": provider}}

    def _check_output(
        self, output, structured_output_class: type[BaseModel] | None = None
    ):
        # Refusal or empty answer: raising makes the call retried
        if structured_output_class is not None and output is None:
            raise EmptyStructuredOutput(self.model_config.chat_model)

        return output

    def _complete(
        self,
        messages: list[dict[str, str]],
        structured_output_class: type[BaseModel] | None = None,
    ) -> str | BaseModel:
        output = super()._complete(messages, structured_output_class)

        return self._check_output(output, structured_output_class)

    async def _async_complete(
        self,
        messages: list[dict[str, str]],
        structured_output_class: type[BaseModel] | None = None,
    ) -> str | BaseModel:
        output = await super()._async_complete(messages, structured_output_class)

        return self._check_output(output, structured_output_class)

    def _build_batch(
        self,
        batch_messages: list[list[dict[str, str]]],
        structured_output_class: type[BaseModel] | None = None,
    ) -> dict:
        body_params = dict(self.model_config.model_specific_config)
        # The SDK merges extra_body into sync requests: do the same here
        body_params.update(body_params.pop("extra_body", {}))
        provider = body_params.pop("provider", {})

        unsupported = set(provider) - BATCH_PROVIDER_KEYS
        if unsupported:
            raise ValueError(
                f"The OpenRouter batch API does not support the provider preferences "
                f"{sorted(unsupported)}. Remove them, or set "
                f"{DISABLE_NATIVE_BATCH_ENV_VAR}=1."
            )

        if structured_output_class is not None:
            # Public way to get the strict schema that chat.completions.parse sends
            tool = openai.pydantic_function_tool(structured_output_class)
            body_params["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": structured_output_class.__name__,
                    "strict": True,
                    "schema": tool["function"]["parameters"],
                },
            }

        batch = {"endpoint": BATCH_ENDPOINT, "model": self.model_config.chat_model}
        if provider:
            batch["provider"] = provider

        # `requests` must be the last key, OpenRouter rejects the batch otherwise
        batch["requests"] = [
            {"custom_id": str(i), "body": {"messages": messages, **body_params}}
            for i, messages in enumerate(batch_messages)
        ]

        return batch

    def _submit_batch(self, batch: dict) -> str:
        # client.batches.create expects an uploaded file, OpenRouter inline requests
        try:
            job = self.client.post("/batches", body=batch, cast_to=object)
        except (openai.BadRequestError, openai.NotFoundError) as error:
            raise ValueError(
                f"OpenRouter rejected the batch for {batch['model']}: {error}. If the "
                f"model has no batch support, set {DISABLE_NATIVE_BATCH_ENV_VAR}=1."
            ) from error

        return job["id"]

    # A job that was just accepted answers 503 "not readable yet" for a while,
    # longer than the SDK's own retries cover
    @with_retry
    def _get_batch(self, path: str, params: dict | None = None) -> dict:
        return self.client.get(
            f"/batches/{path}", cast_to=object, options={"params": params or {}}
        )

    def _parse_batch_results(
        self,
        job_id: str,
        results: list,
        structured_output_class: type[BaseModel] | None = None,
    ):
        params = {}

        while True:
            page = self._get_batch(f"{job_id}/results", params)

            for entry in page["data"]:
                response = entry.get("response")

                if response is None or response.get("status_code") != 200:
                    continue

                choice = response["body"]["choices"][0]

                # Truncated or failed schema enforcement: the output is incomplete
                if choice.get("finish_reason") in ("length", "error"):
                    continue

                results[int(entry["custom_id"])] = parse_completion_content(
                    choice["message"].get("content"), structured_output_class
                )

            if not page["has_more"] or page["next_cursor"] is None:
                return

            params = {"cursor": page["next_cursor"]}

    def batch_send_messages(
        self,
        batch_messages: list[list[dict[str, str]]],
        structured_output_class: type[BaseModel] | None = None,
    ) -> list[str | BaseModel]:
        if native_batch_disabled():
            return super().batch_send_messages(batch_messages, structured_output_class)

        if len(batch_messages) == 0:
            return []

        job_id = self._submit_batch(
            self._build_batch(batch_messages, structured_output_class)
        )

        job = self._poll_batch_job(
            retrieve_fn=lambda: self._get_batch(job_id),
            is_done=lambda job: job["status"] in BATCH_TERMINAL_STATUSES,
            completed_count=lambda job: (
                job["request_counts"]["completed"] + job["request_counts"]["failed"]
            ),
            total=len(batch_messages),
            desc=f"Batch job {job_id}",
        )

        # An expired job keeps the results of the requests that finished in time
        if job["status"] not in ("completed", "expired"):
            error = job.get("error") or {}
            raise BatchJobFailed(job_id, job["status"], error.get("message"))

        results = [None] * len(batch_messages)
        self._parse_batch_results(job_id, results, structured_output_class)

        return self._fill_batch_fallback(
            results, batch_messages, structured_output_class
        )
