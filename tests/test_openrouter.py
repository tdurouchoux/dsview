import asyncio
import json

import httpx
import pytest
from openai import OpenAI
from pydantic import BaseModel
from tenacity import wait_none

from dsview.config import LLMProvider, ModelConfig
from dsview.model_utils import get_model_provider
from dsview.model_utils.model_provider import (
    DISABLE_NATIVE_BATCH_ENV_VAR,
    BatchJobFailed,
    MissingAPIKey,
    ModelProvider,
)
from dsview.model_utils.providers.openrouter import OpenRouterProvider


class Answer(BaseModel):
    answer: str


MESSAGES = [[{"role": "user", "content": str(i)}] for i in range(3)]


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-key")
    monkeypatch.delenv(DISABLE_NATIVE_BATCH_ENV_VAR, raising=False)


def make_config(**model_specific_config) -> ModelConfig:
    return ModelConfig(
        chat_model="vendor/model",
        provider=LLMProvider.OPENROUTER,
        token_limit=1000,
        model_specific_config=model_specific_config,
    )


def completion(content: str, finish_reason: str = "stop") -> dict:
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 0,
        "model": "vendor/model",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content},
            }
        ],
    }


def batch_row(custom_id: int, content: str, finish_reason: str = "stop") -> dict:
    return {
        "custom_id": str(custom_id),
        "response": {"status_code": 200, "body": completion(content, finish_reason)},
        "error": None,
    }


def mock_provider(model_config: ModelConfig, handler) -> OpenRouterProvider:
    provider = get_model_provider(model_config)
    provider.client = OpenAI(
        api_key="fake-key",
        base_url="https://openrouter.test/api/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )

    return provider


def batch_handler(pages: list[list[dict]], submitted: list, status="completed"):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            submitted.append(json.loads(request.content))
            return httpx.Response(202, json={"id": "batch-1"})

        if request.url.path.endswith("/results"):
            page = int(request.url.params.get("cursor", "0"))
            has_more = page + 1 < len(pages)
            return httpx.Response(
                200,
                json={
                    "data": pages[page],
                    "has_more": has_more,
                    "next_cursor": str(page + 1) if has_more else None,
                },
            )

        return httpx.Response(
            200,
            json={
                "id": "batch-1",
                "status": status,
                "request_counts": {"total": 3, "completed": 3, "failed": 0},
                "error": {"message": "bad batch"} if status == "failed" else None,
            },
        )

    return handler


def test_factory():
    assert isinstance(get_model_provider(make_config()), OpenRouterProvider)


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")

    with pytest.raises(MissingAPIKey):
        get_model_provider(make_config())


@pytest.mark.parametrize("structured_output_class", [None, Answer])
def test_require_parameters_only_for_structured_output(structured_output_class):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=completion('{"answer": "ok"}'))

    model_config = make_config(extra_body={"provider": {"only": ["host"]}})
    provider = mock_provider(model_config, handler)
    provider.send_messages(MESSAGES[0], structured_output_class)

    expected = {"only": ["host"]}
    if structured_output_class is not None:
        expected["require_parameters"] = True

    assert sent[0]["provider"] == expected
    assert model_config.model_specific_config == {
        "extra_body": {"provider": {"only": ["host"]}}
    }


def test_native_batch():
    submitted = []
    # Paginated and out of order, with one invalid and one truncated output
    pages = [
        [batch_row(2, '{"answer": "two"}'), batch_row(0, "not json")],
        [batch_row(1, '{"answer": "cut', finish_reason="length")],
    ]
    model_config = make_config(
        temperature=0,
        extra_body={"provider": {"only": ["host"]}, "reasoning": {"effort": "low"}},
    )
    provider = mock_provider(model_config, batch_handler(pages, submitted))
    provider.send_messages = lambda messages, structured_output_class=None: Answer(
        answer=f"fallback {messages[0]['content']}"
    )

    results = provider.batch_send_messages(MESSAGES, Answer)

    assert [result.answer for result in results] == ["fallback 0", "fallback 1", "two"]

    batch = submitted[0]
    assert list(batch) == ["endpoint", "model", "provider", "requests"]
    assert batch["provider"] == {"only": ["host"]}

    body = batch["requests"][0]["body"]
    assert body["temperature"] == 0
    assert body["reasoning"] == {"effort": "low"}
    assert "provider" not in body
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["response_format"]["json_schema"]["schema"]["required"] == ["answer"]


def test_native_batch_waits_for_a_just_accepted_job(monkeypatch):
    monkeypatch.setattr(OpenRouterProvider._get_batch.retry, "wait", wait_none())
    handler = batch_handler([[batch_row(0, "done")]], [])
    reads = []

    def not_readable_yet(request):
        if request.method == "GET":
            reads.append(None)
            if len(reads) <= 3:
                return httpx.Response(503, json={"error": "not readable yet"})

        return handler(request)

    provider = mock_provider(make_config(), not_readable_yet)

    assert provider.batch_send_messages(MESSAGES[:1]) == ["done"]


def test_native_batch_rejects_unsupported_routing():
    model_config = make_config(extra_body={"provider": {"order": ["host"]}})
    provider = get_model_provider(model_config)

    with pytest.raises(ValueError, match="order"):
        provider.batch_send_messages(MESSAGES)


def test_native_batch_failed_job():
    provider = mock_provider(make_config(), batch_handler([[]], [], status="failed"))

    with pytest.raises(BatchJobFailed, match="bad batch"):
        provider.batch_send_messages(MESSAGES)


def test_native_batch_unsupported_model():
    provider = mock_provider(
        make_config(), lambda request: httpx.Response(400, json={"error": "no batch"})
    )

    with pytest.raises(ValueError, match=DISABLE_NATIVE_BATCH_ENV_VAR):
        provider.batch_send_messages(MESSAGES)


@pytest.mark.parametrize("is_async", [False, True])
def test_send_messages_retries(monkeypatch, is_async):
    method = (
        ModelProvider.async_send_messages if is_async else ModelProvider.send_messages
    )
    monkeypatch.setattr(method.retry, "wait", wait_none())
    calls = []

    def answer():
        calls.append(None)
        if len(calls) < 3:
            raise RuntimeError("transient")
        return "ok"

    provider = get_model_provider(make_config())

    if is_async:

        async def complete(messages, structured_output_class=None):
            return answer()

        provider._async_complete = complete
        result = asyncio.run(provider.async_send_messages(MESSAGES[0]))
    else:
        provider._complete = lambda messages, structured_output_class=None: answer()
        result = provider.send_messages(MESSAGES[0])

    assert result == "ok"
    assert len(calls) == 3
