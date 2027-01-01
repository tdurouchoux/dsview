import logging.config
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from functools import cache, partial
from pathlib import Path
from typing import Any, TypeVar, cast

import yaml
from dotenv import load_dotenv
from omegaconf import MISSING, OmegaConf

load_dotenv()


class MissingDirectory(Exception):
    def __init__(self, env_var: str, path: Path):
        super().__init__(
            f"{env_var} directory not found: '{path.resolve()}'. Run from the "
            f"repository root, or set {env_var} (environment or .env) to its location."
        )


def _get_directory(env_var: str, default: str) -> Path:
    """Directory from `env_var`, falling back to `default` (relative to the cwd)."""
    path = Path(os.getenv(env_var, default))

    if not path.is_dir():
        raise MissingDirectory(env_var, path)

    return path


get_conf_dir: Callable[[], Path] = partial(_get_directory, "CONF_DIR", "config")
get_prompt_dir: Callable[[], Path] = partial(_get_directory, "PROMPT_DIR", "prompts")


@cache
def load_config(config_class, conf_file: Path):
    default_config = OmegaConf.structured(config_class)
    file_config = OmegaConf.load(get_conf_dir() / conf_file)
    merged_config = OmegaConf.merge(default_config, file_config)

    return OmegaConf.to_object(merged_config)


class LLMProvider(str, Enum):
    OPENAI = "openai"
    MISTRAL = "mistral"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    OPENROUTER = "openrouter"


class ModelType(Enum):
    DEFAULT = 0
    DESCRIPTION_GENERATION = 1
    ER_CLASSIFICATION = 2
    LINKS_EXTRACTION = 3
    SUMMARY_GENERATION = 4
    TOPICS_EXTRACTION = 5
    SEMANTIC_SCORE = 6
    INDEX = 7
    DIGEST_SUMMARY = 8


@dataclass
class ModelConfig:
    host: str | None = None
    chat_model: str = MISSING
    embedding_model: str | None = None
    provider: LLMProvider = LLMProvider.OPENAI
    token_limit: int = MISSING
    model_specific_config: dict[str, Any] | None = field(default_factory=dict)


@dataclass
class ModelSpecificConfig:
    model_type: ModelType = ModelType.DEFAULT
    model_config: ModelConfig = MISSING


@dataclass
class GlobalModelConfig:
    configs: list[ModelSpecificConfig]


class ModelConfigurationError(Exception):
    def __init__(self, model_type: ModelType):
        super().__init__(
            f"No model configuration was found for model type {model_type}, "
            "and no default model config was found."
            f"Could not determine model configuration."
        )


T = TypeVar("T")

_UNSET = object()


class LazyProxy:
    """Stand-in for a module-level object that defers its construction.

    Wraps a zero-argument loader; the target is built on first attribute
    access and memoized, so importing a module that declares one never
    touches config files or environment variables.
    """

    __slots__ = ("_loader", "_target")

    def __init__(self, loader: Callable[[], object]) -> None:
        object.__setattr__(self, "_loader", loader)
        object.__setattr__(self, "_target", _UNSET)

    def _resolve(self):
        target = object.__getattribute__(self, "_target")
        if target is _UNSET:
            target = object.__getattribute__(self, "_loader")()
            object.__setattr__(self, "_target", target)
        return target

    def __getattr__(self, name: str):
        return getattr(self._resolve(), name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self._resolve(), name, value)

    def __repr__(self) -> str:
        return repr(self._resolve())


def lazy(loader: Callable[[], T]) -> T:
    """Typed lazy module-level global.

    The cast lets call sites keep the loaded type for IDE completion and
    type checking while the value is actually a LazyProxy.
    """
    return cast(T, LazyProxy(loader))


def load_model_config(model_type: ModelType = None) -> ModelConfig:
    if model_type is None:
        model_type = ModelType.DEFAULT

    config_list = load_config(GlobalModelConfig, "model.yaml").configs

    model_config = None

    for model_specific_config in config_list:
        if (
            model_type != ModelType.DEFAULT
            and model_specific_config.model_type == ModelType.DEFAULT
        ):
            model_config = model_specific_config.model_config

        if model_specific_config.model_type.value == model_type.value:
            return model_specific_config.model_config

    if model_config is None:
        raise ModelConfigurationError(model_type)
    return model_config


def lazy_model_config(model_type: ModelType = ModelType.DEFAULT) -> ModelConfig:
    """Lazy counterpart of load_model_config for module-level declarations."""
    return lazy(partial(load_model_config, model_type))


@dataclass
class EvaluationConfig:
    model_config: ModelConfig | None = None
    system_prompt_file: Path | None = None
    user_prompt_file: Path | None = None


def load_evaluation_config(config_file: Path) -> EvaluationConfig:
    default_config = OmegaConf.structured(EvaluationConfig)
    file_config = OmegaConf.load(config_file)

    return OmegaConf.to_object(OmegaConf.merge(default_config, file_config))


@dataclass
class ExtractionConfig:
    tags: dict[str, str]
    content_types: dict[str, str]
    topic_categories: dict[str, str]
    er_jaro_threshold: float


load_extraction_config: Callable[[], ExtractionConfig] = partial(
    load_config, ExtractionConfig, "extraction.yaml"
)


@dataclass
class GithubVault:
    repository: str | None = "${oc.env:VAULT_REPOSITORY,null}"
    username: str | None = "${oc.env:GITHUB_USERNAME,null}"
    email: str | None = "${oc.env:GITHUB_USER_EMAIL,null}"
    token: str | None = "${oc.env:GITHUB_TOKEN,null}"

    def __post_init__(self):
        # `VAULT_REPOSITORY=` disables the git sync when the variable can't be unset
        self.repository = self.repository or None

        if self.repository is not None and self.token is None:
            raise ValueError(
                "When a github vault is enabled, a github token must be provided."
                "GITHUB_TOKEN environment variable is not set."
            )

    @property
    def url(self) -> str:
        return (
            f"https://{self.username}:{self.token}"
            f"@{self.repository.replace('https://', '')}"
        )


@dataclass
class ObsidianConfig:
    vault_path: Path = MISSING
    content_directory: str = "contents"
    topic_directory: str = "topics"
    # Published Quartz vault (e.g. GitHub Pages), distinct from `vault_path`.
    # Shared by anything that links out to the vault - the digest email, and
    # (upcoming) the dashboard.
    vault_base_url: str = MISSING
    github_vault: GithubVault = field(default_factory=GithubVault)


@dataclass
class PostgresConfig:
    host: str | None = "${oc.env:POSTGRES_HOST,null}"
    port: int = 5432
    database: str = "dsview_db"
    user: str | None = "${oc.env:POSTGRES_USER,null}"
    password: str | None = "${oc.env:POSTGRES_PASSWORD,null}"

    def db_uri(self, sqlalchemy: bool = True) -> str:
        return (
            "postgresql"
            + ("+psycopg" if sqlalchemy else "")
            + f"://{self.user}:{self.password}"
            + f"@{self.host}:{self.port}/{self.database}"
        )


class PostgresConfigurationError(Exception):
    pass


@dataclass
class StorageConfig:
    obsidian: ObsidianConfig = field(default_factory=ObsidianConfig)
    # Development only: directory of a SQLite database, used instead of Postgres
    sqlite_dir: Path | None = "${oc.env:SQLITE_DIR,null}"
    postgres: PostgresConfig = field(default_factory=PostgresConfig)


load_storage_config: Callable[[], StorageConfig] = partial(
    load_config, StorageConfig, "storage.yaml"
)


def load_obsidian_config() -> ObsidianConfig:
    return load_storage_config().obsidian


def load_sqlite_dir() -> Path | None:
    return load_storage_config().sqlite_dir


def load_postgres_config() -> PostgresConfig:
    # Raising here keeps `backup` / `restore-db` away from a Postgres database
    # that is still configured in an environment set up to use SQLite.
    if load_sqlite_dir() is not None:
        raise PostgresConfigurationError(
            "Postgres is not used when SQLITE_DIR is set, unset it to use Postgres."
        )

    postgres_config = load_storage_config().postgres

    if None in (postgres_config.host, postgres_config.user, postgres_config.password):
        raise PostgresConfigurationError(
            "No database configured: set POSTGRES_HOST, POSTGRES_USER and "
            "POSTGRES_PASSWORD, or SQLITE_DIR for a local SQLite database."
        )

    return postgres_config


@dataclass
class NotificationConfig:
    smtp_host: str = MISSING
    smtp_port: int = MISSING
    sender_name: str = MISSING
    # Monday (week start) of Issue #1, ISO format (e.g. "2026-08-24") - anchors the
    # sequential issue numbering. OmegaConf structured configs don't support `date`
    # natively, so this stays a str and callers parse it with `date.fromisoformat`.
    first_issue_week_start: str = MISSING
    smtp_user: str | None = "${oc.env:DIGEST_SMTP_USER,null}"
    smtp_password: str | None = "${oc.env:DIGEST_SMTP_PASSWORD,null}"
    email_to: str | None = "${oc.env:DIGEST_EMAIL_TO,null}"
    must_read_limit: int = 5
    must_read_pool_multiplier: int = 5
    resurfaced_limit: int = 5
    new_topics_limit: int = 100


load_notification_config: Callable[[], NotificationConfig] = partial(
    load_config, NotificationConfig, "notification.yaml"
)

notification_config: NotificationConfig = lazy(load_notification_config)


def setup_logger(enable_logfire: bool = False, service_name: str | None = None):
    with open(get_conf_dir() / "logging.yaml") as config_file:
        logging_config = yaml.safe_load(config_file)
    logging.config.dictConfig(logging_config)

    if enable_logfire:
        if service_name is None:
            raise ValueError("service_name must be provided if enable_logfire is True")

        # Imported here rather than at module scope: anything under `model_utils`
        # pulls in its `__init__`, which imports this module back. By call time
        # `dsview.config` is fully initialized, so the cycle never forms.
        import logfire

        from dsview.model_utils.observability import MistralUsageSpanProcessor

        if "PYTEST_VERSION" in os.environ:
            send_to_logfire = False
        elif os.getenv("LOGFIRE_SEND_TO_LOGFIRE"):
            # An explicit argument would take precedence over the variable
            send_to_logfire = None
        else:
            send_to_logfire = "if-token-present"

        logfire.configure(
            console=False,
            send_to_logfire=send_to_logfire,
            service_name=service_name,
            additional_span_processors=[MistralUsageSpanProcessor()],
        )

        logging.getLogger().addHandler(logfire.LogfireLoggingHandler())
