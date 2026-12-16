from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import HttpUrl, field_serializer
from sqlalchemy.types import String, TypeDecorator
from sqlmodel import Field, SQLModel

INPUT_CONTENT_SCHEMA = "content"


class LinkType(TypeDecorator):
    impl = String(2083)

    def process_bind_param(self, value, dialect) -> str:
        return str(value)

    def process_result_value(self, value, dialect) -> HttpUrl:
        if Path(value).exists():
            return Path(value)
        return HttpUrl(value)

    def process_literal_param(self, value, dialect) -> str:
        return str(value)


class InputContent(SQLModel, table=True):
    __tablename__ = "inputcontent"
    __table_args__ = {"schema": INPUT_CONTENT_SCHEMA}

    id: int | None = Field(default=None, primary_key=True)  # Add an ID as primary key
    link: HttpUrl = Field(unique=True, sa_type=LinkType)
    upload_date: date
    already_read: bool = Field(default=False)
    read_priority: int = Field(default=0, ge=0, le=5)
    relevance: int = Field(default=0, ge=0, le=5)
    source: str | None = Field(default=None)

    @field_serializer("link")
    def url_to_string(self, value: HttpUrl) -> str:
        return str(value)

    def get_str_dict(self) -> dict:
        instance_dict = self.model_dump()
        instance_dict["link"] = str(self.link)
        instance_dict["upload_date"] = self.upload_date.isoformat()

        if self.link is None:
            del instance_dict["source"]
        if "id" in instance_dict:
            del instance_dict["id"]

        return instance_dict


class FailedIngestion(SQLModel, table=True):
    __tablename__ = "failedingestion"
    __table_args__ = {"schema": INPUT_CONTENT_SCHEMA}

    id: int | None = Field(default=None, primary_key=True)
    content_id: int = Field(
        unique=True, foreign_key=f"{INPUT_CONTENT_SCHEMA}.inputcontent.id"
    )
    original_link: str
    error_type: str
    error_message: str


class VaultCommit(SQLModel, table=True):
    """Vault git commit pushed from the database, one row per push.

    Bookkeeping only: the vault is derived from the DB (`regen-vault`), this just
    logs which commit was last published from it, so `check-vault-sync` can flag
    a vault that moved without the DB knowing.
    """

    __tablename__ = "vaultcommit"
    __table_args__ = {"schema": INPUT_CONTENT_SCHEMA}

    id: int | None = Field(default=None, primary_key=True)
    sha: str = Field(max_length=40)
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
