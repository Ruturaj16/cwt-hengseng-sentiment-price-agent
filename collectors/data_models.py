from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SocialPost(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    exchange: str
    ticker: str
    post_id: str
    text: str
    timestamp_utc: datetime

    likes: int = Field(default=0, ge=0)
    reposts: int = Field(default=0, ge=0)
    views: int = Field(default=0, ge=0)
    author_followers: int = Field(default=0, ge=0)

    url: Optional[str] = None

    @field_validator("timestamp_utc")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("Timestamp must include timezone information")

        return value.astimezone(timezone.utc)

    @field_validator("source", "exchange", "ticker", "post_id", "text")
    @classmethod
    def validate_required_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("This field cannot be empty")

        return value

    @field_validator("source", "exchange", "ticker")
    @classmethod
    def normalize_identifiers(cls, value: str) -> str:
        return value.upper()