from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class MarketPrice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exchange: str
    ticker: str
    timestamp_utc: datetime

    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    volume: float = Field(ge=0)

    @field_validator("timestamp_utc")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("Timestamp must include timezone information")

        return value.astimezone(timezone.utc)

    @field_validator("exchange", "ticker")
    @classmethod
    def validate_identifiers(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Exchange and ticker cannot be empty")

        return value.upper()

    @model_validator(mode="after")
    def validate_price_range(self):
        if self.low > self.high:
            raise ValueError("Low price cannot exceed high price")

        if not self.low <= self.open <= self.high:
            raise ValueError("Open price must be between low and high")

        if not self.low <= self.close <= self.high:
            raise ValueError("Close price must be between low and high")

        return self