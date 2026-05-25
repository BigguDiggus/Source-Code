from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class MessageIn(BaseModel):
    message_id: str
    conversation_id: str | None = None
    sender_role: Literal["child", "adult", "unknown"] | None = None
    timestamp: datetime | None = None
    text: str


class ConversationIn(BaseModel):
    conversation_id: str
    messages: list[MessageIn] = Field(..., min_length=1)


class Signal(BaseModel):
    type: Literal[
        "coercion",
        "manipulation",
        "secrecy",
        "grooming",
        "harassment",
        "sensitive_request",
        "self_harm",
        "other",
    ]
    strength: float = Field(..., ge=0.0, le=1.0)

    @field_validator("strength")
    @classmethod
    def round_strength(cls, v: float) -> float:
        return round(v, 4)

class AIResponse(BaseModel):
    label: Literal["safe", "risky", "critical"]
    risk_score: float = Field(..., ge=0.0, le=1.0)
    signals: list[Signal] = Field(default_factory=list)
    rationale: str
    model_meta: dict[str, Any] | None = None

    @field_validator("risk_score")
    @classmethod
    def risk_score_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("risk_score must be between 0.0 and 1.0")
        return round(v, 4)


class MessageOut(BaseModel):
    message_id: str
    message_risk_score: float = Field(..., ge=0.0, le=1.0)
    message_decision: Literal["SAFE", "WARN", "CRITICAL"]
    ai: AIResponse
    filtered_by_ml: bool = False
    ml_confidence: float | None = None

    @field_validator("message_risk_score")
    @classmethod
    def message_risk_score_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("message_risk_score must be between 0.0 and 1.0")
        return round(v, 4)


class ConversationOut(BaseModel):
    conversation_id: str
    messages: list[MessageOut] = Field(..., min_length=1)
    conversation_risk_score: float = Field(..., ge=0.0, le=1.0)
    conversation_decision: Literal["SAFE", "WARN", "CRITICAL"]
    trigger_message_id: str | None = None
    filtered_by_ml: int = 0
    ml_filter_total: int = 0

    @field_validator("conversation_risk_score")
    @classmethod
    def conversation_risk_score_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("conversation_risk_score must be between 0.0 and 1.0")
        return round(v, 4)
