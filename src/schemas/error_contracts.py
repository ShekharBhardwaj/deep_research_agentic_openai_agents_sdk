from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# TODO STEP 1: Define normalized error code/stage taxonomy for all workflow failures.
# TODO STEP 2: Keep error payload structured, bounded, and safe to persist/return.
# TODO STEP 3: Use this contract as the single error shape across orchestration.

ErrorCode = Literal[
    "validation_error",
    "planner_error",
    "research_error",
    "critic_error",
    "writer_error",
    "email_error",
    "storage_error",
    "timeout_error",
    "internal_error",
]

ErrorStage = Literal["input", "planning", "researching", "critiquing", "writing", "emailing", "storage", "system"]


class WorkflowError(BaseModel):
    """Normalized error contract used across orchestration and API responses."""

    model_config = ConfigDict(extra="forbid")

    code: ErrorCode
    stage: ErrorStage
    message: str = Field(..., min_length=1, max_length=1000)
    retryable: bool = Field(default=False)
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
