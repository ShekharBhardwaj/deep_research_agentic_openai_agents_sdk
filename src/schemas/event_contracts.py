from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# TODO STEP 1: Define event taxonomy for run and stage lifecycle streaming.
# TODO STEP 2: Keep event payload lightweight and UI-friendly.
# TODO STEP 3: Use this contract for all progress emissions from workflow runner.

EventType = Literal[
    "run_started",
    "stage_started",
    "stage_progress",
    "stage_completed",
    "stage_failed",
    "run_completed",
    "run_failed",
]

EventStage = Literal["planning", "researching", "critiquing", "writing", "emailing"]


class ProgressEvent(BaseModel):
    """Streaming event contract for UI progress updates."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1, max_length=64)
    event_type: EventType
    stage: EventStage | None = None
    message: str = Field(..., min_length=1, max_length=500)
    progress_pct: int | None = Field(default=None, ge=0, le=100)
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
