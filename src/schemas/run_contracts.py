from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.error_contracts import WorkflowError

# TODO STEP 1: Define run lifecycle states, stage states, and stage identifiers.
# TODO STEP 2: Capture per-stage timing and retry metadata.
# TODO STEP 3: Capture aggregate run metrics for debugging/cost tracking.
# TODO STEP 4: Enforce run-level consistency constraints via validators.
# TODO STEP 5: Use this contract for persisted run metadata artifacts.

RunStatus = Literal["queued", "running", "completed", "partial", "failed"]
StageStatus = Literal["pending", "running", "completed", "failed", "skipped"]
RunStage = Literal["planning", "researching", "critiquing", "writing", "emailing"]


class StageTiming(BaseModel):
    """Per-stage runtime details for observability and debugging."""

    model_config = ConfigDict(extra="forbid")

    stage: RunStage
    status: StageStatus = Field(default="pending")
    retries: int = Field(default=0, ge=0)
    started_at: datetime | None = None
    ended_at: datetime | None = None
    duration_ms: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_timing_consistency(self) -> "StageTiming":
        if self.ended_at and not self.started_at:
            raise ValueError("ended_at requires started_at.")
        if self.started_at and self.ended_at and self.ended_at < self.started_at:
            raise ValueError("ended_at must be greater than or equal to started_at.")
        return self


class RunMetrics(BaseModel):
    """Run-level aggregate metrics used for analytics and tuning."""

    model_config = ConfigDict(extra="forbid")

    total_sources: int = Field(default=0, ge=0)
    total_evidence_items: int = Field(default=0, ge=0)
    quality_score: int | None = Field(default=None, ge=0, le=100)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class RunRecord(BaseModel):
    """Canonical run metadata contract saved alongside artifacts."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1, max_length=64)
    status: RunStatus = Field(default="queued")
    current_stage: RunStage | None = None
    prompt_preview: str = Field(default="", max_length=280)
    recipient_email: str | None = Field(default=None, max_length=320)
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: datetime | None = None
    stage_timings: list[StageTiming] = Field(default_factory=list)
    metrics: RunMetrics = Field(default_factory=RunMetrics)
    last_error: WorkflowError | None = None

    @model_validator(mode="after")
    def validate_run_consistency(self) -> "RunRecord":
        if self.finished_at and self.finished_at < self.started_at:
            raise ValueError("finished_at must be greater than or equal to started_at.")
        if self.status == "failed" and self.last_error is None:
            raise ValueError("status='failed' requires last_error.")
        return self
