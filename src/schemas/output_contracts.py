from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.agent_contracts import EvidenceItem

# TODO STEP 1: Define outward-facing report/source/finding/email response models.
# TODO STEP 2: Enforce strict response shape and consistency via model validators.
# TODO STEP 3: Keep output contracts stable for UI and API consumers.
# TODO STEP 4: Separate final-output concerns from internal agent contracts.

Confidence = Literal["low", "medium", "high"]
OutputStatus = Literal["completed", "partial", "failed"]


class SourceItem(BaseModel):
    """Normalized source metadata used in final output and citations."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(..., min_length=1, max_length=64)
    url: str = Field(..., min_length=1, max_length=2000)
    title: str = Field(..., min_length=1, max_length=300)
    domain: str = Field(..., min_length=1, max_length=100)
    snippet: str = Field(..., min_length=1, max_length=2000)
    published_at: datetime | None = None


class ResearchFinding(BaseModel):
    """Question-level synthesized finding."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., min_length=1, max_length=64)
    question: str = Field(..., min_length=5, max_length=500)
    short_answer: str = Field(..., min_length=5, max_length=2000)
    confidence: Confidence = Field(default="medium")
    evidence_ids: list[str] = Field(default_factory=list)


class ReportSection(BaseModel):
    """Rendered section in the final report body."""

    model_config = ConfigDict(extra="forbid")

    heading: str = Field(..., min_length=2, max_length=120)
    content_markdown: str = Field(..., min_length=1)


class FinalReport(BaseModel):
    """Final report object shown to users and stored in artifacts."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=5, max_length=200)
    executive_summary: str = Field(..., min_length=20, max_length=4000)
    sections: list[ReportSection] = Field(default_factory=list, min_length=1)
    bibliography_source_ids: list[str] = Field(default_factory=list)
    confidence_notes: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class EmailDeliveryResult(BaseModel):
    """Email notification delivery result."""

    model_config = ConfigDict(extra="forbid")

    attempted: bool = Field(default=False)
    sent: bool = Field(default=False)
    provider_message_id: str | None = Field(default=None, max_length=200)
    error_message: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def validate_delivery_consistency(self) -> "EmailDeliveryResult":
        if self.sent and not self.attempted:
            raise ValueError("sent=True requires attempted=True.")
        if self.sent and self.error_message:
            raise ValueError("error_message must be empty when sent=True.")
        if (not self.sent) and self.attempted and not self.error_message:
            raise ValueError("error_message is required when attempted=True and sent=False.")
        return self


class ResearchOutput(BaseModel):
    """Top-level response contract from the workflow runner."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1, max_length=64)
    status: OutputStatus = Field(default="completed")
    findings: list[ResearchFinding] = Field(default_factory=list)
    sources: list[SourceItem] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    report: FinalReport | None = None
    email: EmailDeliveryResult | None = None
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_status_consistency(self) -> "ResearchOutput":
        if self.status == "completed" and self.report is None:
            raise ValueError("status='completed' requires a report.")
        if self.status == "failed" and self.report is not None:
            raise ValueError("status='failed' must not include a report.")
        return self