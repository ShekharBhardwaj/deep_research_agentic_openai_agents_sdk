from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# TODO STEP 1: Define planner/researcher/critic/writer handoff contracts.
# TODO STEP 2: Enforce strict schema boundaries (extra="forbid") everywhere.
# TODO STEP 3: Add cross-field validators for consistency and traceability.
# TODO STEP 4: Keep IDs and confidence fields stable for orchestration decisions.
# TODO STEP 5: Treat this file as internal stage-to-stage API surface.

IssueSeverity = Literal["low", "medium", "high", "critical"]


class ResearchQuestion(BaseModel):
    """Single research question produced by the planner."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., min_length=1, max_length=64)
    question: str = Field(..., min_length=5, max_length=500)
    priority: int = Field(default=3, ge=1, le=5)
    rationale: str = Field(default="", max_length=500)


class ResearchPlan(BaseModel):
    """Planner output used to drive the research stage."""

    model_config = ConfigDict(extra="forbid")

    plan_id: str = Field(default="", max_length=64)
    topic: str = Field(..., min_length=5, max_length=500)
    questions: list[ResearchQuestion] = Field(default_factory=list, min_length=1)
    success_criteria: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def validate_unique_question_ids(self) -> "ResearchPlan":
        question_ids = [q.question_id for q in self.questions]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError("ResearchPlan.questions contains duplicate question_id values.")
        return self


class EvidenceItem(BaseModel):
    """Atomic evidence produced by the researcher."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(..., min_length=1, max_length=64)
    question_id: str = Field(..., min_length=1, max_length=64)
    claim: str = Field(..., min_length=5, max_length=1000)
    source_url: str = Field(..., min_length=1, max_length=2000)
    source_title: str = Field(..., min_length=1, max_length=300)
    snippet: str = Field(..., min_length=1, max_length=3000)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class ResearcherOutput(BaseModel):
    """Research stage output consumed by critic and writer."""

    model_config = ConfigDict(extra="forbid")

    searched_queries: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    unique_source_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_or_fill_unique_source_count(self) -> "ResearcherOutput":
        unique_count = len({str(item.source_url) for item in self.evidence})
        if self.unique_source_count == 0:
            self.unique_source_count = unique_count
            return self
        if self.unique_source_count != unique_count:
            raise ValueError(
                "unique_source_count must match the deduplicated count from evidence.source_url."
            )
        return self


class CritiqueIssue(BaseModel):
    """Issue raised by critic for quality and factual checks."""

    model_config = ConfigDict(extra="forbid")

    issue_id: str = Field(..., min_length=1, max_length=64)
    severity: IssueSeverity = Field(default="medium")
    message: str = Field(..., min_length=5, max_length=1000)
    question_id: str | None = Field(default=None, max_length=64)
    evidence_id: str | None = Field(default=None, max_length=64)
    requires_reresearch: bool = Field(default=False)


class CriticOutput(BaseModel):
    """Critic assessment for deciding whether to proceed or retry."""

    model_config = ConfigDict(extra="forbid")

    approved: bool = Field(default=False)
    quality_score: int = Field(default=0, ge=0, le=100)
    issues: list[CritiqueIssue] = Field(default_factory=list)
    missing_topics: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_approval_consistency(self) -> "CriticOutput":
        blocking_issue = any(
            issue.severity in {"high", "critical"} and issue.requires_reresearch for issue in self.issues
        )
        if self.approved and blocking_issue:
            raise ValueError(
                "approved cannot be True when high/critical issues require_reresearch=True."
            )
        return self


class ReportSectionDraft(BaseModel):
    """Structured section draft from writer before final assembly."""

    model_config = ConfigDict(extra="forbid")

    heading: str = Field(..., min_length=2, max_length=120)
    content_markdown: str = Field(..., min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)


class WriterOutput(BaseModel):
    """Final writer output ready for return and storage."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=5, max_length=200)
    executive_summary: str = Field(..., min_length=20, max_length=4000)
    sections: list[ReportSectionDraft] = Field(default_factory=list, min_length=1)
    bibliography_urls: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def dedupe_bibliography_urls(self) -> "WriterOutput":
        deduped_urls: list[str] = []
        seen: set[str] = set()
        for url in self.bibliography_urls:
            key = str(url).strip()
            if not key:
                continue
            if key not in seen:
                seen.add(key)
                deduped_urls.append(key)
        self.bibliography_urls = deduped_urls
        return self
