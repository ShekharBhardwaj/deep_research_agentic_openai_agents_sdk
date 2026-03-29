from typing import Literal

from pydantic import BaseModel, EmailStr, Field, field_validator

# TODO STEP 1: Define all user-provided request controls and defaults.
# TODO STEP 2: Constrain values (depth/style/language/source limits) for safety.
# TODO STEP 3: Normalize prompt input and reject low-quality payloads early.
# TODO STEP 4: Keep this module strictly for inbound request contracts only.

Depth = Literal["quick", "standard", "deep"]
ReportStyle = Literal["concise", "summary", "detailed"]
Language = Literal["en", "es", "hi"]


class ResearchRequest(BaseModel):
    """Incoming request payload from UI/API for a research run."""

    prompt: str = Field(
        ...,
        min_length=10,
        max_length=4000,
        description="Research topic or question to investigate.",
    )
    recipient_email: EmailStr = Field(
        ...,
        description="Email address to receive the final report.",
    )
    depth: Depth = Field(
        default="standard",
        description="Requested research depth profile.",
    )
    max_sources: int = Field(
        default=5,
        ge=3,
        le=10,
        description="Maximum number of web sources to gather.",
    )
    report_style: ReportStyle = Field(
        default="summary",
        description="Output report style.",
    )
    language: Language = Field(
        default="en",
        description="Language code for the report output.",
    )
    send_email: bool = Field(
        default=True,
        description="Whether to send the report via email on success.",
    )

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if len(cleaned) < 10:
            raise ValueError("Prompt must be at least 10 characters long.")
        return cleaned



# Backward-compatible alias while other files still import the old name.
InputContracts = ResearchRequest