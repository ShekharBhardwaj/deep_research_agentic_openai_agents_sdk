from __future__ import annotations

import os

from src.schemas.agent_contracts import (
    CriticOutput,
    ReportSectionDraft,
    ResearchPlan,
    ResearcherOutput,
    WriterOutput,
)
from src.schemas.input_contracts import ResearchRequest

try:
    from agents import Agent, Runner
except Exception:  # pragma: no cover - fallback path if SDK unavailable
    Agent = None  # type: ignore[assignment]
    Runner = None  # type: ignore[assignment]

# TODO STEP 1: Initialize writer adapter with configurable model.
# TODO STEP 2: Generate structured WriterOutput from plan/research/critique.
# TODO STEP 3: Keep section/evidence traceability in generated content.
# TODO STEP 4: Fallback to deterministic markdown section synthesis.
# TODO STEP 5: Preserve limitations/confidence caveats in output.


class WriterAgentAdapter:
    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    async def run(
        self,
        request: ResearchRequest,
        plan: ResearchPlan,
        research: ResearcherOutput,
        critique: CriticOutput,
    ) -> WriterOutput:
        if Agent is None or Runner is None or not os.getenv("OPENAI_API_KEY"):
            return self._fallback_writer(request, plan, research, critique)

        writer = Agent(
            name="Report Writer",
            model=self.model,
            instructions=(
                "You are a report writer. Build a concise, evidence-based markdown report. "
                "Use the available evidence and include limitations when confidence is low."
            ),
            output_type=WriterOutput,
        )
        prompt = (
            f"Prompt: {request.prompt}\n"
            f"Language: {request.language}; Style: {request.report_style}\n"
            f"Plan: {plan.model_dump(mode='json')}\n"
            f"Research: {research.model_dump(mode='json')}\n"
            f"Critique: {critique.model_dump(mode='json')}\n"
            "Return valid WriterOutput."
        )
        try:
            result = await Runner.run(writer, prompt, max_turns=6)
            output = result.final_output_as(WriterOutput, raise_if_incorrect_type=True)
            return self._sanitize_writer_output(output)
        except Exception:
            return self._fallback_writer(request, plan, research, critique)

    def _fallback_writer(
        self,
        request: ResearchRequest,
        plan: ResearchPlan,
        research: ResearcherOutput,
        critique: CriticOutput,
    ) -> WriterOutput:
        sections: list[ReportSectionDraft] = []

        for question in plan.questions:
            evidence_for_question = [e for e in research.evidence if e.question_id == question.question_id]
            if evidence_for_question:
                bullets = "\n".join([f"- {item.claim}" for item in evidence_for_question[:3]])
                evidence_ids = [item.evidence_id for item in evidence_for_question]
            else:
                bullets = "- No strong evidence was collected for this question."
                evidence_ids = []
            sections.append(
                ReportSectionDraft(
                    heading=self._safe_heading(question.question),
                    content_markdown=bullets,
                    evidence_ids=evidence_ids,
                )
            )

        limitations = [issue.message for issue in critique.issues[:5]]
        bibliography_urls = [item.source_url for item in research.evidence]

        output = WriterOutput(
            title=f"Research Report: {request.prompt[:80]}",
            executive_summary=(
                "This report summarizes researched findings, evidence, and risks for the requested topic. "
                "Findings are based on collected web sources and include explicit limitations."
            ),
            sections=sections or [
                ReportSectionDraft(
                    heading="Findings",
                    content_markdown="- No findings available.",
                    evidence_ids=[],
                )
            ],
            bibliography_urls=bibliography_urls,
            limitations=limitations,
        )
        return self._sanitize_writer_output(output)

    def _sanitize_writer_output(self, output: WriterOutput) -> WriterOutput:
        output.sections = [
            ReportSectionDraft(
                heading=self._safe_heading(section.heading),
                content_markdown=section.content_markdown,
                evidence_ids=section.evidence_ids,
            )
            for section in output.sections
        ]
        return output

    def _safe_heading(self, value: str) -> str:
        text = " ".join(value.strip().split())
        if not text:
            return "Findings"
        if len(text) <= 120:
            return text
        return text[:117].rstrip() + "..."
