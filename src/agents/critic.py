from __future__ import annotations

import os

from src.schemas.agent_contracts import CriticOutput, CritiqueIssue, ResearchPlan, ResearcherOutput
from src.schemas.input_contracts import ResearchRequest

try:
    from agents import Agent, Runner
except Exception:  # pragma: no cover - fallback path if SDK unavailable
    Agent = None  # type: ignore[assignment]
    Runner = None  # type: ignore[assignment]

# TODO STEP 1: Initialize critic adapter with configurable model.
# TODO STEP 2: Evaluate coverage/quality using model-based critic when available.
# TODO STEP 3: Return strict CriticOutput for orchestration decisions.
# TODO STEP 4: Fallback to deterministic missing-evidence checks.
# TODO STEP 5: Keep issue IDs/severity consistent for retry logic.


class CriticAgentAdapter:
    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    async def run(
        self,
        request: ResearchRequest,
        plan: ResearchPlan,
        research: ResearcherOutput,
    ) -> CriticOutput:
        if Agent is None or Runner is None or not os.getenv("OPENAI_API_KEY"):
            return self._fallback_critique(plan, research)

        critic = Agent(
            name="Research Critic",
            model=self.model,
            instructions=(
                "You are a quality assurance critic for research outputs. "
                "Assess completeness and evidence quality. "
                "Set approved=True only if no blocking issues remain."
            ),
            output_type=CriticOutput,
        )
        prompt = (
            f"Prompt: {request.prompt}\n"
            f"Plan: {plan.model_dump(mode='json')}\n"
            f"Research output: {research.model_dump(mode='json')}\n"
            "Return valid CriticOutput."
        )
        try:
            result = await Runner.run(critic, prompt, max_turns=4)
            return result.final_output_as(CriticOutput, raise_if_incorrect_type=True)
        except Exception:
            return self._fallback_critique(plan, research)

    def _fallback_critique(self, plan: ResearchPlan, research: ResearcherOutput) -> CriticOutput:
        issues: list[CritiqueIssue] = []
        covered_qids = {item.question_id for item in research.evidence}
        missing_topics: list[str] = []

        for question in plan.questions:
            if question.question_id not in covered_qids:
                issues.append(
                    CritiqueIssue(
                        issue_id=f"issue_missing_{question.question_id}",
                        severity="high",
                        message=f"No evidence found for question {question.question_id}.",
                        question_id=question.question_id,
                        requires_reresearch=True,
                    )
                )
                missing_topics.append(question.question)

        quality_score = max(0, min(100, 100 - (20 * len(issues))))
        return CriticOutput(
            approved=len(issues) == 0,
            quality_score=quality_score,
            issues=issues,
            missing_topics=missing_topics,
        )
