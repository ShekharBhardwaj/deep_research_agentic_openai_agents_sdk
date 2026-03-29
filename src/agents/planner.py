from __future__ import annotations

import os
from datetime import datetime, timezone

from src.schemas.agent_contracts import ResearchPlan, ResearchQuestion
from src.schemas.input_contracts import ResearchRequest

try:
    from agents import Agent, Runner
except Exception:  # pragma: no cover - fallback path if SDK unavailable
    Agent = None  # type: ignore[assignment]
    Runner = None  # type: ignore[assignment]

# TODO STEP 1: Initialize planner adapter with configurable model.
# TODO STEP 2: Execute planner through Agents SDK when API key is available.
# TODO STEP 3: Return strongly typed ResearchPlan from model output.
# TODO STEP 4: Fallback to deterministic local planning on SDK/runtime failure.
# TODO STEP 5: Keep plan IDs/questions stable for downstream traceability.


class PlannerAgentAdapter:
    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    async def run(self, request: ResearchRequest) -> ResearchPlan:
        if Agent is None or Runner is None or not os.getenv("OPENAI_API_KEY"):
            return self._fallback_plan(request)

        planner = Agent(
            name="Research Planner",
            model=self.model,
            instructions=(
                "You are a planning agent for a deep research workflow. "
                "Break the user prompt into 4-8 concrete research questions. "
                "Assign priority from 1-5. Include concise success criteria."
            ),
            output_type=ResearchPlan,
        )
        prompt = (
            f"User prompt: {request.prompt}\n"
            f"Depth: {request.depth}\n"
            f"Report style: {request.report_style}\n"
            "Return a valid ResearchPlan."
        )
        try:
            result = await Runner.run(planner, prompt, max_turns=4)
            return result.final_output_as(ResearchPlan, raise_if_incorrect_type=True)
        except Exception:
            return self._fallback_plan(request)

    def _fallback_plan(self, request: ResearchRequest) -> ResearchPlan:
        base_questions = [
            "What are the key facts and latest developments about this topic?",
            "What are the main risks, limitations, or controversies?",
            "What practical recommendations can be made for the user?",
        ]
        questions: list[ResearchQuestion] = []
        for idx, text in enumerate(base_questions, start=1):
            questions.append(
                ResearchQuestion(
                    question_id=f"q{idx}",
                    question=f"{text} Topic: {request.prompt}",
                    priority=max(1, 6 - idx),
                    rationale="Fallback planning question.",
                )
            )
        return ResearchPlan(
            plan_id=f"plan_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}",
            topic=request.prompt[:500],
            questions=questions,
            success_criteria=[
                "Collect at least 3 independent sources.",
                "Provide evidence-backed findings.",
                "Clearly state uncertainties and limitations.",
            ],
            created_at=datetime.now(timezone.utc),
        )
