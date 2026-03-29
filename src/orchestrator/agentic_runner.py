from __future__ import annotations

import inspect
import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from src.orchestrator.workflow_runner import WorkflowRunner
from src.schemas.agent_contracts import EvidenceItem
from src.schemas.event_contracts import ProgressEvent
from src.schemas.input_contracts import ResearchRequest
from src.schemas.output_contracts import EmailDeliveryResult, FinalReport, ReportSection, ResearchOutput, SourceItem

try:
    from agents import Agent, RunContextWrapper, Runner, WebSearchTool, function_tool, handoff
except Exception:  # pragma: no cover - fallback path if SDK unavailable
    Agent = None  # type: ignore[assignment]
    RunContextWrapper = None  # type: ignore[assignment]
    Runner = None  # type: ignore[assignment]
    WebSearchTool = None  # type: ignore[assignment]
    function_tool = None  # type: ignore[assignment]
    handoff = None  # type: ignore[assignment]

EventSink = Callable[[ProgressEvent], Awaitable[None] | None]


@dataclass
class SharedEvidence:
    question_id: str
    claim: str
    source_url: str
    source_title: str
    snippet: str
    confidence: float = 0.6


@dataclass
class AgenticSharedState:
    topic: str
    plan_markdown: str = ""
    evidence: list[SharedEvidence] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    final_report_markdown: str = ""
    notes: list[str] = field(default_factory=list)


if function_tool is not None:

    @function_tool
    def read_shared_state(ctx: RunContextWrapper[AgenticSharedState]) -> str:
        """Read current shared project state as JSON for cross-agent coordination."""
        state = ctx.context
        payload = {
            "topic": state.topic,
            "plan_markdown": state.plan_markdown,
            "evidence_count": len(state.evidence),
            "issues": state.issues,
            "notes_count": len(state.notes),
            "has_final_report": bool(state.final_report_markdown),
        }
        return json.dumps(payload, ensure_ascii=True)

    @function_tool
    def write_plan(ctx: RunContextWrapper[AgenticSharedState], plan_markdown: str) -> str:
        """Write planner output to shared state."""
        ctx.context.plan_markdown = plan_markdown[:12000]
        return "Plan saved."

    @function_tool
    def add_evidence(
        ctx: RunContextWrapper[AgenticSharedState],
        question_id: str,
        claim: str,
        source_url: str,
        source_title: str,
        snippet: str,
        confidence: float = 0.6,
    ) -> str:
        """Add one evidence item to shared state."""
        item = SharedEvidence(
            question_id=question_id.strip()[:64] or "q_unknown",
            claim=claim.strip()[:1000] or "No claim provided.",
            source_url=source_url.strip()[:2000] or "https://example.com",
            source_title=source_title.strip()[:300] or "Untitled source",
            snippet=snippet.strip()[:3000] or "No snippet provided.",
            confidence=max(0.0, min(1.0, float(confidence))),
        )
        ctx.context.evidence.append(item)
        return f"Evidence added for {item.question_id}."

    @function_tool
    def add_issue(ctx: RunContextWrapper[AgenticSharedState], issue: str) -> str:
        """Add critic issue to shared state."""
        text = issue.strip()
        if text:
            ctx.context.issues.append(text[:1000])
        return "Issue recorded."

    @function_tool
    def add_note(ctx: RunContextWrapper[AgenticSharedState], note: str) -> str:
        """Add a short collaboration note to shared state."""
        text = note.strip()
        if text:
            ctx.context.notes.append(text[:500])
        return "Note added."

    @function_tool
    def write_final_report(ctx: RunContextWrapper[AgenticSharedState], report_markdown: str) -> str:
        """Persist final report markdown into shared state."""
        ctx.context.final_report_markdown = report_markdown[:30000]
        return "Final report saved."


class AgenticHandoffRunner:
    """
    Handoff-based agentic runner:
    - Manager agent delegates to planner/researcher/critic/writer.
    - Specialists coordinate via shared state tools.
    - Existing WorkflowRunner is used as fallback if SDK/key unavailable.
    """

    # TODO STEP 1: Initialize with fallback runner + optional side services.
    # TODO STEP 2: Build manager/specialist agents with handoffs.
    # TODO STEP 3: Run manager with shared state context.
    # TODO STEP 4: Convert shared state into ResearchOutput contract.
    # TODO STEP 5: Optionally send email + emit/persist artifacts/events.

    def __init__(
        self,
        *,
        fallback_runner: WorkflowRunner,
        event_sink: EventSink | None = None,
        artifact_storage: Any | None = None,
        email_sender: Any | None = None,
        model: str | None = None,
    ) -> None:
        self._fallback_runner = fallback_runner
        self._event_sink = event_sink
        self._artifact_storage = artifact_storage
        self._email_sender = email_sender
        self._model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    async def run(self, request: ResearchRequest) -> ResearchOutput:
        if not self._can_use_agentic_handoffs():
            return await self._fallback_runner.run(request)

        run_id = uuid4().hex[:16]
        await self._emit(run_id, "run_started", "Agentic handoff run started.")
        await self._persist(run_id, "input", request.model_dump(mode="json"))

        shared = AgenticSharedState(topic=request.prompt)
        manager = self._build_agent_graph()
        manager_prompt = (
            "You are the supervisor for a deep research workflow.\n"
            f"Goal: {request.prompt}\n"
            "Autonomously coordinate specialists via handoffs and shared tools.\n"
            "Required process:\n"
            "1) Delegate to planner and ensure plan is written.\n"
            "2) Delegate to researcher and gather evidence.\n"
            "3) Delegate to critic; if issues exist, delegate back to researcher.\n"
            "4) Delegate to writer and ensure final report is written.\n"
            "5) Return a concise completion note.\n"
            "Do not stop until write_final_report has been called."
        )

        try:
            await self._emit(run_id, "stage_started", "Manager coordinating specialist handoffs.")
            result = await Runner.run(manager, manager_prompt, context=shared, max_turns=25)
            await self._emit(run_id, "stage_completed", "Agentic handoff workflow completed.")
            await self._persist(run_id, "manager_final_output", str(result.final_output))
        except Exception:
            await self._emit(run_id, "stage_failed", "Agentic handoff run failed. Falling back.")
            return await self._fallback_runner.run(request)

        output = self._build_output_from_shared_state(run_id=run_id, shared=shared)
        await self._persist(run_id, "shared_state", self._shared_state_to_dict(shared))

        if request.send_email and self._email_sender is not None and output.report is not None:
            email_result = await self._send_email(request=request, report=output.report)
            output.email = email_result
            if not email_result.sent:
                output.status = "partial"
                output.warnings.append("Report generated, but email delivery failed.")

        await self._persist(run_id, "final_output", output.model_dump(mode="json"))
        await self._emit(run_id, "run_completed", "Agentic handoff run completed.")
        return output

    def _build_agent_graph(self) -> Agent[Any]:
        planner_agent = Agent(
            name="Planner Specialist",
            model=self._model,
            instructions=(
                "Create a concise, high-quality research plan with numbered questions "
                "and success criteria. Call write_plan once done."
            ),
            tools=[read_shared_state, write_plan, add_note],
        )
        researcher_tools: list[Any] = [read_shared_state, add_evidence, add_note]
        if WebSearchTool is not None:
            researcher_tools.append(WebSearchTool(search_context_size="high", external_web_access=True))
        researcher_agent = Agent(
            name="Research Specialist",
            model=self._model,
            instructions=(
                "Gather web evidence for planned questions. "
                "For each meaningful finding, call add_evidence."
            ),
            tools=researcher_tools,
        )
        critic_agent = Agent(
            name="Critic Specialist",
            model=self._model,
            instructions=(
                "Review plan + evidence from shared state. "
                "Call add_issue for each critical gap/weakness."
            ),
            tools=[read_shared_state, add_issue, add_note],
        )
        writer_agent = Agent(
            name="Writer Specialist",
            model=self._model,
            instructions=(
                "Draft the final markdown report from shared state evidence. "
                "Then call write_final_report with complete report markdown."
            ),
            tools=[read_shared_state, write_final_report, add_note],
        )

        manager_agent = Agent(
            name="Supervisor Manager",
            model=self._model,
            instructions=(
                "Coordinate specialists autonomously using handoffs until the task is complete. "
                "Ensure planning, research, critique, and writing are all executed."
            ),
            handoffs=[planner_agent, researcher_agent, critic_agent, writer_agent],
        )

        if handoff is not None:
            return_to_manager = handoff(manager_agent, tool_name_override="return_to_manager")
            planner_agent.handoffs = [return_to_manager, researcher_agent]
            researcher_agent.handoffs = [return_to_manager, critic_agent]
            critic_agent.handoffs = [return_to_manager, researcher_agent, writer_agent]
            writer_agent.handoffs = [return_to_manager]

        return manager_agent

    def _build_output_from_shared_state(self, run_id: str, shared: AgenticSharedState) -> ResearchOutput:
        evidence: list[EvidenceItem] = []
        sources_by_url: dict[str, SourceItem] = {}
        for idx, item in enumerate(shared.evidence, start=1):
            evidence.append(
                EvidenceItem(
                    evidence_id=f"ev_{idx}",
                    question_id=item.question_id,
                    claim=item.claim,
                    source_url=item.source_url,
                    source_title=item.source_title,
                    snippet=item.snippet,
                    confidence=item.confidence,
                )
            )
            if item.source_url not in sources_by_url:
                parsed_domain = item.source_url.split("/")[2] if "://" in item.source_url else "unknown"
                sources_by_url[item.source_url] = SourceItem(
                    source_id=f"src_{len(sources_by_url) + 1}",
                    url=item.source_url,
                    title=item.source_title,
                    domain=parsed_domain,
                    snippet=item.snippet[:2000],
                )

        report_markdown = shared.final_report_markdown.strip() or self._fallback_report_markdown(shared)
        report = FinalReport(
            title=f"Research Report: {shared.topic[:80]}",
            executive_summary=self._extract_summary(report_markdown),
            sections=[ReportSection(heading="Research Report", content_markdown=report_markdown)],
            bibliography_source_ids=[source.source_id for source in sources_by_url.values()],
            confidence_notes=shared.issues[:10],
        )
        warnings: list[str] = []
        if not shared.final_report_markdown:
            warnings.append("Writer did not persist final report explicitly; using synthesized fallback report.")
        if shared.issues:
            warnings.append(f"Critic flagged {len(shared.issues)} issue(s).")

        status = "completed" if not warnings else "partial"
        return ResearchOutput(
            run_id=run_id,
            status=status,
            findings=[],
            sources=list(sources_by_url.values()),
            evidence=evidence,
            report=report,
            warnings=warnings,
        )

    async def _send_email(self, request: ResearchRequest, report: FinalReport) -> EmailDeliveryResult:
        markdown = "\n".join(
            [
                f"# {report.title}",
                "",
                "## Executive Summary",
                report.executive_summary,
                "",
                report.sections[0].content_markdown if report.sections else "",
            ]
        ).strip()
        raw = await self._email_sender.send_report(
            recipient_email=str(request.recipient_email),
            subject=report.title,
            markdown_body=markdown,
        )
        if isinstance(raw, EmailDeliveryResult):
            return raw
        return EmailDeliveryResult.model_validate(raw)

    def _fallback_report_markdown(self, shared: AgenticSharedState) -> str:
        lines = [f"Topic: {shared.topic}", "", "## Plan", shared.plan_markdown or "- No plan recorded."]
        lines.extend(["", "## Evidence"])
        if shared.evidence:
            for item in shared.evidence:
                lines.append(f"- ({item.question_id}) {item.claim} [{item.source_title}]({item.source_url})")
        else:
            lines.append("- No evidence was captured.")
        if shared.issues:
            lines.extend(["", "## Critic Issues"])
            lines.extend([f"- {issue}" for issue in shared.issues])
        return "\n".join(lines)

    def _extract_summary(self, markdown: str) -> str:
        text = " ".join(markdown.replace("\n", " ").split())
        if not text:
            return "No summary available."
        return text[:3800]

    def _shared_state_to_dict(self, shared: AgenticSharedState) -> dict[str, Any]:
        return {
            "topic": shared.topic,
            "plan_markdown": shared.plan_markdown,
            "evidence": [
                {
                    "question_id": item.question_id,
                    "claim": item.claim,
                    "source_url": item.source_url,
                    "source_title": item.source_title,
                    "snippet": item.snippet,
                    "confidence": item.confidence,
                }
                for item in shared.evidence
            ],
            "issues": shared.issues,
            "final_report_markdown": shared.final_report_markdown,
            "notes": shared.notes,
        }

    def _can_use_agentic_handoffs(self) -> bool:
        return all(
            [
                Agent is not None,
                Runner is not None,
                function_tool is not None,
                handoff is not None,
                bool(os.getenv("OPENAI_API_KEY")),
            ]
        )

    async def _emit(
        self,
        run_id: str,
        event_type: str,
        message: str,
        *,
        payload: dict[str, Any] | None = None,
    ) -> None:
        if self._event_sink is None:
            return
        event = ProgressEvent(
            run_id=run_id,
            event_type=event_type,  # type: ignore[arg-type]
            stage=None,
            message=message,
            payload=payload or {},
            created_at=datetime.now(timezone.utc),
        )
        maybe_awaitable = self._event_sink(event)
        if inspect.isawaitable(maybe_awaitable):
            await maybe_awaitable

    async def _persist(self, run_id: str, name: str, payload: Any) -> None:
        if self._artifact_storage is None:
            return
        maybe_awaitable = self._artifact_storage.save(run_id=run_id, name=name, payload=payload)
        if inspect.isawaitable(maybe_awaitable):
            await maybe_awaitable
