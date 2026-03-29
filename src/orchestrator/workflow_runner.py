from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any, Protocol
from urllib.parse import urlparse
from uuid import uuid4

from src.schemas.agent_contracts import CriticOutput, ResearchPlan, ResearcherOutput, WriterOutput
from src.schemas.error_contracts import WorkflowError
from src.schemas.event_contracts import ProgressEvent
from src.schemas.input_contracts import ResearchRequest
from src.schemas.output_contracts import (
    EmailDeliveryResult,
    FinalReport,
    ReportSection,
    ResearchFinding,
    ResearchOutput,
    SourceItem,
)
from src.schemas.run_contracts import RunMetrics, RunRecord, RunStage, StageTiming

EventSink = Callable[[ProgressEvent], Awaitable[None] | None]
# TODO (ports): Keep EventSink payload stable (ProgressEvent) and clarify delivery
# semantics (fire-and-forget vs awaited) for implementers.


class PlannerPort(Protocol):
    # TODO (planner): Input is ResearchRequest; output must be ResearchPlan; no IO side effects here.
    async def run(self, request: ResearchRequest) -> ResearchPlan: ...


class ResearcherPort(Protocol):
    # TODO (researcher): Respect max_sources/depth from request; return validated ResearcherOutput.
    async def run(
        self,
        request: ResearchRequest,
        plan: ResearchPlan,
        critique: CriticOutput | None = None,
    ) -> ResearcherOutput: ...


class CriticPort(Protocol):
    # TODO (critic): Enforce deterministic approval policy; return CriticOutput with issues/missing_topics set.
    async def run(
        self,
        request: ResearchRequest,
        plan: ResearchPlan,
        research: ResearcherOutput,
    ) -> CriticOutput: ...


class WriterPort(Protocol):
    # TODO (writer): Produce WriterOutput with evidence_ids for traceability; avoid side effects.
    async def run(
        self,
        request: ResearchRequest,
        plan: ResearchPlan,
        research: ResearcherOutput,
        critique: CriticOutput,
    ) -> WriterOutput: ...


class EmailSenderPort(Protocol):
    # TODO (email): Accept rendered markdown; return EmailDeliveryResult (or dict convertible).
    async def send_report(
        self,
        recipient_email: str,
        subject: str,
        markdown_body: str,
    ) -> EmailDeliveryResult | dict[str, Any]: ...


class ArtifactStoragePort(Protocol):
    # TODO (artifacts): Persist under runs/<run_id>/<name>; handle sync or async implementations.
    async def save(self, run_id: str, name: str, payload: Any) -> None: ...


class WorkflowRunner:
    """
    Orchestrates the full deep-research workflow across planner, researcher,
    critic, writer, and optional email delivery.
    """

    def __init__(
        self,
        planner: PlannerPort,
        researcher: ResearcherPort,
        critic: CriticPort,
        writer: WriterPort,
        *,
        email_sender: EmailSenderPort | None = None,
        artifact_storage: ArtifactStoragePort | None = None,
        event_sink: EventSink | None = None,
        max_research_retries: int = 1,
    ) -> None:
        # TODO (init): Validate required ports (planner/researcher/critic/writer) are provided.
        # TODO (init): Consider config object for timeouts/retries instead of individual args.
        # TODO (init): Allow per-run override of max_research_retries from request if needed.
        self._planner = planner
        self._researcher = researcher
        self._critic = critic
        self._writer = writer
        self._email_sender = email_sender
        self._artifact_storage = artifact_storage
        self._event_sink = event_sink
        self._max_research_retries = max_research_retries

    # TODO STEP 1: Initialize run context (run_id + RunRecord), emit run_started,
    # and persist initial artifacts before stage execution.
    async def run(self, request: ResearchRequest) -> ResearchOutput:
        # TODO STEP 1.1: Create a stable run ID for correlation across all artifacts/events.
        run_id = self._new_run_id()
        # TODO STEP 1.2: Initialize run state container with running status and baseline metrics.
        run_record = RunRecord(
            run_id=run_id,
            status="running",
            prompt_preview=request.prompt[:280],
            recipient_email=str(request.recipient_email),
            stage_timings=[],
            metrics=RunMetrics(),
        )
        # TODO STEP 1.3: Emit initial lifecycle event and persist initial state.
        await self._emit(run_id, "run_started", "Research run started.")
        await self._persist(run_id, "input", request.model_dump(mode="json"))
        await self._persist(run_id, "run_record", run_record.model_dump(mode="json"))

        # TODO STEP 1.4: Prepare placeholders for stage outputs to support partial-failure returns.
        plan: ResearchPlan | None = None
        research: ResearcherOutput | None = None
        critique: CriticOutput | None = None
        writer_output: WriterOutput | None = None
        email_result: EmailDeliveryResult | None = None
        warnings: list[str] = []

        try:
            # TODO STEP 1.5: Run planner and persist planner output artifact.
            plan = await self._run_planning_stage(run_record, request)
            await self._persist(run_id, "plan", plan.model_dump(mode="json"))

            # TODO STEP 1.6: Run researcher and persist research output artifact.
            research = await self._run_research_stage(run_record, request, plan)
            await self._persist(run_id, "research", research.model_dump(mode="json"))

            # TODO STEP 1.7: Run critic and persist critique output artifact.
            critique = await self._run_critique_stage(run_record, request, plan, research)
            await self._persist(run_id, "critique", critique.model_dump(mode="json"))

            # TODO STEP 1.8: If critique requires more evidence, run retry loop and persist retry artifacts.
            if self._should_reresearch(critique):
                research, critique = await self._retry_research_if_needed(
                    run_record=run_record,
                    request=request,
                    plan=plan,
                    initial_research=research,
                    initial_critique=critique,
                )
                await self._persist(run_id, "research_post_retry", research.model_dump(mode="json"))
                await self._persist(run_id, "critique_post_retry", critique.model_dump(mode="json"))

            # TODO STEP 1.9: Run writer and persist structured writer output.
            writer_output = await self._run_writing_stage(run_record, request, plan, research, critique)
            await self._persist(run_id, "writer_output", writer_output.model_dump(mode="json"))

            # TODO STEP 1.10: Transform stage outputs into final response components.
            final_report = self._build_final_report(writer_output)
            findings = self._build_findings(plan, research)
            sources = self._build_sources(research)

            # TODO STEP 1.11: Update aggregate metrics for observability.
            run_record.metrics.total_evidence_items = len(research.evidence)
            run_record.metrics.total_sources = len(sources)
            run_record.metrics.quality_score = critique.quality_score

            # TODO STEP 1.12: Execute optional email delivery and capture partial-success warnings.
            if request.send_email and self._email_sender is not None:
                email_result = await self._run_email_stage(run_record, request, final_report)
                await self._persist(run_id, "email_status", email_result.model_dump(mode="json"))
                if not email_result.sent:
                    warnings.append("Report generated, but email delivery failed.")

            # TODO STEP 1.13: Build final output and persist completion artifacts.
            status = "completed" if not warnings else "partial"
            research_output = ResearchOutput(
                run_id=run_id,
                status=status,
                findings=findings,
                sources=sources,
                evidence=research.evidence,
                report=final_report,
                email=email_result,
                warnings=warnings,
            )
            run_record.status = status
            run_record.finished_at = datetime.now(timezone.utc)
            await self._persist(run_id, "final_output", research_output.model_dump(mode="json"))
            await self._persist(run_id, "run_record", run_record.model_dump(mode="json"))
            await self._emit(run_id, "run_completed", "Research run completed.")
            return research_output

        except Exception as exc:  # noqa: BLE001
            # TODO STEP 1.14: Normalize error, persist failure state, emit failure event, and return failed output.
            stage = run_record.current_stage or "system"
            workflow_error = self._map_exception(stage=stage, exc=exc)
            run_record.last_error = workflow_error
            run_record.status = "failed"
            run_record.finished_at = datetime.now(timezone.utc)
            await self._persist(run_id, "error", workflow_error.model_dump(mode="json"))
            await self._persist(run_id, "run_record", run_record.model_dump(mode="json"))
            await self._emit(run_id, "run_failed", f"Research run failed: {workflow_error.message}")
            return ResearchOutput(
                run_id=run_id,
                status="failed",
                findings=[],
                sources=[],
                evidence=research.evidence if research else [],
                report=None,
                email=email_result,
                warnings=[workflow_error.message],
            )

    # TODO STEP 2: Execute planning stage (planner adapter + stage timing/events).
    async def _run_planning_stage(self, run_record: RunRecord, request: ResearchRequest) -> ResearchPlan:
        # TODO STEP 2.1: Start timing and mark stage as current.
        timing = self._start_stage(run_record, "planning")
        try:
            # TODO STEP 2.2: Delegate planning to planner adapter.
            plan = await self._planner.run(request)
            # TODO STEP 2.3: Mark success and emit stage completion event.
            self._finish_stage(timing, "completed")
            await self._emit(run_record.run_id, "stage_completed", "Planning completed.", stage="planning")
            return plan
        except Exception:
            # TODO STEP 2.4: Mark failure and bubble exception to centralized handler.
            self._finish_stage(timing, "failed")
            await self._emit(run_record.run_id, "stage_failed", "Planning failed.", stage="planning")
            raise

    # TODO STEP 3: Execute research stage with request limits and optional critique feedback.
    async def _run_research_stage(
        self,
        run_record: RunRecord,
        request: ResearchRequest,
        plan: ResearchPlan,
        critique: CriticOutput | None = None,
    ) -> ResearcherOutput:
        # TODO STEP 3.1: Start timing and emit research stage start event.
        timing = self._start_stage(run_record, "researching")
        await self._emit(
            run_record.run_id,
            "stage_started",
            f"Researching up to {request.max_sources} sources.",
            stage="researching",
        )
        try:
            # TODO STEP 3.2: Delegate evidence collection to researcher adapter.
            research = await self._researcher.run(request=request, plan=plan, critique=critique)
            # TODO STEP 3.3: Mark success and emit completion event.
            self._finish_stage(timing, "completed")
            await self._emit(run_record.run_id, "stage_completed", "Researching completed.", stage="researching")
            return research
        except Exception:
            self._finish_stage(timing, "failed")
            await self._emit(run_record.run_id, "stage_failed", "Researching failed.", stage="researching")
            raise

    # TODO STEP 4: Execute critique stage to determine quality and retry needs.
    async def _run_critique_stage(
        self,
        run_record: RunRecord,
        request: ResearchRequest,
        plan: ResearchPlan,
        research: ResearcherOutput,
    ) -> CriticOutput:
        # TODO STEP 4.1: Start timing and emit critique stage start event.
        timing = self._start_stage(run_record, "critiquing")
        await self._emit(run_record.run_id, "stage_started", "Running critique checks.", stage="critiquing")
        try:
            # TODO STEP 4.2: Delegate quality review to critic adapter.
            critique = await self._critic.run(request=request, plan=plan, research=research)
            # TODO STEP 4.3: Mark success and emit completion event.
            self._finish_stage(timing, "completed")
            await self._emit(run_record.run_id, "stage_completed", "Critique completed.", stage="critiquing")
            return critique
        except Exception:
            self._finish_stage(timing, "failed")
            await self._emit(run_record.run_id, "stage_failed", "Critique failed.", stage="critiquing")
            raise

    # TODO STEP 5: Execute writing stage and produce structured writer output.
    async def _run_writing_stage(
        self,
        run_record: RunRecord,
        request: ResearchRequest,
        plan: ResearchPlan,
        research: ResearcherOutput,
        critique: CriticOutput,
    ) -> WriterOutput:
        # TODO STEP 5.1: Start timing and emit writing stage start event.
        timing = self._start_stage(run_record, "writing")
        await self._emit(run_record.run_id, "stage_started", "Drafting final report.", stage="writing")
        try:
            # TODO STEP 5.2: Delegate report drafting to writer adapter.
            writer_output = await self._writer.run(
                request=request,
                plan=plan,
                research=research,
                critique=critique,
            )
            # TODO STEP 5.3: Mark success and emit completion event.
            self._finish_stage(timing, "completed")
            await self._emit(run_record.run_id, "stage_completed", "Report writing completed.", stage="writing")
            return writer_output
        except Exception:
            self._finish_stage(timing, "failed")
            await self._emit(run_record.run_id, "stage_failed", "Report writing failed.", stage="writing")
            raise

    # TODO STEP 6: Execute email stage conditionally and normalize provider response.
    async def _run_email_stage(
        self,
        run_record: RunRecord,
        request: ResearchRequest,
        final_report: FinalReport,
    ) -> EmailDeliveryResult:
        # TODO STEP 6.1: Short-circuit if no email sender is configured.
        if self._email_sender is None:
            return EmailDeliveryResult(
                attempted=False,
                sent=False,
                error_message=None,
            )

        # TODO STEP 6.2: Start timing and emit email stage start event.
        timing = self._start_stage(run_record, "emailing")
        await self._emit(run_record.run_id, "stage_started", "Sending report email.", stage="emailing")
        try:
            # TODO STEP 6.3: Delegate delivery to email adapter and normalize response schema.
            raw = await self._email_sender.send_report(
                recipient_email=str(request.recipient_email),
                subject=final_report.title,
                markdown_body=self._render_markdown_report(final_report),
            )
            email_result = raw if isinstance(raw, EmailDeliveryResult) else EmailDeliveryResult.model_validate(raw)
            # TODO STEP 6.4: Emit success/failure event based on delivery result.
            self._finish_stage(timing, "completed" if email_result.sent else "failed")
            if email_result.sent:
                await self._emit(run_record.run_id, "stage_completed", "Email sent.", stage="emailing")
            else:
                await self._emit(run_record.run_id, "stage_failed", "Email delivery failed.", stage="emailing")
            return email_result
        except Exception as exc:  # noqa: BLE001
            # TODO STEP 6.5: Convert exceptions into a structured failed delivery result.
            self._finish_stage(timing, "failed")
            await self._emit(run_record.run_id, "stage_failed", "Email stage failed.", stage="emailing")
            return EmailDeliveryResult(
                attempted=True,
                sent=False,
                error_message=str(exc),
            )

    # TODO STEP 7: Retry research/critique loop when critique requests re-research.
    async def _retry_research_if_needed(
        self,
        run_record: RunRecord,
        request: ResearchRequest,
        plan: ResearchPlan,
        initial_research: ResearcherOutput,
        initial_critique: CriticOutput,
    ) -> tuple[ResearcherOutput, CriticOutput]:
        # TODO STEP 7.1: Initialize mutable retry state from initial stage outputs.
        current_research = initial_research
        current_critique = initial_critique

        # TODO STEP 7.2: Retry loop with critique-driven exit condition and retry budget.
        for attempt in range(1, self._max_research_retries + 1):
            if not self._should_reresearch(current_critique):
                break
            await self._emit(
                run_record.run_id,
                "stage_progress",
                f"Re-research attempt {attempt} triggered by critique.",
                stage="researching",
                progress_pct=None,
            )
            # TODO STEP 7.3: Re-run research using critique guidance, then re-run critique.
            current_research = await self._run_research_stage(
                run_record=run_record,
                request=request,
                plan=plan,
                critique=current_critique,
            )
            current_critique = await self._run_critique_stage(
                run_record=run_record,
                request=request,
                plan=plan,
                research=current_research,
            )

            # TODO STEP 7.4: Update retry counter in stage timing metadata.
            for timing in run_record.stage_timings:
                if timing.stage == "researching":
                    timing.retries = max(timing.retries, attempt)

        return current_research, current_critique

    # TODO STEP 8: Transform WriterOutput into FinalReport contract.
    def _build_final_report(self, writer_output: WriterOutput) -> FinalReport:
        # TODO STEP 8.1: Map writer sections to final report sections.
        sections = [
            ReportSection(heading=section.heading, content_markdown=section.content_markdown)
            for section in writer_output.sections
        ]

        # TODO STEP 8.2: Build bibliography IDs from writer URLs.
        bibliography_source_ids: list[str] = []
        for idx, _url in enumerate(writer_output.bibliography_urls, start=1):
            bibliography_source_ids.append(f"src_{idx}")

        return FinalReport(
            title=writer_output.title,
            executive_summary=writer_output.executive_summary,
            sections=sections,
            bibliography_source_ids=bibliography_source_ids,
            confidence_notes=writer_output.limitations,
        )

    # TODO STEP 9: Build question-level findings from plan + evidence.
    def _build_findings(self, plan: ResearchPlan, research: ResearcherOutput) -> list[ResearchFinding]:
        # TODO STEP 9.1: For each plan question, gather related evidence and synthesize confidence.
        findings: list[ResearchFinding] = []
        for question in plan.questions:
            related = [item for item in research.evidence if item.question_id == question.question_id]
            if related:
                short_answer = related[0].claim
                avg_conf = sum(item.confidence for item in related) / len(related)
                confidence = "high" if avg_conf >= 0.75 else "medium" if avg_conf >= 0.45 else "low"
                evidence_ids = [item.evidence_id for item in related]
            else:
                short_answer = "Insufficient verified evidence collected for this question."
                confidence = "low"
                evidence_ids = []

            findings.append(
                ResearchFinding(
                    question_id=question.question_id,
                    question=question.question,
                    short_answer=short_answer,
                    confidence=confidence,
                    evidence_ids=evidence_ids,
                )
            )
        return findings

    # TODO STEP 10: Build deduplicated source catalog from evidence.
    def _build_sources(self, research: ResearcherOutput) -> list[SourceItem]:
        # TODO STEP 10.1: Deduplicate sources by URL and generate stable source IDs.
        by_url: dict[str, SourceItem] = {}
        for evidence in research.evidence:
            url_str = str(evidence.source_url)
            if url_str in by_url:
                continue
            source_id = f"src_{len(by_url) + 1}"
            parsed = urlparse(url_str)
            by_url[url_str] = SourceItem(
                source_id=source_id,
                url=url_str,
                title=evidence.source_title,
                domain=parsed.netloc or "unknown",
                snippet=evidence.snippet[:2000],
            )
        return list(by_url.values())

    # TODO STEP 11: Render markdown body for report email delivery.
    def _render_markdown_report(self, final_report: FinalReport) -> str:
        # TODO STEP 11.1: Render title, summary, sections, bibliography, and limitations in markdown.
        lines = [f"# {final_report.title}", "", "## Executive Summary", final_report.executive_summary]
        for section in final_report.sections:
            lines.extend(["", f"## {section.heading}", section.content_markdown])
        if final_report.bibliography_source_ids:
            lines.extend(["", "## Bibliography"])
            for source_id in final_report.bibliography_source_ids:
                lines.append(f"- {source_id}")
        if final_report.confidence_notes:
            lines.extend(["", "## Limitations"])
            for note in final_report.confidence_notes:
                lines.append(f"- {note}")
        return "\n".join(lines).strip()

    # TODO STEP 12: Generate compact unique run identifier.
    def _new_run_id(self) -> str:
        return uuid4().hex[:16]

    # TODO STEP 13: Start stage timing bookkeeping and mark current stage.
    def _start_stage(self, run_record: RunRecord, stage: RunStage) -> StageTiming:
        # TODO STEP 13.1: Create stage timing entry with running status.
        run_record.current_stage = stage
        timing = StageTiming(stage=stage, status="running", started_at=datetime.now(timezone.utc))
        run_record.stage_timings.append(timing)
        return timing

    # TODO STEP 14: Finish stage timing bookkeeping and compute duration.
    def _finish_stage(self, timing: StageTiming, status: str) -> None:
        # TODO STEP 14.1: Close timing and compute elapsed milliseconds.
        timing.status = status
        timing.ended_at = datetime.now(timezone.utc)
        if timing.started_at is not None and timing.ended_at is not None:
            timing.duration_ms = int((timing.ended_at - timing.started_at).total_seconds() * 1000)

    # TODO STEP 15: Decide if critique output requires re-research path.
    def _should_reresearch(self, critique: CriticOutput) -> bool:
        return (not critique.approved) and any(issue.requires_reresearch for issue in critique.issues)

    # TODO STEP 16: Emit progress event through optional event sink.
    async def _emit(
        self,
        run_id: str,
        event_type: str,
        message: str,
        *,
        stage: RunStage | None = None,
        progress_pct: int | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        # TODO STEP 16.1: No-op when no event sink is configured.
        if self._event_sink is None:
            return
        # TODO STEP 16.2: Build and dispatch typed ProgressEvent.
        event = ProgressEvent(
            run_id=run_id,
            event_type=event_type,
            stage=stage,
            message=message,
            progress_pct=progress_pct,
            payload=payload or {},
        )
        maybe_awaitable = self._event_sink(event)
        if inspect.isawaitable(maybe_awaitable):
            await maybe_awaitable

    # TODO STEP 17: Persist named artifact through optional storage adapter.
    async def _persist(self, run_id: str, name: str, payload: Any) -> None:
        # TODO STEP 17.1: No-op when no artifact storage is configured.
        if self._artifact_storage is None:
            return
        # TODO STEP 17.2: Persist artifact through storage adapter (sync or async compatible).
        maybe_awaitable = self._artifact_storage.save(run_id=run_id, name=name, payload=payload)
        if inspect.isawaitable(maybe_awaitable):
            await maybe_awaitable

    # TODO STEP 18: Map runtime exceptions to normalized WorkflowError contract.
    def _map_exception(self, stage: str, exc: Exception) -> WorkflowError:
        # TODO STEP 18.1: Translate internal stage label into public error code/stage.
        stage_to_error = {
            "planning": ("planner_error", "planning"),
            "researching": ("research_error", "researching"),
            "critiquing": ("critic_error", "critiquing"),
            "writing": ("writer_error", "writing"),
            "emailing": ("email_error", "emailing"),
        }
        code, normalized_stage = stage_to_error.get(stage, ("internal_error", "system"))
        # TODO STEP 18.2: Return structured error payload with retry hint and safe details.
        return WorkflowError(
            code=code,  # type: ignore[arg-type]
            stage=normalized_stage,  # type: ignore[arg-type]
            message=str(exc) or exc.__class__.__name__,
            retryable=stage in {"researching", "emailing"},
            details={"exception_type": exc.__class__.__name__},
        )
