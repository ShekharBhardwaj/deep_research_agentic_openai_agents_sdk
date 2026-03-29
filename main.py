from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator

import gradio as gr
from dotenv import load_dotenv

from src.agents.critic import CriticAgentAdapter
from src.agents.planner import PlannerAgentAdapter
from src.agents.researcher import ResearcherAgentAdapter
from src.agents.writer import WriterAgentAdapter
from src.orchestrator.agentic_runner import AgenticHandoffRunner
from src.orchestrator.workflow_runner import WorkflowRunner
from src.schemas.event_contracts import ProgressEvent
from src.schemas.input_contracts import ResearchRequest
from src.services.artifact_storage import LocalArtifactStorage
from src.services.email_sender import SmtpEmailSender

load_dotenv()

# TODO STEP 1: Load environment and boot dependency graph (agents, runner, services).
# TODO STEP 2: Build event collector for UI progress logs.
# TODO STEP 3: Build WorkflowRunner with injected adapters.
# TODO STEP 4: Validate UI payload into ResearchRequest and execute runner.
# TODO STEP 5: Map runner output into user-facing markdown/log/status outputs.
# TODO STEP 6: Define Gradio layout and bind click handler.
# TODO STEP 7: Launch app with queue configuration.


@dataclass
class EventCollector:
    entries: list[str] = field(default_factory=list)
    queue: asyncio.Queue[str] = field(default_factory=asyncio.Queue)

    async def emit(self, event: ProgressEvent) -> None:
        stage = f"[{event.stage}]" if event.stage else "[run]"
        line = f"{stage} {event.event_type}: {event.message}"
        self.entries.append(line)
        await self.queue.put(line)


def _build_runner(event_collector: EventCollector, mode: str) -> Any:
    email_sender = SmtpEmailSender()
    classic_runner = WorkflowRunner(
        planner=PlannerAgentAdapter(),
        researcher=ResearcherAgentAdapter(),
        critic=CriticAgentAdapter(),
        writer=WriterAgentAdapter(),
        email_sender=email_sender if email_sender.is_configured() else None,
        artifact_storage=LocalArtifactStorage(base_dir="runs"),
        event_sink=event_collector.emit,
        max_research_retries=1,
    )
    if mode == "orchestrator":
        return classic_runner
    # Default to agentic handoff mode; fallback runner is used automatically if SDK/key unavailable.
    return AgenticHandoffRunner(
        fallback_runner=classic_runner,
        event_sink=event_collector.emit,
        artifact_storage=LocalArtifactStorage(base_dir="runs"),
        email_sender=email_sender if email_sender.is_configured() else None,
    )


async def _run_research(
    prompt: str,
    recipient_email: str,
    agentic_mode: str,
    depth: str,
    max_sources: int,
    report_style: str,
    language: str,
    send_email: bool,
) -> AsyncGenerator[tuple[str, str, str], None]:
    collector = EventCollector()
    runner = _build_runner(collector, mode=agentic_mode)

    request = ResearchRequest(
        prompt=prompt,
        recipient_email=recipient_email,
        depth=depth,  # type: ignore[arg-type]
        max_sources=max_sources,
        report_style=report_style,  # type: ignore[arg-type]
        language=language,  # type: ignore[arg-type]
        send_email=send_email,
    )

    running_status = f"status=running | mode={agentic_mode}"
    yield "Processing research request...", "", running_status

    run_task = asyncio.create_task(runner.run(request))
    last_logs = ""
    while not run_task.done():
        try:
            await asyncio.wait_for(collector.queue.get(), timeout=0.5)
            logs = "\n".join(collector.entries)
            if logs != last_logs:
                last_logs = logs
                yield "Processing research request...", logs, running_status
        except TimeoutError:
            # Keep UI responsive with periodic heartbeat updates.
            if collector.entries:
                logs = "\n".join(collector.entries)
                if logs != last_logs:
                    last_logs = logs
                    yield "Processing research request...", logs, running_status

    result = await run_task
    report_markdown = "No report generated."
    if result.report is not None:
        lines = [f"# {result.report.title}", "", "## Executive Summary", result.report.executive_summary]
        for section in result.report.sections:
            lines.extend(["", f"## {section.heading}", section.content_markdown])
        if result.warnings:
            lines.extend(["", "## Warnings", *[f"- {warning}" for warning in result.warnings]])
        report_markdown = "\n".join(lines)

    logs = "\n".join(collector.entries) if collector.entries else "No events emitted."
    status = f"run_id={result.run_id} | status={result.status} | mode={agentic_mode}"
    yield report_markdown, logs, status


def app() -> gr.Blocks:
    with gr.Blocks(title="Deep Research Agentic App") as demo:
        gr.Markdown("# Deep Research Agentic App")
        gr.Markdown("Run a multi-agent research workflow and optionally send report via email.")

        with gr.Row():
            prompt = gr.Textbox(label="Research Prompt", lines=6, placeholder="Enter your research topic...")
            recipient_email = gr.Textbox(label="Recipient Email", placeholder="name@example.com")
            agentic_mode = gr.Radio(
                choices=["handoff", "orchestrator"],
                value="handoff",
                label="Agentic Mode",
            )

        with gr.Row():
            depth = gr.Dropdown(choices=["quick", "standard", "deep"], value="standard", label="Depth")
            max_sources = gr.Slider(minimum=3, maximum=10, step=1, value=5, label="Max Sources")
            report_style = gr.Dropdown(
                choices=["concise", "summary", "detailed"],
                value="summary",
                label="Report Style",
            )
            language = gr.Dropdown(choices=["en", "es", "hi"], value="en", label="Language")
            send_email = gr.Checkbox(value=True, label="Send Email")

        run_button = gr.Button("Run Research", variant="primary")

        report_output = gr.Markdown(label="Final Report")
        log_output = gr.Textbox(label="Progress Logs", lines=12)
        status_output = gr.Textbox(label="Run Status")

        run_button.click(
            fn=_run_research,
            inputs=[prompt, recipient_email, agentic_mode, depth, max_sources, report_style, language, send_email],
            outputs=[report_output, log_output, status_output],
        )
    return demo


def main() -> None:
    demo = app()
    demo.queue(default_concurrency_limit=2)
    demo.launch()


if __name__ == "__main__":
    # Keep an explicit asyncio import usage to avoid accidental removal by static tools.
    _ = asyncio.get_event_loop_policy()
    main()
