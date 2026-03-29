from __future__ import annotations

import os
from urllib.parse import urlparse

from src.schemas.agent_contracts import CriticOutput, EvidenceItem, ResearchPlan, ResearcherOutput
from src.schemas.input_contracts import ResearchRequest
from src.tools.web_search import fetch_page_text, search_web

try:
    from agents import Agent, Runner, WebSearchTool, function_tool
except Exception:  # pragma: no cover - fallback path if SDK unavailable
    Agent = None  # type: ignore[assignment]
    Runner = None  # type: ignore[assignment]
    WebSearchTool = None  # type: ignore[assignment]
    function_tool = None  # type: ignore[assignment]

# TODO STEP 1: Register web/tool functions for agent tool-calling.
# TODO STEP 2: Run researcher agent with plan + request limits + optional critique guidance.
# TODO STEP 3: Parse and validate structured ResearcherOutput.
# TODO STEP 4: Enforce evidence cap and dedup-friendly source counting.
# TODO STEP 5: Fallback to deterministic web search evidence path when model/tools fail.


if function_tool is not None:

    @function_tool
    def web_search_tool(query: str, max_results: int = 5) -> list[dict[str, str]]:
        """Search the web and return title/url/snippet results."""
        return search_web(query=query, max_results=max_results)

    @function_tool
    def fetch_page_tool(url: str, max_chars: int = 3000) -> str:
        """Fetch and extract text content from a web page URL."""
        return fetch_page_text(url=url, max_chars=max_chars)


class ResearcherAgentAdapter:
    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    async def run(
        self,
        request: ResearchRequest,
        plan: ResearchPlan,
        critique: CriticOutput | None = None,
    ) -> ResearcherOutput:
        if Agent is None or Runner is None or function_tool is None or not os.getenv("OPENAI_API_KEY"):
            return self._fallback_research(request, plan)

        instructions = (
            "You are a research agent. Use web search and page fetch tools to gather evidence. "
            "Return structured ResearcherOutput with factual evidence tied to plan question IDs. "
            "Do not fabricate URLs. Prefer recent, credible sources."
        )
        if critique and critique.missing_topics:
            instructions += " Address these missing topics: " + "; ".join(critique.missing_topics)

        tools: list[object] = []
        if WebSearchTool is not None:
            tools.append(WebSearchTool(search_context_size="high", external_web_access=True))
        if function_tool is not None:
            tools.extend([web_search_tool, fetch_page_tool])

        researcher = Agent(
            name="Researcher",
            model=self.model,
            instructions=instructions,
            tools=tools,
            output_type=ResearcherOutput,
        )
        prompt = (
            f"Topic: {plan.topic}\n"
            f"Questions: {[q.model_dump(mode='json') for q in plan.questions]}\n"
            f"Depth: {request.depth}; Max sources: {request.max_sources}\n"
            "Return valid ResearcherOutput."
        )
        try:
            result = await Runner.run(researcher, prompt, max_turns=8)
            output = result.final_output_as(ResearcherOutput, raise_if_incorrect_type=True)
            # Enforce source cap and trigger model_validator recompute if needed.
            if len(output.evidence) > request.max_sources:
                output.evidence = output.evidence[: request.max_sources]
                output.unique_source_count = 0
            return output
        except Exception:
            return self._fallback_research(request, plan)

    def _fallback_research(self, request: ResearchRequest, plan: ResearchPlan) -> ResearcherOutput:
        evidence_items: list[EvidenceItem] = []
        searched_queries: list[str] = []

        for idx, question in enumerate(plan.questions[: request.max_sources], start=1):
            query = f"{plan.topic} {question.question}"
            searched_queries.append(query)
            results = search_web(query=query, max_results=2)
            if not results:
                continue
            first = results[0]
            if first["title"] == "Search unavailable":
                # Avoid polluting evidence with non-evidence placeholders.
                continue
            domain = urlparse(first["url"]).netloc or "web"
            evidence_items.append(
                EvidenceItem(
                    evidence_id=f"ev_{question.question_id}_{idx}",
                    question_id=question.question_id,
                    claim=first["snippet"][:1000] or f"Relevant result from {domain}.",
                    source_url=first["url"],
                    source_title=first["title"][:300] or domain,
                    snippet=first["snippet"][:3000] or "No snippet available.",
                    confidence=0.6,
                )
            )

        return ResearcherOutput(
            searched_queries=searched_queries,
            evidence=evidence_items,
            unique_source_count=0,
        )
