"""The manager's tool catalog.

Each tool is a function_tool wrapper that runs exactly one lab agent for a defined task (ask_user runs
no agent). The tools validate input, save results in the ResearchState (the run context), log the
manager's decision and return a JSON string that follows a Pydantic contract. They never decide what
the research does next; that is the manager's job.
"""

import asyncio
import json

from agents import RunContextWrapper, Runner, function_tool
from agents.tool import default_tool_error_function
from agents.items import MessageOutputItem
from pydantic import BaseModel, Field

from contracts import ClarificationQuestion, ClarificationRequest, PendingQuestion
from planner_agent import WebSearchItem, WebSearchPlan, planner_agent, HOW_MANY_SEARCHES
from research_state import ResearchState
from search_agent import SearchOutcome, search_agent
from writer_agent import ReportData, writer_agent

import uuid
from typing import Annotated, Literal


class SearchBatchResult(BaseModel):
    outcomes: list[SearchOutcome]


class ToolRefusal(BaseModel):
    """Returned instead of the tool's normal contract when code refuses or the inner agent fails."""

    status: Literal["blocked", "failed"]
    reason: str


def _refuse(state: ResearchState, action: str, rationale: str, input_summary: str, status: str, reason: str) -> str:
    state.log_decision(action, rationale, input_summary, reason, "blocked" if status == "blocked" else "failed")
    return ToolRefusal(status=status, reason=reason).model_dump_json()


def _pending_block(ctx: RunContextWrapper[ResearchState], action: str, rationale: str, input_summary: str) -> str | None:
    """Code-enforced wait: nothing that depends on the user's answer may run while a question is pending,
    and no call the manager emitted in the same model turn as ask_user may run at all."""
    state = ctx.context
    if getattr(ctx, "tool_call_id", None) in state.blocked_call_ids:
        return _refuse(
            state, action, rationale, input_summary, "blocked",
            f"{action} was requested in the same turn as ask_user; it cannot run before the user answers.",
        )
    if state.pending_question is not None:
        return _refuse(
            state, action, rationale, input_summary, "blocked",
            f"Question {state.pending_question.question_id} is waiting for the user's answer; {action} cannot run until it is answered.",
        )
    return None


def _log_rejected_call(action: str):
    """failure_error_function for a tool: the SDK calls it when the call fails before or inside the tool
    (for example arguments that violate the schema). Logs the attempt, then returns the SDK's normal error text."""

    def handler(ctx: RunContextWrapper[ResearchState], error: Exception) -> str:
        ctx.context.log_decision(action, "(tool call failed: arguments rejected by the schema or an error inside the tool)", "", f"{type(error).__name__}: {error}"[:300], "failed")
        return default_tool_error_function(ctx, error)

    return handler


def extract_citations(result) -> list[tuple[str, str]]:
    """(title, url) pairs from the URL citations the web search actually returned, in order, without duplicates."""
    seen: set[str] = set()
    citations: list[tuple[str, str]] = []
    for item in getattr(result, "new_items", []):
        if not isinstance(item, MessageOutputItem):
            continue
        for part in getattr(item.raw_item, "content", []) or []:
            for annotation in getattr(part, "annotations", None) or []:
                if getattr(annotation, "type", None) == "url_citation" and annotation.url not in seen:
                    seen.add(annotation.url)
                    citations.append((annotation.title, annotation.url))
    return citations


@function_tool(failure_error_function=_log_rejected_call("plan_research"))
async def plan_research(
    ctx: RunContextWrapper[ResearchState],
    updated_request: str,
    constraints: list[str],
    clarifications: list[str],
    plan_feedback: str,
    rationale: str,
) -> str:
    """Create or revise the research plan by running the planner agent.

    Returns a WebSearchPlan as JSON: the updated research question, the topics, and the proposed
    searches, each with its topic and a short reason explaining its role.

    Args:
        updated_request: The research request, rewritten to include everything the user has clarified so far.
        constraints: Explicit constraints (goal, audience, geography, time range, alternatives). Empty list if none.
        clarifications: The user's clarifications as "question -> answer" lines. Empty list if none.
        plan_feedback: The user's feedback on the previous plan when revising it; empty string for a first plan.
        rationale: One short sentence: why planning (or re-planning) is the right next action.
    """
    state = ctx.context
    input_summary = f"request={updated_request!r}; constraints={constraints}; clarifications={len(clarifications)}; feedback={plan_feedback!r}"
    if blocked := _pending_block(ctx, "plan_research", rationale, input_summary):
        return blocked
    lines = [f"Research request: {updated_request}"]
    lines += [f"Constraint: {c}" for c in constraints]
    lines += [f"Clarification: {c}" for c in clarifications]
    if state.plan is not None and plan_feedback:
        lines.append(f"Previous plan: {state.plan.model_dump_json()}")
    if plan_feedback:
        lines.append(f"User feedback on the plan: {plan_feedback}")
    try:
        result = await Runner.run(planner_agent, "\n".join(lines))
        plan = WebSearchPlan.model_validate(result.final_output)
    except Exception as exc:  # noqa: BLE001 - reported to the manager, never hidden
        return _refuse(state, "plan_research", rationale, input_summary, "failed", f"Planner failed: {type(exc).__name__}: {exc}")
    if not plan.searches:
        return _refuse(state, "plan_research", rationale, input_summary, "failed", "Planner returned a plan with no searches.")
    proposed = len(plan.searches)
    plan.searches = plan.searches[:HOW_MANY_SEARCHES]
    truncated = f" (planner proposed {proposed} searches; kept the first {HOW_MANY_SEARCHES})" if proposed > HOW_MANY_SEARCHES else ""
    state.updated_request = updated_request
    state.plan = plan
    state.log_decision(
        "plan_research", rationale, input_summary,
        f"question={plan.research_question!r}; topics={plan.topics}; searches={[s.query for s in plan.searches]}{truncated}", "ok",
    )
    return plan.model_dump_json()


async def _run_one_search(state: ResearchState, item: WebSearchItem) -> SearchOutcome:
    message = f"Search term: {item.query}\nReason for searching: {item.reason}"
    try:
        result = await Runner.run(search_agent, message)
    except Exception as exc:  # noqa: BLE001 - becomes a 'failed' outcome
        return SearchOutcome(query=item.query, topic=item.topic, status="failed", summary="", sources=[], error=f"{type(exc).__name__}: {exc}")
    summary = str(result.final_output or "").strip()
    sources = [state.register_source(title, url, item.query) for title, url in extract_citations(result)]
    status = "success" if summary and sources else "empty"
    return SearchOutcome(query=item.query, topic=item.topic, status=status, summary=summary, sources=sources)


@function_tool(failure_error_function=_log_rejected_call("search_web"))
async def search_web(ctx: RunContextWrapper[ResearchState], searches: list[WebSearchItem], rationale: str) -> str:
    """Run a batch of web searches in parallel, one search agent per query.

    Returns a SearchBatchResult as JSON: for every query, its status (success / empty / failed), the
    summary of what was found, and the sources (ID, title, URL, query) the search actually returned.

    Args:
        searches: The batch of searches to run now (1 to the plan's search limit). Each has a query, the plan topic it serves, and a reason.
        rationale: One short sentence: why this batch is the right next action.
    """
    state = ctx.context
    input_summary = f"queries={[s.query for s in searches]}"
    if blocked := _pending_block(ctx, "search_web", rationale, input_summary):
        return blocked
    if not searches:
        return _refuse(state, "search_web", rationale, input_summary, "blocked", "The batch is empty; give at least one search.")
    if len(searches) > HOW_MANY_SEARCHES:
        return _refuse(state, "search_web", rationale, input_summary, "blocked", f"A batch may hold at most {HOW_MANY_SEARCHES} searches.")
    outcomes = list(await asyncio.gather(*(_run_one_search(state, item) for item in searches)))
    state.outcomes.extend(outcomes)
    state.log_decision(
        "search_web", rationale, input_summary,
        "; ".join(f"{o.query!r}: {o.status}, {len(o.sources)} sources" for o in outcomes),
        "ok" if any(o.status == "success" for o in outcomes) else "failed",
    )
    return SearchBatchResult(outcomes=outcomes).model_dump_json()


def _findings_for_writer(state: ResearchState) -> str:
    blocks = []
    for n, outcome in enumerate((o for o in state.outcomes if o.status == "success"), start=1):
        source_lines = "\n".join(f"  [{s.source_id}] {s.title} - {s.url}" for s in outcome.sources)
        blocks.append(f"Finding {n} (query: {outcome.query}; topic: {outcome.topic})\n{outcome.summary}\nSources:\n{source_lines}")
    return "\n\n".join(blocks)


@function_tool(failure_error_function=_log_rejected_call("write_report"))
async def write_report(ctx: RunContextWrapper[ResearchState], research_question: str, focus_notes: str, rationale: str) -> str:
    """Write (or rewrite) the report by running the writer agent on all successful findings collected so far.

    The findings and their sources are attached by code from the saved research state, so every
    citation refers to a source that the search actually returned. Returns a ReportData as JSON with
    findings, conclusions and limitations kept separate, plus the markdown report.

    Args:
        research_question: The updated research question the report must answer.
        focus_notes: What the report should emphasize or leave out, based on the user's answers; empty string if nothing specific.
        rationale: One short sentence: why the findings are sufficient to write now.
    """
    state = ctx.context
    input_summary = f"question={research_question!r}; focus={focus_notes!r}"
    if blocked := _pending_block(ctx, "write_report", rationale, input_summary):
        return blocked
    findings = _findings_for_writer(state)
    if not findings:
        return _refuse(state, "write_report", rationale, input_summary, "blocked", "There are no successful findings to write from yet.")
    message = f"Research question: {research_question}\nFocus notes: {focus_notes or '(none)'}\n\nFindings:\n{findings}"
    try:
        result = await Runner.run(writer_agent, message)
        report = ReportData.model_validate(result.final_output)
    except Exception as exc:  # noqa: BLE001
        return _refuse(state, "write_report", rationale, input_summary, "failed", f"Writer failed: {type(exc).__name__}: {exc}")
    state.report = report
    state.log_decision("write_report", rationale, input_summary, f"summary={report.short_summary!r}", "ok")
    return report.model_dump_json()


@function_tool(failure_error_function=_log_rejected_call("ask_user"))
async def ask_user(
    ctx: RunContextWrapper[ResearchState],
    point: Literal["A", "B", "C"],
    context: str,
    questions: Annotated[list[ClarificationQuestion], Field(min_length=1, max_length=3)],
    rationale: str,
) -> str:
    """Ask the user one to three focused questions and stop the run until the user answers.

    Calling this tool ends the current manager run: control returns to the UI, which shows the questions.
    Returns a PendingQuestion as JSON (research ID, question ID assigned by code, and the request).

    Args:
        point: A = before planning (missing details that change the search); B = plan review before the first search, or after a substantial scope change; C = after initial findings, when the user must choose a direction or can close a gap.
        context: Short context shown above the questions (for B, the research question, topics and proposed queries; for C, a short summary of the findings).
        questions: One to three focused questions about details not clarified yet, each with suggested options or an empty list.
        rationale: One short sentence: why the user's answer is needed now.
    """
    state = ctx.context
    input_summary = f"point={point}; questions={[q.text for q in questions]}"
    if getattr(ctx, "tool_call_id", None) in state.blocked_call_ids:
        return _refuse(state, "ask_user", rationale, input_summary, "blocked", "Only one ask_user call per turn is allowed.")
    if state.pending_question is not None:
        return _refuse(state, "ask_user", rationale, input_summary, "blocked", f"Question {state.pending_question.question_id} is already waiting for an answer.")
    # The SDK has already validated the arguments against the schema (1-3 questions, point A/B/C).
    request = ClarificationRequest(point=point, context=context, questions=questions)
    pending = PendingQuestion(research_id=state.research_id, question_id=f"q-{uuid.uuid4().hex[:8]}", request=request)
    state.pending_question = pending
    state.log_decision("ask_user", rationale, input_summary, f"waiting for answer to {pending.question_id}", "ok")
    return pending.model_dump_json()


RESEARCH_TOOLS = [plan_research, search_web, write_report, ask_user]


def tool_catalog() -> list[dict]:
    """Name, description and input schema of every tool (for documentation and tests)."""
    return [{"name": t.name, "description": t.description, "input_schema": t.params_json_schema} for t in RESEARCH_TOOLS]


if __name__ == "__main__":
    print(json.dumps(tool_catalog(), indent=2))
