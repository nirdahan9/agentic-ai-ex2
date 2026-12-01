"""The manager's tool catalog.

Each tool is a function_tool wrapper that runs exactly one lab agent for a defined task (ask_user runs
no agent). The tools validate input, save results in the ResearchState (the run context), log the
manager's decision and return a JSON string that follows a Pydantic contract. They never decide what
the research does next; that is the manager's job.
"""

import asyncio
import html
import json
import os
import re
from datetime import date

from agents import RunContextWrapper, Runner, function_tool
from agents.tool import default_tool_error_function
from agents.items import MessageOutputItem
from pydantic import BaseModel, Field

from contracts import ClarificationQuestion, ClarificationRequest, PendingQuestion, PendingSend
from email_agent import EmailDraft, email_agent, render_html
from planner_agent import WebSearchItem, WebSearchPlan, planner_agent, HOW_MANY_SEARCHES
from research_state import ResearchState, normalize_topic
from search_agent import SearchOutcome, search_agent
from writer_agent import ReportData, writer_agent

import uuid
from typing import Annotated, Literal


class PlanResult(BaseModel):
    """What plan_research returns to the manager: the plan, its version and whether it may be searched."""

    plan_version: int
    approved: bool = Field(description="True only if the user approved this version, or it stays inside an approved scope.")
    approval_note: str
    plan: WebSearchPlan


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
            f"{action} was requested in the same turn as a call that waits for the user (ask_user or send_report); it cannot run.",
        )
    if state.pending_question is not None:
        return _refuse(
            state, action, rationale, input_summary, "blocked",
            f"Question {state.pending_question.question_id} is waiting for the user's answer; {action} cannot run until it is answered.",
        )
    if state.pending_send is not None:
        return _refuse(
            state, action, rationale, input_summary, "blocked",
            f"Message {state.pending_send.send_id} is waiting for the user's send decision; {action} cannot run now.",
        )
    return None


def _log_rejected_call(action: str):
    """failure_error_function for a tool: the SDK calls it when the call fails before or inside the tool
    (for example arguments that violate the schema). Logs the attempt, then returns the SDK's normal error text."""

    def handler(ctx: RunContextWrapper[ResearchState], error: Exception) -> str:
        ctx.context.log_decision(action, "(tool call failed: arguments rejected by the schema or an error inside the tool)", "", f"{type(error).__name__}: {error}"[:300], "failed")
        return default_tool_error_function(ctx, error)

    return handler


async def _run_inner(state: ResearchState, agent, message: str):
    """Run one inner lab agent with the research's turn limit, counting the run and its token usage."""
    state.usage.inner_agent_runs += 1
    try:
        result = await Runner.run(agent, message, max_turns=state.limits.inner_max_turns)
    except Exception as exc:
        # A failed run still spent tokens; the SDK keeps them in the exception's run data.
        state.usage.add_tokens(getattr(getattr(getattr(exc, "run_data", None), "context_wrapper", None), "usage", None))
        raise
    state.usage.add_tokens(getattr(getattr(result, "context_wrapper", None), "usage", None))
    return result


def _limit_reached(state: ResearchState, action: str, rationale: str, input_summary: str, reason: str) -> str:
    return _refuse(state, action, rationale, input_summary, "blocked", f"Run limit reached: {reason}")


def _check_retry(state: ResearchState, action: str, rationale: str, input_summary: str) -> str | None:
    """A planner/writer/email call right after that tool failed is a retry; retries are limited per research."""
    if action not in state.failed_actions:
        return None
    if state.usage.retries >= state.limits.max_retries:
        return _limit_reached(state, action, rationale, input_summary, f"{state.usage.retries}/{state.limits.max_retries} retries used; do not try {action} again.")
    state.usage.retries += 1
    return None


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
    lines = [f"Today's date: {date.today().isoformat()} (use it to turn relative time ranges such as 'last 3 years' into concrete years)", f"Research request: {updated_request}"]
    lines += [f"Constraint: {c}" for c in constraints]
    lines += [f"Clarification: {c}" for c in clarifications]
    # Safety net: every answer the user gave is also passed from the saved state, whatever the manager forwarded.
    for saved in state.clarifications:
        if saved.kind == "answer" and saved.answer:
            lines.append(f"User answer (point {saved.point}) to {saved.questions}: {saved.answer}")
    if state.plan is not None and plan_feedback:
        lines.append(f"Previous plan: {state.plan.model_dump_json()}")
    if plan_feedback:
        lines.append(f"User feedback on the plan: {plan_feedback}")
    if refused := _check_retry(state, "plan_research", rationale, input_summary):
        return refused
    try:
        result = await _run_inner(state, planner_agent, "\n".join(lines))
        plan = WebSearchPlan.model_validate(result.final_output)
    except Exception as exc:  # noqa: BLE001 - reported to the manager, never hidden
        state.failed_actions.add("plan_research")
        return _refuse(state, "plan_research", rationale, input_summary, "failed", f"Planner failed: {type(exc).__name__}: {exc}")
    if not plan.searches:
        state.failed_actions.add("plan_research")
        return _refuse(state, "plan_research", rationale, input_summary, "failed", "Planner returned a plan with no searches.")
    unknown_topics = sorted({item.topic for item in plan.searches} - set(plan.topics), key=str)
    known = {normalize_topic(t) for t in plan.topics}
    unknown_topics = [t for t in unknown_topics if normalize_topic(t) not in known]
    if unknown_topics:
        state.failed_actions.add("plan_research")
        return _refuse(
            state, "plan_research", rationale, input_summary, "failed",
            f"Planner returned searches with topics {unknown_topics} that are not in the plan's topics {plan.topics}; plan again.",
        )
    state.failed_actions.discard("plan_research")
    proposed = len(plan.searches)
    plan.searches = plan.searches[:HOW_MANY_SEARCHES]
    truncated = f" (planner proposed {proposed} searches; kept the first {HOW_MANY_SEARCHES})" if proposed > HOW_MANY_SEARCHES else ""
    state.updated_request = updated_request
    state.plan = plan
    state.plan_version += 1
    new_topics_outside_scope = [t for t in plan.topics if not state.in_approved_scope(t)]
    question_changed = normalize_topic(plan.research_question) != normalize_topic(state.approved_research_question)
    if state.approved_topics and not new_topics_outside_scope and not question_changed:
        # Same research question and only approved topics: query refinement inside the approved scope keeps
        # the approval (assignment 2B). Any other change needs the user's approval again (user decision).
        state.approved_plan_version = state.plan_version
        state.approved_topics = list(plan.topics)
        note = "Approved: same research question and every topic is inside the scope the user already approved."
    elif state.approved_topics:
        reasons = []
        if new_topics_outside_scope:
            reasons.append(f"new topics {new_topics_outside_scope}")
        if question_changed:
            reasons.append("a changed research question")
        note = f"Not approved: {' and '.join(reasons)} change the approved scope; present this plan at point B."
    else:
        note = "Not approved yet: present this plan to the user at point B before any search."
    state.log_decision(
        "plan_research", rationale, input_summary,
        f"v{state.plan_version}; approved={state.plan_is_approved}; question={plan.research_question!r}; topics={plan.topics}; searches={[s.query for s in plan.searches]}{truncated}", "ok",
    )
    return PlanResult(plan_version=state.plan_version, approved=state.plan_is_approved, approval_note=note, plan=plan).model_dump_json()


async def _run_one_search(state: ResearchState, item: WebSearchItem) -> SearchOutcome:
    message = f"Search term: {item.query}\nReason for searching: {item.reason}"
    try:
        result = await _run_inner(state, search_agent, message)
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
    if not state.plan_is_approved:
        return _refuse(
            state, "search_web", rationale, input_summary, "blocked",
            f"Plan version {state.plan_version} is not approved by the user. Present it with ask_user at point B first." if state.plan
            else "There is no research plan yet. Create one with plan_research and get it approved at point B first.",
        )
    outside = sorted({s.topic for s in searches if not state.in_approved_scope(s.topic)})
    if outside:
        return _refuse(
            state, "search_web", rationale, input_summary, "blocked",
            f"Topics {outside} are outside the approved scope {state.approved_topics}. Use an approved topic, or revise the plan and get approval.",
        )
    used, limit = state.usage.searches, state.limits.max_searches
    if used + len(searches) > limit:
        return _limit_reached(
            state, "search_web", rationale, input_summary,
            f"{used}/{limit} searches used; this batch needs {len(searches)} and only {limit - used} remain.",
        )
    retries = [s.query for s in searches if normalize_topic(s.query) in state.failed_queries]
    if retries and state.usage.retries + len(retries) > state.limits.max_retries:
        return _limit_reached(
            state, "search_web", rationale, input_summary,
            f"{state.usage.retries}/{state.limits.max_retries} retries used; {retries} already failed or came back empty. Rephrase or stop.",
        )
    state.usage.searches += len(searches)
    state.usage.retries += len(retries)
    outcomes = list(await asyncio.gather(*(_run_one_search(state, item) for item in searches)))
    for outcome in outcomes:
        key = normalize_topic(outcome.query)
        if outcome.status == "success":
            state.failed_queries.discard(key)
        else:
            state.failed_queries.add(key)
    state.outcomes.extend(outcomes)
    state.log_decision(
        "search_web", rationale, input_summary,
        "; ".join(f"{o.query!r}: {o.status}, {len(o.sources)} sources" for o in outcomes),
        "ok" if any(o.status == "success" for o in outcomes) else "failed",
    )
    return SearchBatchResult(outcomes=outcomes).model_dump_json()


def _findings_for_writer(state: ResearchState) -> str:
    blocks = []
    in_scope = (o for o in state.outcomes if o.status == "success" and state.in_approved_scope(o.topic))
    for n, outcome in enumerate(in_scope, start=1):
        source_lines = "\n".join(f"  [{s.source_id}] {s.title} - {s.url}" for s in outcome.sources)
        blocks.append(f"Finding {n} (query: {outcome.query}; topic: {outcome.topic})\n{outcome.summary}\nSources:\n{source_lines}")
    return "\n\n".join(blocks)


_BRACKETS = re.compile(r"\[([^\[\]]*)\]")
_SOURCE_ID = re.compile(r"\bS\d+\b")
_VALID_GROUP = re.compile(r"^\s*S\d+(?:\s*[,;]\s*S\d+)*\s*$")
_LEFTOVER_URL = re.compile(r"(?:\b[a-z][a-z0-9+.-]*://|\bwww\.|\bmailto:)[^\s<>\"]+", re.IGNORECASE)
_LINK_TARGET = re.compile(r"\]\(\s*<?([^)\s>]+)")  # Markdown link targets, e.g. [text](//host/x)


def cited_source_ids(text: str) -> list[str]:
    """Every source ID (a whole token such as S3) inside square brackets ([S3], [S3, S5], [S3][S5], also
    malformed groups such as [S1–S9]), in order of first appearance."""
    ids: list[str] = []
    for group in _BRACKETS.findall(text):
        for source_id in _SOURCE_ID.findall(group):
            if source_id not in ids:
                ids.append(source_id)
    return ids


_URL_CONTINUES = re.compile(r"[A-Za-z0-9/\-_%?=&#~+@]|[.,;:](?=[A-Za-z0-9/])")
_HREF = re.compile(r'(?:href|src)="([^"]*)"')


def _neutralize_source_lines(text: str, received_urls: set[str], received_text: set[str]) -> str:
    """In lines that carry a received URL (the code-built Sources list and its copies), blank out the saved
    titles and queries: they may contain host names or brackets, and they were received, not written."""
    items = sorted((t for t in received_text if t), key=len, reverse=True)
    lines = []
    for line in text.split("\n"):
        if items and any(url in line for url in received_urls):
            # Received URLs are protected by placeholders, so blanking a title never cuts into a URL; anything
            # glued to a received URL (an invented deep link) is restored with it and still checked.
            protected = sorted((u for u in received_urls if u in line), key=len, reverse=True)
            for n, url in enumerate(protected):
                line = line.replace(url, f"\x00{n}\x00")
            for item in items:
                line = line.replace(item, " ")
            for n, url in enumerate(protected):
                line = line.replace(f"\x00{n}\x00", url)
        lines.append(line)
    return "\n".join(lines)


def urls_in(text: str, received_urls: set[str] | frozenset = frozenset()) -> list[str]:
    """Links in the text that are not received URLs, compared exactly.

    Every scheme://, www. or mailto: token must be exactly a received URL (an invented deep link that only
    starts with a received URL is caught), and every link target the Markdown renders to (inline,
    reference-style, autolinks) must be a received URL."""
    from email_agent import render_html  # the same renderer that builds the HTML part that is sent

    text = html.unescape(text)
    found: list[str] = []
    for match in _LEFTOVER_URL.finditer(text):
        start = match.start()
        exact = max((u for u in received_urls if text.startswith(u, start)), key=len, default=None)
        if exact is not None and not _URL_CONTINUES.match(text, start + len(exact)):
            continue
        token = match.group(0).rstrip(".,;:)*_'`]")
        if token not in found:
            found.append(token)
    for target in (html.unescape(t) for t in _HREF.findall(render_html(text))):
        if target not in received_urls and target not in found:
            found.append(target)
    return found


def check_citations(text: str, allowed_ids: set[str], received_urls: set[str],
                    received_text: set[str] | frozenset = frozenset(), user_text: set[str] | frozenset = frozenset()) -> list[str]:
    """Problems that make a report (or a message) refer to something the research did not receive.

    received_text: titles and queries of saved sources, ignored only on lines that carry a received URL.
    user_text: text the user wrote (e.g. assumptions), which is not model output and is ignored."""
    problems = []
    text = html.unescape(text)
    for item in sorted((t for t in user_text if t), key=len, reverse=True):
        text = text.replace(item, " ")
    text = _neutralize_source_lines(text, set(received_urls), set(received_text))
    malformed = [g for g in _BRACKETS.findall(text) if _SOURCE_ID.search(g) and not _VALID_GROUP.match(g)]
    if malformed:
        problems.append(f"uses citation forms that cannot be checked (cite each ID, e.g. [S1][S2]): {malformed[:5]}")
    unknown = [i for i in cited_source_ids(text) if i not in allowed_ids]
    if unknown:
        problems.append(f"cites source IDs that were not given to it: {unknown}")
    invented = urls_in(text, set(received_urls))
    if invented:
        problems.append(f"contains links that the search did not return: {invented[:5]}")
    return problems


_CODE_SECTIONS = re.compile(
    r"^(#{1,6})\s*(assumptions|limitations|information gaps|sources|references|bibliography)\s*:?\s*$", re.IGNORECASE
)
_HEADING = re.compile(r"^(#{1,6})\s")
_FENCE = re.compile(r"^\s{0,3}(```|~~~)")


def strip_code_sections(markdown: str) -> tuple[str, list[str]]:
    """Remove sections the code adds itself, only when the heading is exactly one of those titles (so
    "Sources of renewable energy" is kept), ignoring anything inside fenced code blocks."""
    kept, removed = [], []
    in_fence, skipping_level = False, None
    for line in markdown.split("\n"):
        if _FENCE.match(line):
            in_fence = not in_fence
        heading = None if in_fence else _HEADING.match(line)
        if heading and skipping_level is not None and len(heading.group(1)) <= skipping_level:
            skipping_level = None
        reserved = None if in_fence else _CODE_SECTIONS.match(line)
        if reserved and skipping_level is None:
            skipping_level = len(reserved.group(1))
            removed.append(reserved.group(2))
            continue
        if skipping_level is None:
            kept.append(line)
    return "\n".join(kept).rstrip(), removed


def _received_text(state: ResearchState) -> set[str]:
    return {src.title for src in state.sources.values()} | {src.query for src in state.sources.values()}


def _user_text(state: ResearchState) -> set[str]:
    return {c.answer for c in state.clarifications if c.answer}


def _report_text(report: ReportData) -> str:
    body, _ = strip_code_sections(report.markdown_report)
    return "\n".join([report.short_summary, body, *report.findings, *report.conclusions,
                      *report.assumptions, *report.limitations, *report.information_gaps, *report.follow_up_questions])


def compose_report(state: ResearchState, report: ReportData, cited: list[str]) -> ReportData:
    """Add the sections the code is responsible for: assumptions (including the user's), limitations,
    information gaps, and the sources list built only from saved, actually received sources."""
    assumptions = list(report.assumptions)
    for c in state.clarifications:
        if c.kind == "assume":
            note = f" ({c.answer})" if c.answer else ""
            assumptions.append(f"The user asked to proceed on explicit assumptions for: {'; '.join(c.questions)}{note}.")
    def section(title: str, items: list[str]) -> str:
        return f"## {title}\n\n" + ("\n".join(f"- {item}" for item in items) if items else "- None stated.")
    sources = "\n".join(
        f"- [{sid}] {state.sources[sid].title} — {state.sources[sid].url} (query: \"{state.sources[sid].query}\")" for sid in cited
    )
    body, _ = strip_code_sections(report.markdown_report)
    markdown = "\n\n".join([
        body,
        section("Assumptions", assumptions),
        section("Limitations", report.limitations),
        section("Information gaps", report.information_gaps),
        "## Sources\n\n" + sources,
    ])
    return report.model_copy(update={"assumptions": assumptions, "markdown_report": markdown})


@function_tool(failure_error_function=_log_rejected_call("write_report"))
async def write_report(ctx: RunContextWrapper[ResearchState], research_question: str, focus_notes: str, rationale: str) -> str:
    """Write (or rewrite) the report by running the writer agent on the successful findings in the approved scope.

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
    if state.plan is not None and not state.plan_is_approved:
        return _refuse(
            state, "write_report", rationale, input_summary, "blocked",
            f"Plan version {state.plan_version} is not approved; a changed scope needs the user's approval at point B before the report.",
        )
    findings = _findings_for_writer(state)
    if not findings:
        return _refuse(state, "write_report", rationale, input_summary, "blocked", "There are no successful findings inside the approved scope to write from yet.")
    message = f"Research question: {research_question}\nFocus notes: {focus_notes or '(none)'}\n\nFindings:\n{findings}"
    if refused := _check_retry(state, "write_report", rationale, input_summary):
        return refused
    try:
        result = await _run_inner(state, writer_agent, message)
        report = ReportData.model_validate(result.final_output)
    except Exception as exc:  # noqa: BLE001
        state.failed_actions.add("write_report")
        return _refuse(state, "write_report", rationale, input_summary, "failed", f"Writer failed: {type(exc).__name__}: {exc}")
    allowed = {s.source_id for o in state.outcomes if o.status == "success" and state.in_approved_scope(o.topic) for s in o.sources}
    text = _report_text(report)
    problems = check_citations(text, allowed, {src.url for src in state.sources.values()}, _received_text(state), _user_text(state))
    cited = cited_source_ids(text)
    if not cited:
        problems.append("cites no source at all")
    if problems:
        state.failed_actions.add("write_report")
        return _refuse(
            state, "write_report", rationale, input_summary, "failed",
            "The report was rejected because it " + "; and it ".join(problems) + ". Write it again citing only the given source IDs and no URLs.",
        )
    state.failed_actions.discard("write_report")
    state.report = compose_report(state, report, cited)
    state.report_cited_ids = cited
    state.report_version += 1
    state.report_after_clarifications = len(state.clarifications)
    state.report_after_findings = state.successful_findings
    _, stripped = strip_code_sections(report.markdown_report)
    note = f"; removed writer sections {stripped} (added by code)" if stripped else ""
    state.log_decision("write_report", rationale, input_summary, f"v{state.report_version}; cites {cited}{note}; summary={report.short_summary!r}", "ok")
    return state.report.model_dump_json()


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
        point: A = before any plan exists (missing details that change the search); B = review of the current plan (before the first search, or after a substantial change of scope, including a changed audience or research question even if the topic names stayed the same); C = after successful findings, when the user must choose a direction or can close a gap.
        context: Short context shown above the questions. For B, the current plan is appended by code. For C, give a short summary of the findings.
        questions: One to three focused questions about details not clarified yet, each with suggested options or an empty list.
        rationale: One short sentence: why the user's answer is needed now.
    """
    state = ctx.context
    input_summary = f"point={point}; questions={[q.text for q in questions]}"
    if getattr(ctx, "tool_call_id", None) in state.blocked_call_ids:
        return _refuse(state, "ask_user", rationale, input_summary, "blocked", "Another call that waits for the user (ask_user or send_report) came first in this turn.")
    if state.pending_question is not None:
        return _refuse(state, "ask_user", rationale, input_summary, "blocked", f"Question {state.pending_question.question_id} is already waiting for an answer.")
    if state.pending_send is not None:
        return _refuse(state, "ask_user", rationale, input_summary, "blocked", f"Message {state.pending_send.send_id} is waiting for the user's send decision.")
    if point == "A" and state.plan is not None:
        return _refuse(state, "ask_user", rationale, input_summary, "blocked", "Point A is only for before the plan is formed; a plan already exists. Use point B to change the plan.")
    if point == "B" and state.plan is None:
        return _refuse(state, "ask_user", rationale, input_summary, "blocked", "Point B needs a plan; call plan_research first.")
    if point == "B" and state.plan_is_approved and state.user_approved_version == state.plan_version:
        return _refuse(state, "ask_user", rationale, input_summary, "blocked", f"The user already approved plan version {state.plan_version}; no new approval is needed.")
    if point == "C" and not any(o.status == "success" for o in state.outcomes):
        return _refuse(state, "ask_user", rationale, input_summary, "blocked", "Point C needs initial findings; there are no successful searches yet.")
    # A and C ask about details; asking again about a clarified detail is refused. B asks for a decision on
    # a specific plan version, so the same wording for a new version is not a repeat.
    repeated = [q.text for q in questions if state.already_asked(q.text)] if point != "B" else []
    if repeated:
        return _refuse(state, "ask_user", rationale, input_summary, "blocked", f"Already asked and answered: {repeated}. Use the earlier answers instead of asking again.")
    if state.usage.manager_runs >= state.limits.max_manager_runs:
        return _limit_reached(
            state, "ask_user", rationale, input_summary,
            f"{state.usage.manager_runs}/{state.limits.max_manager_runs} manager runs used; there is no run left to act on an answer, so do not ask. Finish and explain what is missing.",
        )
    if state.usage.clarification_rounds >= state.limits.max_clarification_rounds:
        needs_approval = "" if state.plan_is_approved else " The current plan is not approved, so no search or report may run: finish and explain what is missing."
        return _limit_reached(
            state, "ask_user", rationale, input_summary,
            f"{state.usage.clarification_rounds}/{state.limits.max_clarification_rounds} clarification rounds used; you cannot ask the user again.{needs_approval}",
        )
    plan_version = None
    if point == "B":
        # The plan shown for approval is taken from the state, so the user approves exactly what will be searched.
        context = f"{context}\n\n{render_plan(state)}"
        plan_version = state.plan_version
        # Asking about an inherited approval means the manager sees a substantial change: the version is no
        # longer approved until the user decides.
        if state.plan_is_approved:
            state.approved_plan_version = None
    # The SDK has already validated the arguments against the schema (1-3 questions, point A/B/C).
    request = ClarificationRequest(point=point, context=context, questions=questions)
    pending = PendingQuestion(research_id=state.research_id, question_id=f"q-{uuid.uuid4().hex[:8]}", request=request, plan_version=plan_version)
    state.pending_question = pending
    state.usage.clarification_rounds += 1  # every question that waits for the user is one round (B included)
    state.log_decision("ask_user", rationale, input_summary, f"waiting for answer to {pending.question_id}", "ok")
    return pending.model_dump_json()


def email_settings() -> tuple[str, str, str]:
    """(mode, recipient, channel) from .env. The model never chooses the recipient."""
    mode = (os.getenv("EMAIL_MODE") or "simulate").strip().lower()
    mode = "send" if mode == "send" else "simulate"
    recipient = (os.getenv("EMAIL_RECIPIENT") or "").strip() or (os.getenv("EMAIL_ADDRESS") or "").strip()
    if mode == "send":
        channel = f"Email via SMTP ({os.getenv('EMAIL_SMTP_SERVER') or 'server not configured'}) from {os.getenv('EMAIL_ADDRESS') or 'sender not configured'}"
    else:
        channel = "Email — SIMULATION (the message is shown, nothing is sent)"
    return mode, recipient, channel


@function_tool(failure_error_function=_log_rejected_call("send_report"))
async def send_report(ctx: RunContextWrapper[ResearchState], rationale: str) -> str:
    """Prepare the current report as an email and stop the run until the user approves or rejects sending it.

    This tool never sends anything itself. It runs the email agent to draft the message, then the UI
    shows the channel, recipient, subject and final content; only the user's explicit approval sends
    it (or shows it, in simulation mode). Calling this tool ends the current manager run.
    Returns a PendingSend as JSON.

    Args:
        rationale: One short sentence: why offering to send the report is the right next action.
    """
    state = ctx.context
    input_summary = f"report v{state.report_version}"
    if blocked := _pending_block(ctx, "send_report", rationale, input_summary):
        return blocked
    if not state.report_is_current:
        return _refuse(state, "send_report", rationale, input_summary, "blocked", "There is no current report to send: findings or answers arrived after the last report (or none was written). Call write_report again first.")
    if any(record.report_version == state.report_version for record in state.sends):
        return _refuse(state, "send_report", rationale, input_summary, "blocked", f"Report version {state.report_version} was already offered for sending; finish now.")
    mode, recipient, channel = email_settings()
    if mode == "send" and not ((os.getenv("EMAIL_ADDRESS") or "").strip() and (os.getenv("EMAIL_SMTP_SERVER") or "").strip()):
        return _refuse(state, "send_report", rationale, input_summary, "failed",
                       "Sending is not configured (EMAIL_ADDRESS and EMAIL_SMTP_SERVER in .env); the report stays in the UI.")
    if refused := _check_retry(state, "send_report", rationale, input_summary):
        return refused
    try:
        result = await _run_inner(state, email_agent, state.report.markdown_report)
        draft = EmailDraft.model_validate(result.final_output)
    except Exception as exc:  # noqa: BLE001
        state.failed_actions.add("send_report")
        return _refuse(state, "send_report", rationale, input_summary, "failed", f"Email agent failed: {type(exc).__name__}: {exc}")
    cited = set(state.report_cited_ids)
    received = {src.url for src in state.sources.values()}
    problems = check_citations("\n".join([draft.subject, draft.text_body]), cited, received, _received_text(state), _user_text(state))
    if problems:
        state.failed_actions.add("send_report")
        return _refuse(state, "send_report", rationale, input_summary, "failed", "The email draft was rejected because it " + "; and it ".join(problems) + ".")
    state.failed_actions.discard("send_report")
    pending = PendingSend(
        research_id=state.research_id, send_id=f"m-{uuid.uuid4().hex[:8]}", report_version=state.report_version,
        channel=channel, mode=mode,
        recipient=recipient or ("(no recipient configured — simulation only)" if mode == "simulate" else "(no recipient configured — type one in the Recipient box)"),
        recipient_configured=bool(recipient),
        subject=draft.subject, text_body=draft.text_body, html_body=render_html(draft.text_body),
    )
    state.pending_send = pending
    state.log_decision("send_report", rationale, input_summary, f"waiting for send decision on {pending.send_id} ({mode}, to {pending.recipient})", "ok")
    return pending.model_dump_json()


def render_plan(state: ResearchState) -> str:
    plan = state.plan
    lines = [f"**Plan version {state.plan_version}**", f"Research question: {plan.research_question}", "Topics: " + "; ".join(plan.topics), "Proposed searches:"]
    lines += [f"- [{item.topic}] {item.query} - {item.reason}" for item in plan.searches]
    return "\n".join(lines)


RESEARCH_TOOLS = [plan_research, search_web, write_report, ask_user, send_report]


def tool_catalog() -> list[dict]:
    """Name, description and input schema of every tool (for documentation and tests)."""
    return [{"name": t.name, "description": t.description, "input_schema": t.params_json_schema} for t in RESEARCH_TOOLS]


if __name__ == "__main__":
    print(json.dumps(tool_catalog(), indent=2))
