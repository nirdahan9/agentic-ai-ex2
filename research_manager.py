"""Infrastructure around the manager agent: conversations, pause and resume, limits, failures and logs.

There is no research sequence here. The only agent this code runs is the manager; the manager decides
which tools to call and in what order. The code keeps one ResearchSession per conversation, validates
replies, enforces the approval rule and the run limits, stops runs cleanly, and saves a JSON log.
"""

import asyncio
import contextlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from agents import Runner, gen_trace_id, trace
from agents.exceptions import MaxTurnsExceeded

from contracts import AnswerKind, Clarification
from manager_agent import manager_agent
from research_state import ResearchState

LOG_DIR = Path(os.getenv("RESEARCH_LOG_DIR") or "logs")


class InvalidReply(ValueError):
    """The user's action was rejected before anything ran; the research is unchanged."""


def render_pending_question(state: ResearchState) -> str:
    pending = state.pending_question
    request = pending.request
    lines = [f"### Waiting for your answer (point {request.point}, question `{pending.question_id}`)", "", request.context, ""]
    for n, question in enumerate(request.questions, start=1):
        lines.append(f"{n}. {question.text}")
        if question.options:
            lines.append("   Options: " + " / ".join(question.options))
    lines.append("")
    if request.point == "B":
        lines.append(f"Click **Approve plan** to approve plan version {pending.plan_version}, or type the changes you want and click **Submit answer**. You can also **Cancel**.")
    else:
        lines.append("Type your answer (free text or one of the options; for several questions, one line per question number) and click **Submit answer**, click **Proceed on assumptions**, or **Cancel**.")
    return "\n".join(lines)


def build_answer_message(state: ResearchState, clarification: Clarification) -> str:
    """The message that carries the user's reply back to the manager (local state does not reach the model by itself)."""
    head = f"User reply to question {clarification.question_id} (point {clarification.point})"
    if clarification.kind == "approve_plan":
        return f"{head}: the user APPROVED plan version {clarification.plan_version}. Approved topics: {state.approved_topics}. You may now search within these topics."
    if clarification.kind == "assume":
        extra = f" User note: {clarification.answer}" if clarification.answer else ""
        return f"{head}: the user asks you to proceed on explicit assumptions for the open questions {clarification.questions}.{extra}"
    if clarification.point == "B":
        return f"{head}: the user did NOT approve plan version {clarification.plan_version} and asks for these changes: {clarification.answer}"
    return f"{head}: {clarification.answer}"


def limits_reached(state: ResearchState) -> list[str]:
    u, lim = state.usage, state.limits
    checks = [("searches", u.searches, lim.max_searches), ("clarification rounds", u.clarification_rounds, lim.max_clarification_rounds),
              ("retries", u.retries, lim.max_retries), ("manager runs", u.manager_runs, lim.max_manager_runs)]
    return [f"{name} {used}/{limit}" for name, used, limit in checks if used >= limit]


def summarize_progress(state: ResearchState) -> str:
    """What was completed and what is missing, shown whenever a research ends without a current report."""
    done, missing = [], []
    if state.plan is None:
        missing.append("No research plan was created.")
    elif state.plan_is_approved:
        done.append(f"Plan version {state.plan_version} is approved (topics: {', '.join(state.approved_topics)}).")
    else:
        missing.append(f"Plan version {state.plan_version} was never approved, so no search or report could run on it.")
    succeeded = [o for o in state.outcomes if o.status == "success"]
    failed = [o for o in state.outcomes if o.status != "success"]
    if state.outcomes:
        done.append(f"{len(succeeded)} searches succeeded with {len(state.sources)} sources; {len(failed)} failed or came back empty.")
    if state.plan is not None:
        covered = {o.topic.lower() for o in succeeded}
        uncovered = [t for t in state.plan.topics if t.lower() not in covered]
        if uncovered:
            missing.append(f"Topics without findings: {', '.join(uncovered)}.")
    if state.report is None:
        missing.append("No report was written.")
    elif not state.report_is_current:
        missing.append("The report was written before your latest answer and does not reflect it.")
    else:
        done.append("A report was written.")
    u, lim = state.usage, state.limits
    usage = (f"searches {u.searches}/{lim.max_searches}, clarification rounds {u.clarification_rounds}/{lim.max_clarification_rounds}, "
             f"retries {u.retries}/{lim.max_retries}, manager runs {u.manager_runs}/{lim.max_manager_runs}")
    lines = ["#### What was completed"] + [f"- {d}" for d in done or ["Nothing yet."]]
    lines += ["#### What is missing"] + [f"- {m}" for m in missing or ["Nothing."]]
    lines.append(f"Usage: {usage}.")
    return "\n".join(lines)


class ResearchSession:
    """One conversation: one research, its state, and the manager's conversation history."""

    def __init__(self, query: str, conversation_id: str | None = None, client_id: str | None = None):
        self.conversation_id = conversation_id or f"c-{uuid.uuid4().hex[:8]}"
        self.client_id = client_id  # the browser session that started it (used only to spot a repeated click)
        self.state = ResearchState(original_request=query, conversation_id=self.conversation_id)
        self.history: list | str = query
        self.log: list[str] = [f"Research `{self.state.research_id}` (each manager run is a trace grouped by this ID)."]
        self.created_at = datetime.now(timezone.utc)
        self._running = False  # code-level guard against a second run of the same conversation
        self._task: asyncio.Task | None = None
        self._result = None
        self._cancel_requested = False

    # ----- public actions -----

    async def start(self):
        if self.state.usage.manager_runs > 0 or self._running or self.state.status != "working":
            raise InvalidReply(f"This research cannot be started again (status: {self.state.status}).")
        self._running = True
        async with contextlib.aclosing(self._run_manager()) as run:
            async for update in run:
                yield update

    async def answer(self, research_id: str, question_id: str, kind: AnswerKind, text: str = "", shown_plan_version: int | None = None):
        """Record the user's reply to the pending question and continue the same manager.

        shown_plan_version: for an approval, the plan version the page showed; a different version is refused."""
        state = self.state
        if self._running:
            raise InvalidReply("The manager is already running for this research; wait for it to stop.")
        pending = state.pending_question
        text = (text or "").strip()
        if research_id != state.research_id:
            raise InvalidReply(f"Research {research_id} is not this conversation's research ({state.research_id}).")
        if state.status != "waiting" or pending is None:
            raise InvalidReply("There is no question waiting for an answer in this research.")
        if question_id != pending.question_id:
            raise InvalidReply(f"Question {question_id} is not the pending question ({pending.question_id}).")
        point = pending.request.point
        if kind == "approve_plan" and (point != "B" or pending.plan_version != state.plan_version):
            raise InvalidReply("Only the plan shown at point B can be approved.")
        if kind == "approve_plan" and shown_plan_version is not None and shown_plan_version != pending.plan_version:
            raise InvalidReply(f"The plan changed to version {pending.plan_version} after you looked at version {shown_plan_version}. Review it, then approve.")
        if kind == "approve_plan" and text:
            raise InvalidReply("You typed text and clicked Approve plan. To change the plan, click Submit answer; to approve it unchanged, clear the text first.")
        if kind == "assume" and point == "B":
            raise InvalidReply("Proceeding on assumptions does not approve a plan. Approve the plan or describe the changes.")
        if kind == "answer" and not text:
            raise InvalidReply("The answer is empty. Type an answer, proceed on assumptions, or cancel.")

        clarification = Clarification(
            question_id=pending.question_id, point=point, questions=[q.text for q in pending.request.questions],
            kind=kind, answer=text, plan_version=pending.plan_version,
        )
        state.clarifications.append(clarification)
        state.pending_question = None
        if kind == "approve_plan":
            state.approved_plan_version = state.plan_version
            state.user_approved_version = state.plan_version
            state.approved_topics = list(state.plan.topics)
            state.approved_research_question = state.plan.research_question
        if kind == "cancel":
            self._finish_cancelled("Research cancelled by the user while waiting for an answer.")
            yield self.render()
            return
        self._running = True
        self.log.append(f"Your reply to `{pending.question_id}` was recorded ({kind}).")
        self.history = list(self.history) + [{"role": "user", "content": build_answer_message(state, clarification)}]
        async with contextlib.aclosing(self._run_manager()) as run:
            async for update in run:
                yield update

    def cancel(self) -> str:
        """Cancel the research at any time: while waiting, or while the manager is running."""
        state = self.state
        if state.status in ("completed", "cancelled", "failed"):
            raise InvalidReply(f"The research is already {state.status}.")
        if self._running:
            self._cancel_requested = True
            if self._result is not None:
                self._result.cancel()
            if self._task is not None:
                self._task.cancel()
            self._finish_cancelled("Research cancelled by the user while the manager was running.")
        else:
            self._finish_cancelled("Research cancelled by the user while waiting for an answer.")
        return self.render()

    def _record_pending_as_cancelled(self) -> None:
        pending = self.state.pending_question
        if pending is not None:
            self.state.clarifications.append(Clarification(
                question_id=pending.question_id, point=pending.request.point,
                questions=[q.text for q in pending.request.questions], kind="cancel", answer="", plan_version=pending.plan_version,
            ))
            self.state.pending_question = None

    # ----- running the manager -----

    async def _run_manager(self):
        """Run the manager once (first run or resume). Ends in waiting, completed, cancelled or failed."""
        state = self.state
        getter: asyncio.Future | None = None
        try:
            if state.usage.manager_runs >= state.limits.max_manager_runs:
                self._fail(f"Run limit reached: {state.usage.manager_runs}/{state.limits.max_manager_runs} manager runs used.")
                yield self.render()
                return
            state.status = "working"
            self._cancel_requested = False
            yield self.render()
            if self._cancel_requested or state.status != "working":
                return  # cancelled while the page showed "working": the run never starts
            state.usage.manager_runs += 1

            updates: asyncio.Queue = asyncio.Queue()
            self._task = asyncio.create_task(self._drive(updates))
            while True:
                getter = asyncio.ensure_future(updates.get())
                done, _ = await asyncio.wait({self._task, getter}, return_when=asyncio.FIRST_COMPLETED)
                if getter in done:
                    getter = None
                    yield self.render()
                    continue
                break
            await self._settle()
            yield self.render()
        finally:
            # Also reached when the generator is closed or cancelled early: stop the run, never leave it in the background.
            if getter is not None and not getter.done():
                getter.cancel()
            task = self._task
            if task is not None and not task.done():
                if self._result is not None:
                    self._result.cancel()
                task.cancel()
                with contextlib.suppress(BaseException):
                    await asyncio.wait({task}, timeout=2)  # let _drive save the history and token usage
            if state.status == "working":
                self._fail("The run was interrupted because the page stopped listening (closed or reloaded).")
            self._task = None
            self._result = None
            self._running = False
            self._save_log()

    async def _drive(self, updates: asyncio.Queue) -> None:
        """Runs in its own task, so the trace context is entered and exited in the same context."""
        trace_id = gen_trace_id()
        self.log.append(f"Manager run trace: https://platform.openai.com/traces/trace?trace_id={trace_id}")
        with trace("Research trace", trace_id=trace_id, group_id=self.state.research_id):
            result = Runner.run_streamed(manager_agent, self.history, context=self.state, max_turns=self.state.limits.manager_max_turns)
            self._result = result
            try:
                async for event in result.stream_events():
                    if event.type == "run_item_stream_event" and event.name == "tool_called":
                        self.log.append(f"Manager requested `{getattr(event.item.raw_item, 'name', 'tool')}`...")
                        updates.put_nowait(True)
            finally:
                self._keep_history(result)
                self.state.usage.add_tokens(getattr(getattr(result, "context_wrapper", None), "usage", None))

    async def _settle(self) -> None:
        """Turn the finished run (or its exception) into one of the distinct states."""
        state = self.state
        try:
            await self._task
        except asyncio.CancelledError:
            if not self._cancel_requested:
                self._fail("The run was cancelled unexpectedly.")
            else:
                self._record_pending_as_cancelled()
            return
        except MaxTurnsExceeded:
            if not self._cancel_requested:
                self._fail(f"Run limit reached: the manager used all {state.limits.manager_max_turns} turns of one run.")
            return
        except Exception as exc:  # noqa: BLE001 - shown to the user, never hidden as success
            if not self._cancel_requested:
                self._fail(f"The run failed: {type(exc).__name__}: {exc}")
            return
        if self._cancel_requested:
            self._record_pending_as_cancelled()
            return
        final_output = getattr(self._result, "final_output", "")
        if state.pending_question is not None:
            state.status = "waiting"
        elif state.report_is_current:
            state.status = "completed"
        elif state.report is not None:
            self._fail(f"The manager stopped without updating the report after your latest answer: {final_output}")
        else:
            self._fail(f"The manager finished without a report: {final_output}")

    def _keep_history(self, result) -> None:
        try:
            self.history = result.to_input_list()
        except Exception:  # noqa: BLE001 - keep the last good history
            pass

    def _fail(self, reason: str) -> None:
        self.state.status = "failed"
        self.state.failure_reason = reason
        self.log.append(reason)

    def _finish_cancelled(self, message: str) -> None:
        self._record_pending_as_cancelled()
        self.state.status = "cancelled"
        self.log.append(message)
        self._save_log()

    # ----- output -----

    def render(self) -> str:
        """Status, progress log, the pending question or the end summary, and the report."""
        state = self.state
        parts = [self.render_status(), "\n\n".join(self.log)]
        if state.status == "waiting" and state.pending_question is not None:
            parts.append(render_pending_question(state))
        if state.status in ("failed", "cancelled"):
            parts.append(summarize_progress(state))
        elif state.status == "completed" and limits_reached(state):
            parts.append(f"**Run limits were reached during this research ({', '.join(limits_reached(state))}); "
                         "the report covers only what was found before that.**\n\n" + summarize_progress(state))
        if state.report is not None:
            parts.append(state.report.markdown_report)
        return "\n\n".join(parts)

    def render_status(self) -> str:
        s, u, lim = self.state, self.state.usage, self.state.limits
        if s.plan is None:
            plan = "no plan yet"
        elif s.plan_is_approved:
            plan = f"v{s.plan_version}, approved" + (" by the user" if s.user_approved_version == s.plan_version else " (inside the approved scope)")
        else:
            plan = f"v{s.plan_version}, not approved"
        return "\n\n".join([
            f"**Status: {s.status.upper()}** · conversation `{self.conversation_id}` · research `{s.research_id}`",
            f"Request: {s.original_request}" + (f" → updated: {s.updated_request}" if s.updated_request != s.original_request else ""),
            f"Plan: {plan} · clarifications: {len(s.clarifications)} · findings: {sum(o.status == 'success' for o in s.outcomes)} · sources: {len(s.sources)}",
            f"Usage: searches {u.searches}/{lim.max_searches} · clarification rounds {u.clarification_rounds}/{lim.max_clarification_rounds} · "
            f"retries {u.retries}/{lim.max_retries} · manager runs {u.manager_runs}/{lim.max_manager_runs} · inner agent runs {u.inner_agent_runs} · "
            f"tokens in/out {u.input_tokens}/{u.output_tokens}",
        ] + ([f"Failure: {s.failure_reason}"] if s.status == "failed" and s.failure_reason else []))

    def render_tool_log(self) -> str:
        rows = ["| # | Action | Status | Rationale | Input | Output |", "|---|---|---|---|---|---|"]
        for d in self.state.decisions:
            cells = [str(d.step), d.action, d.status, d.rationale, d.input_summary[:160], d.output_summary[:200]]
            rows.append("| " + " | ".join(c.replace("|", "\\|").replace("\n", " ") for c in cells) + " |")
        return "\n".join(rows) if self.state.decisions else "_No tool calls yet._"

    def snapshot(self) -> dict:
        """Everything saved for this conversation, plus the manager's full history (for documentation)."""
        s = self.state
        return {
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "conversation_id": self.conversation_id,
            "research_id": s.research_id,
            "status": s.status,
            "failure_reason": s.failure_reason,
            "original_request": s.original_request,
            "updated_request": s.updated_request,
            "clarifications": [c.model_dump() for c in s.clarifications],
            "plan": s.plan.model_dump() if s.plan else None,
            "plan_version": s.plan_version,
            "approved_plan_version": s.approved_plan_version,
            "user_approved_version": s.user_approved_version,
            "approved_topics": s.approved_topics,
            "pending_question": s.pending_question.model_dump() if s.pending_question else None,
            "outcomes": [o.model_dump() for o in s.outcomes],
            "sources": [src.model_dump() for src in s.sources.values()],
            "report": s.report.model_dump() if s.report else None,
            "usage": s.usage.model_dump(),
            "limits": s.limits.__dict__,
            "decisions": [d.model_dump() for d in s.decisions],
            "manager_history": self.history if isinstance(self.history, list) else [{"role": "user", "content": self.history}],
        }

    def _save_log(self) -> None:
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            path = LOG_DIR / f"{self.state.research_id}.json"
            path.write_text(json.dumps(self.snapshot(), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001 - a log problem must never break the research
            self.log.append(f"Could not save the log file: {type(exc).__name__}: {exc}")


class SessionRegistry:
    """All conversations of this server run, kept in memory (no database; no recovery after a crash)."""

    def __init__(self):
        self._sessions: dict[str, ResearchSession] = {}

    def create(self, query: str, client_id: str | None = None, dedupe_seconds: float = 5.0) -> ResearchSession:
        """Start a conversation. A repeated click from the same browser session with the same request within
        a few seconds returns the conversation that the first click created, instead of a duplicate research."""
        now = datetime.now(timezone.utc)
        for session in self._sessions.values():
            if (session.client_id == client_id and session.state.original_request == query
                    and (now - session.created_at).total_seconds() < dedupe_seconds):
                return session
        session = ResearchSession(query, client_id=client_id)
        self._sessions[session.conversation_id] = session
        return session

    def get(self, conversation_id: str | None) -> ResearchSession | None:
        return self._sessions.get(conversation_id or "")

    def choices(self) -> list[tuple[str, str]]:
        """(label, conversation_id) pairs for the UI, newest first."""
        items = sorted(self._sessions.values(), key=lambda s: s.created_at, reverse=True)
        return [(f"[{s.state.status}] {s.state.original_request[:60]} · {s.conversation_id}", s.conversation_id) for s in items]


REGISTRY = SessionRegistry()


class ResearchManager:
    """Kept for the lab's entry point: starts a new research session."""

    async def run(self, query: str):
        async for update in REGISTRY.create(query).start():
            yield update
