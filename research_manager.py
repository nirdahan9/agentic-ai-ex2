"""Infrastructure around the manager agent: runs the SDK, streams progress, takes the user's answers and
continues the same manager.

There is no research sequence here. The only agent this code runs is the manager; the manager decides
which tools to call and in what order. The code validates answers, records them, and enforces the
approval rule (only an explicit approval of the shown plan version approves it).
"""

from agents import Runner, gen_trace_id, trace

from contracts import AnswerKind, Clarification
from manager_agent import manager_agent
from research_state import ResearchState


class InvalidReply(ValueError):
    """The user's reply was rejected before anything ran; the pending question is unchanged."""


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


class ResearchSession:
    """One research conversation: its state and the manager's conversation history."""

    def __init__(self, query: str):
        self.state = ResearchState(original_request=query)
        self.history: list | str = query
        self.log: list[str] = [f"Research `{self.state.research_id}` (each manager run is a trace grouped by this ID)."]

    async def start(self):
        async for update in self._run_manager():
            yield update

    async def answer(self, question_id: str, kind: AnswerKind, text: str = ""):
        """Record the user's reply to the pending question and continue the same manager."""
        state = self.state
        pending = state.pending_question
        text = (text or "").strip()
        if state.status != "waiting" or pending is None:
            raise InvalidReply("There is no question waiting for an answer in this research.")
        if question_id != pending.question_id:
            raise InvalidReply(f"Question {question_id} is not the pending question ({pending.question_id}).")
        point = pending.request.point
        if kind == "approve_plan" and (point != "B" or pending.plan_version != state.plan_version):
            raise InvalidReply("Only the plan shown at point B can be approved.")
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
            state.status = "cancelled"
            self.log.append("Research cancelled by the user.")
            yield self.render()
            return
        self.log.append(f"Your reply to `{pending.question_id}` was recorded ({kind}).")
        self.history = list(self.history) + [{"role": "user", "content": build_answer_message(state, clarification)}]
        async for update in self._run_manager():
            yield update

    async def _run_manager(self):
        self.state.status = "working"
        yield self.render()
        trace_id = gen_trace_id()
        self.log.append(f"Manager run trace: https://platform.openai.com/traces/trace?trace_id={trace_id}")
        with trace("Research trace", trace_id=trace_id, group_id=self.state.research_id):
            result = Runner.run_streamed(manager_agent, self.history, context=self.state)
            async for event in result.stream_events():
                if event.type == "run_item_stream_event" and event.name == "tool_called":
                    self.log.append(f"Manager requested `{getattr(event.item.raw_item, 'name', 'tool')}`...")
                    yield self.render()
        self.history = result.to_input_list()
        if self.state.pending_question is not None:
            self.state.status = "waiting"
        elif self.state.report_is_current:
            self.state.status = "completed"
        elif self.state.report is not None:
            self.state.status = "failed"
            self.log.append(f"The manager stopped without updating the report after your latest answer: {result.final_output}")
        else:
            self.state.status = "failed"
            self.log.append(f"Research ended without a report: {result.final_output}")
        yield self.render()

    def render(self) -> str:
        parts = [f"**Status:** {self.state.status}", "\n\n".join(self.log)]
        if self.state.status == "waiting":
            parts.append(render_pending_question(self.state))
        if self.state.report is not None:
            parts.append(self.state.report.markdown_report)
        return "\n\n".join(parts)


class ResearchManager:
    """Kept for the lab's entry point: starts a new research session."""

    async def run(self, query: str):
        async for update in ResearchSession(query).start():
            yield update
