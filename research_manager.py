"""Infrastructure around the manager agent: runs the SDK, streams progress, and reports the outcome.

There is no research sequence here. The only agent this code runs is the manager; the manager
decides which tools to call and in what order.
"""

from agents import Runner, trace, gen_trace_id

from manager_agent import manager_agent
from research_state import ResearchState


def render_pending_question(state: ResearchState) -> str:
    pending = state.pending_question
    request = pending.request
    lines = [f"### Waiting for your answer (point {request.point}, question `{pending.question_id}`)", "", request.context, ""]
    for n, question in enumerate(request.questions, start=1):
        lines.append(f"{n}. {question.text}")
        if question.options:
            lines.append("   Options: " + " / ".join(question.options))
    return "\n".join(lines)


class ResearchManager:

    async def run(self, query: str):
        """Run the manager agent on a new research request, yielding status updates and the outcome."""
        state = ResearchState(original_request=query)
        trace_id = gen_trace_id()
        log: list[str] = []
        with trace("Research trace", trace_id=trace_id):
            log.append(f"Starting research `{state.research_id}`. Trace: https://platform.openai.com/traces/trace?trace_id={trace_id}")
            yield "\n\n".join(log)
            result = Runner.run_streamed(manager_agent, query, context=state)
            async for event in result.stream_events():
                if event.type == "run_item_stream_event" and event.name == "tool_called":
                    log.append(f"Manager requested `{getattr(event.item.raw_item, 'name', 'tool')}`...")
                    yield "\n\n".join(log)

        if state.pending_question is not None:
            yield "\n\n".join(log + [render_pending_question(state)])
        elif state.report is not None:
            yield state.report.markdown_report
        else:
            yield "\n\n".join(log + [f"Research ended without a report: {result.final_output}"])
