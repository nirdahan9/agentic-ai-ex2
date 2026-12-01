import json

from agents import Runner

import research_manager
from conftest import ScriptedModel, approved_state, message_with_citations, result, text_message, tool_call
import pytest

from manager_agent import INSTRUCTIONS, AskUserTurnGuard, manager_agent, stop_when_question_is_pending
from research_state import ResearchState
from search_agent import SearchOutcome, search_agent
from test_tools import PLAN, REPORT

ASK = dict(point="A", context="Your request is broad.", questions=[{"text": "Schools or higher education?", "options": ["schools", "higher education"]}], rationale="scope missing")


def test_manager_configuration():
    assert {t.name for t in manager_agent.tools} == {"plan_research", "search_web", "write_report", "ask_user", "send_report"}
    assert manager_agent.handoffs == []
    assert manager_agent.tool_use_behavior is stop_when_question_is_pending
    assert isinstance(manager_agent.hooks, AskUserTurnGuard)
    assert manager_agent.model_settings.parallel_tool_calls is False


def test_manager_instructions_cover_required_topics():
    for heading in ["When to ask the user", "The user's replies", "What counts as sufficient information", "How to use the user's answers", "When to search again", "When to finish"]:
        assert f"## {heading}" in INSTRUCTIONS
    assert "rationale" in INSTRUCTIONS


async def test_ask_user_stops_the_run_and_returns_control(inner_runner):
    inner = inner_runner({})
    model = ScriptedModel([[tool_call("ask_user", "c1", **ASK)], [text_message("should never be reached")]])
    state = ResearchState(original_request="Research AI agents in education")
    run = await Runner.run(manager_agent.clone(model=model), state.original_request, context=state)
    assert model.calls == 1  # the manager did not get another turn
    assert state.pending_question is not None
    assert json.loads(run.final_output)["question_id"] == state.pending_question.question_id
    assert inner.calls == []


async def test_path_is_chosen_by_the_manager_not_by_code(inner_runner):
    """Plan -> search -> write here, only because the scripted model chose it; code imposes no order.

    The scope is already approved, so the new plan inherits the approval (it stays inside the approved topics)."""
    inner = inner_runner({
        "Planner Agent": lambda _: result(PLAN),
        "Search Agent": lambda m: result("Summary", [message_with_citations(search_agent, "Summary", [("Page", f"https://e.example/{len(m)}")])]),
        "Writer Agent": lambda _: result(REPORT),
    })
    model = ScriptedModel([
        [tool_call("plan_research", "c1", updated_request="AI agents in higher education", constraints=[], clarifications=[], plan_feedback="", rationale="request is specific")],
        [tool_call("search_web", "c2", searches=[s.model_dump() for s in PLAN.searches], rationale="plan ready")],
        [tool_call("write_report", "c3", research_question=PLAN.research_question, focus_notes="", rationale="all topics covered")],
        [text_message("The report is ready.")],
    ])
    state = ResearchState(original_request="AI agents in higher education")
    state.approved_topics, state.approved_research_question = list(PLAN.topics), PLAN.research_question
    await Runner.run(manager_agent.clone(model=model), state.original_request, context=state)
    assert [d.action for d in state.decisions] == ["plan_research", "search_web", "write_report"]
    assert [d.rationale for d in state.decisions] == ["request is specific", "plan ready", "all topics covered"]
    assert [name for name, _ in inner.calls] == ["Planner Agent", "Search Agent", "Search Agent", "Writer Agent"]
    assert state.report.findings == REPORT.findings and state.report_cited_ids == ["S1"]

    # A different script gives a different path with the same code: the manager asks first.
    model = ScriptedModel([[tool_call("ask_user", "c1", **ASK)]])
    other = ResearchState(original_request="Research AI agents in education")
    await Runner.run(manager_agent.clone(model=model), other.original_request, context=other)
    assert [d.action for d in other.decisions] == ["ask_user"]


async def test_research_manager_runs_only_the_manager_agent(monkeypatch):
    started = []

    class FakeStream:
        final_output = "done"

        def to_input_list(self):
            return []

        async def stream_events(self):
            return
            yield

    def fake_run_streamed(agent, input, **kwargs):
        started.append((agent, input, kwargs["context"]))
        kwargs["context"].pending_question = None
        return FakeStream()

    monkeypatch.setattr(research_manager.Runner, "run_streamed", staticmethod(fake_run_streamed))
    updates = [u async for u in research_manager.ResearchManager().run("Research AI agents in education")]
    assert len(started) == 1 and started[0][0] is manager_agent
    assert isinstance(started[0][2], ResearchState)
    assert "without a report" in updates[-1]


async def test_invalid_ask_user_returns_to_the_manager_instead_of_stopping(inner_runner):
    too_many = dict(ASK, questions=[{"text": f"q{i}", "options": []} for i in range(4)])
    model = ScriptedModel([[tool_call("ask_user", "c1", **too_many)], [tool_call("ask_user", "c2", **ASK)]])
    state = ResearchState(original_request="Research AI agents in education")
    await Runner.run(manager_agent.clone(model=model), state.original_request, context=state)
    assert model.calls == 2  # the refusal went back to the manager, which corrected its call
    assert state.pending_question is not None and len(state.pending_question.request.questions) == 1
    assert [(d.action, d.status) for d in state.decisions] == [("ask_user", "failed"), ("ask_user", "ok")]  # rejected call logged


async def test_refused_ask_user_while_a_question_is_pending_does_not_end_the_run(inner_runner):
    state = ResearchState(original_request="r")
    model = ScriptedModel([[tool_call("ask_user", "c1", **ASK)]])
    await Runner.run(manager_agent.clone(model=model), "r", context=state)
    first = state.pending_question.question_id
    model = ScriptedModel([[tool_call("ask_user", "c2", **ASK)], [text_message("stopping")]])
    await Runner.run(manager_agent.clone(model=model), "r", context=state)
    assert model.calls == 2  # the refusal mentions the pending ID but is not a created question
    assert state.pending_question.question_id == first


@pytest.mark.parametrize("order", ["search_first", "ask_first"])
async def test_search_in_the_same_turn_as_ask_user_never_runs(inner_runner, order):
    """The plan is approved and findings exist, so only the same-turn guard can stop this search."""
    inner = inner_runner({"Search Agent": lambda m: result("Summary", [message_with_citations(search_agent, "Summary", [("Page", "https://e.example/")])])})
    state = approved_state(PLAN, "Research AI agents in education")
    state.outcomes.append(SearchOutcome(query="earlier", topic="teaching", status="success", summary="s", sources=[]))
    search = tool_call("search_web", "s1", searches=[PLAN.searches[0].model_dump()], rationale="eager")
    ask = tool_call("ask_user", "a1", **dict(ASK, point="C"))
    model = ScriptedModel([[search, ask] if order == "search_first" else [ask, search]])
    await Runner.run(manager_agent.clone(model=model), state.original_request, context=state)
    assert inner.calls == [] and [o.query for o in state.outcomes] == ["earlier"]
    assert state.pending_question is not None and model.calls == 1
    statuses = {d.action: d.status for d in state.decisions}
    assert statuses == {"search_web": "blocked", "ask_user": "ok"}
