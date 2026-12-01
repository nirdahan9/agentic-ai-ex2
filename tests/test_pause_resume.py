"""Section 3: pause and resume, separate conversations, double runs, run limits and failure handling (offline)."""

import asyncio
import dataclasses
import json

import pytest

import research_manager
from conftest import ScriptedModel, approved_state, invoke, message_with_citations, result, text_message, tool_call
from manager_agent import manager_agent
from research_manager import InvalidReply, SessionRegistry
from research_state import ResearchState
from research_tools import ask_user, plan_research, search_web
from search_agent import SearchOutcome, search_agent
from test_clarification import ONE_Q, search_ok
from test_tools import PLAN

ASK_A = dict(point="A", context="Broad request.", questions=[{"text": "Schools or higher education?", "options": []}], rationale="audience missing")


class BlockingModel(ScriptedModel):
    """Like ScriptedModel, but each streamed turn waits until the test releases it (a run 'in progress')."""

    def __init__(self, turns):
        super().__init__(turns)
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def stream_response(self, *args, **kwargs):
        self.entered.set()
        await self.release.wait()
        async for event in super().stream_response(*args, **kwargs):
            yield event


@pytest.fixture
def use_model(monkeypatch, inner_runner):
    def install(model, handlers=None):
        monkeypatch.setattr(research_manager, "manager_agent", manager_agent.clone(model=model))
        return inner_runner(handlers or {})
    return install


async def drain(gen):
    return [update async for update in gen]


def reply(session, kind, text=""):
    return session.answer(session.state.research_id, session.state.pending_question.question_id, kind, text)


def with_limits(state: ResearchState, **changes) -> ResearchState:
    state.limits = dataclasses.replace(state.limits, **changes)
    return state


async def start_and_wait_until_running(session, model):
    gen = session.start()
    await gen.__anext__()  # "working" is rendered before the run starts
    pending_step = asyncio.ensure_future(gen.__anext__())
    await asyncio.wait_for(model.entered.wait(), 2)
    return gen, pending_step


# ---------- separate conversations and resume ----------

async def test_two_conversations_are_kept_apart_and_a_resumes_without_b_findings(use_model):
    registry = SessionRegistry()
    model = ScriptedModel([
        [tool_call("ask_user", "a1", **ASK_A)],  # conversation A pauses at point A
        [tool_call("search_web", "b1", searches=[PLAN.searches[0].model_dump()], rationale="B searches")],
        [tool_call("ask_user", "b2", point="C", context="B findings.", questions=ONE_Q, rationale="B pauses")],
        [text_message("A continues and stops.")],  # A resumes
    ])
    use_model(model, {"Search Agent": search_ok})
    a = registry.create("Research AI agents in education")
    b = registry.create("AI tutors in universities")
    b.state = approved_state(PLAN, "AI tutors in universities")
    b.state.conversation_id = b.conversation_id

    await drain(a.start())
    assert a.state.status == "waiting"
    await drain(b.start())
    assert b.state.status == "waiting" and len(b.state.outcomes) == 1
    await drain(reply(a, "answer", "higher education"))

    assert a.state.outcomes == [] and a.state.sources == {}  # nothing from conversation B
    assert a.state.research_id != b.state.research_id
    assert "AI tutors in universities" not in json.dumps(a.history)
    assert a.history[0] == {"content": "Research AI agents in education", "role": "user"}  # A continued its own history
    assert b.state.status == "waiting"  # B untouched
    assert {cid for _, cid in registry.choices()} == {a.conversation_id, b.conversation_id}


async def test_a_reply_must_match_the_research_and_the_question(use_model):
    use_model(ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)]]))
    session = SessionRegistry().create("r")
    await drain(session.start())
    qid = session.state.pending_question.question_id
    with pytest.raises(InvalidReply, match="not this conversation's research"):
        await drain(session.answer("other-research", qid, "answer", "x"))
    with pytest.raises(InvalidReply, match="not the pending question"):
        await drain(session.answer(session.state.research_id, "q-other", "answer", "x"))


async def test_resume_keeps_existing_findings_and_counters_accumulate(use_model):
    model = ScriptedModel([
        [tool_call("search_web", "s1", searches=[PLAN.searches[0].model_dump()], rationale="search")],
        [tool_call("ask_user", "c1", point="C", context="Findings so far.", questions=ONE_Q, rationale="direction")],
        [tool_call("search_web", "s2", searches=[PLAN.searches[1].model_dump()], rationale="more")],
        [text_message("stop")],
    ])
    use_model(model, {"Search Agent": search_ok})
    session = SessionRegistry().create("r")
    session.state = approved_state(PLAN)
    await drain(session.start())
    assert session.state.usage.manager_runs == 1 and session.state.usage.searches == 1 and session.state.usage.clarification_rounds == 1
    await drain(reply(session, "answer", "both"))
    assert [o.query for o in session.state.outcomes] == [PLAN.searches[0].query, PLAN.searches[1].query]
    usage = session.state.usage
    assert (usage.manager_runs, usage.searches, usage.clarification_rounds, usage.inner_agent_runs) == (2, 2, 1, 2)


# ---------- double runs ----------

async def test_a_second_run_of_the_same_conversation_is_refused_while_running(use_model):
    model = BlockingModel([[tool_call("ask_user", "a1", **ASK_A)]])
    use_model(model)
    session = SessionRegistry().create("r")
    gen, step = await start_and_wait_until_running(session, model)
    with pytest.raises(InvalidReply, match="cannot be started again"):
        await drain(session.start())
    with pytest.raises(InvalidReply, match="already running"):
        await drain(session.answer(session.state.research_id, "q-any", "answer", "x"))
    model.release.set()
    await step
    await drain(gen)
    assert model.calls == 1 and session.state.status == "waiting"


async def test_a_repeated_reply_to_the_same_question_is_refused(use_model):
    model = ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)], [text_message("stop")]])
    use_model(model)
    session = SessionRegistry().create("r")
    await drain(session.start())
    rid, qid = session.state.research_id, session.state.pending_question.question_id
    await drain(session.answer(rid, qid, "answer", "higher education"))
    with pytest.raises(InvalidReply):
        await drain(session.answer(rid, qid, "answer", "higher education"))
    assert model.calls == 2 and len(session.state.clarifications) == 1


# ---------- cancel and interrupted runs ----------

async def test_cancel_while_the_manager_is_running(use_model):
    model = BlockingModel([[tool_call("ask_user", "a1", **ASK_A)]])
    use_model(model)
    session = SessionRegistry().create("r")
    gen, step = await start_and_wait_until_running(session, model)
    session.cancel()
    await step
    await drain(gen)
    assert session.state.status == "cancelled" and session.state.pending_question is None
    assert not session._running and session._task is None
    with pytest.raises(InvalidReply, match="already cancelled"):
        session.cancel()


async def test_cancel_while_waiting_records_the_cancellation(use_model):
    use_model(ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)]]))
    session = SessionRegistry().create("r")
    await drain(session.start())
    session.cancel()
    assert session.state.status == "cancelled" and session.state.clarifications[-1].kind == "cancel"


async def test_a_run_whose_page_stops_listening_is_stopped_not_left_in_the_background(use_model):
    model = BlockingModel([[tool_call("ask_user", "a1", **ASK_A)], [text_message("never")]])
    use_model(model)
    session = SessionRegistry().create("r")
    gen, step = await start_and_wait_until_running(session, model)
    step.cancel()  # what Gradio does when the client disconnects
    with pytest.raises(asyncio.CancelledError):
        await step
    model.release.set()
    await asyncio.sleep(0.05)
    assert session.state.status == "failed" and "interrupted" in session.state.failure_reason
    # The run was stopped before the model returned its turn, and nothing continued after release.
    assert not session._running and model.calls == 0 and session.state.pending_question is None and session.state.decisions == []


# ---------- limits ----------

async def test_search_limit_counts_every_query_and_is_never_exceeded(inner_runner):
    inner_runner({"Search Agent": search_ok})
    state = with_limits(approved_state(PLAN), max_searches=2)
    three = [dict(PLAN.searches[0].model_dump(), query=f"q{i}") for i in range(3)]
    out = await invoke(search_web, state, searches=three, rationale="x")
    assert out["status"] == "blocked" and out["reason"].startswith("Run limit reached") and state.usage.searches == 0
    await invoke(search_web, state, searches=three[:2], rationale="x")
    out = await invoke(search_web, state, searches=three[2:], rationale="x")
    assert out["status"] == "blocked" and state.usage.searches == 2


async def test_every_waiting_question_counts_as_a_round_plan_approval_included(inner_runner):
    inner_runner({"Planner Agent": lambda _: result(PLAN)})
    state = with_limits(ResearchState(original_request="r"), max_clarification_rounds=2)
    await invoke(ask_user, state, point="A", context="c", questions=ONE_Q, rationale="x")
    state.pending_question = None
    await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="", rationale="x")
    await invoke(ask_user, state, point="B", context="c", questions=[{"text": "Keep all topics?", "options": []}], rationale="x")
    assert state.usage.clarification_rounds == 2
    state.pending_question = None
    out = await invoke(ask_user, state, point="B", context="c", questions=[{"text": "Keep teaching?", "options": []}], rationale="x")
    assert out["status"] == "blocked" and "not approved" in out["reason"]


async def test_a_limit_never_bypasses_the_approval(inner_runner):
    fake = inner_runner({"Planner Agent": lambda _: result(PLAN), "Search Agent": search_ok})
    state = with_limits(ResearchState(original_request="r"), max_clarification_rounds=0)
    await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="", rationale="x")
    asked = await invoke(ask_user, state, point="B", context="c", questions=ONE_Q, rationale="x")
    assert asked["status"] == "blocked"
    out = await invoke(search_web, state, searches=[PLAN.searches[0].model_dump()], rationale="x")
    assert out["status"] == "blocked" and "not approved" in out["reason"]
    assert "Search Agent" not in [name for name, _ in fake.calls] and not state.plan_is_approved


async def test_retries_of_failed_queries_and_failed_agents_are_limited(inner_runner):
    def fail(_):
        raise TimeoutError("down")
    inner_runner({"Search Agent": fail, "Planner Agent": fail})
    state = with_limits(approved_state(PLAN), max_retries=1)
    query = [PLAN.searches[0].model_dump()]
    await invoke(search_web, state, searches=query, rationale="first try")
    await invoke(search_web, state, searches=query, rationale="retry")  # retry 1/1
    assert state.usage.retries == 1
    out = await invoke(search_web, state, searches=query, rationale="retry again")
    assert out["status"] == "blocked" and "retries" in out["reason"]
    await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="", rationale="x")  # fails
    out = await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="", rationale="x")
    assert out["status"] == "blocked" and out["reason"].startswith("Run limit reached") and state.usage.retries == 1


async def test_no_question_is_asked_in_the_last_manager_run(use_model):
    model = ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)], [text_message("No run left to use an answer.")]])
    use_model(model)
    session = SessionRegistry().create("r")
    with_limits(session.state, max_manager_runs=1)
    updates = await drain(session.start())
    assert session.state.pending_question is None and session.state.status == "failed"
    assert session.state.decisions[0].status == "blocked" and "manager runs" in session.state.decisions[0].output_summary
    assert "What is missing" in updates[-1]


async def test_manager_run_limit_ends_the_research_with_an_explanation(use_model):
    model = ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)]])
    use_model(model)
    session = SessionRegistry().create("r")
    await drain(session.start())
    with_limits(session.state, max_manager_runs=1)  # the run budget is used up while the question waits
    updates = await drain(reply(session, "answer", "higher education"))
    assert session.state.status == "failed" and "manager runs" in session.state.failure_reason
    assert model.calls == 1 and "What is missing" in updates[-1]


async def test_max_turns_in_one_run_fails_cleanly_and_keeps_the_history(use_model):
    planner_calls = [tool_call("plan_research", f"p{i}", updated_request="r", constraints=[], clarifications=[], plan_feedback="", rationale="x") for i in range(3)]
    use_model(ScriptedModel([[c] for c in planner_calls]), {"Planner Agent": lambda _: result(PLAN)})
    session = SessionRegistry().create("r")
    with_limits(session.state, manager_max_turns=2)
    updates = await drain(session.start())
    assert session.state.status == "failed" and "turns" in session.state.failure_reason
    assert session.state.plan_version == 2 and "What was completed" in updates[-1]
    assert not session._running


async def test_an_api_error_is_a_failed_state_not_a_crash(use_model):
    class BrokenModel(ScriptedModel):
        async def stream_response(self, *args, **kwargs):
            raise RuntimeError("API unavailable")
            yield
    use_model(BrokenModel([]))
    session = SessionRegistry().create("r")
    await drain(session.start())
    assert session.state.status == "failed" and "API unavailable" in session.state.failure_reason


# ---------- saved state ----------

async def test_the_conversation_is_saved_as_json_with_the_full_manager_history(use_model):
    use_model(ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)]]))
    session = SessionRegistry().create("Research AI agents in education")
    await drain(session.start())
    saved = json.loads((research_manager.LOG_DIR / f"{session.state.research_id}.json").read_text())
    for key in ["conversation_id", "research_id", "original_request", "updated_request", "clarifications", "plan",
                "approved_plan_version", "outcomes", "sources", "pending_question", "report", "usage", "decisions", "manager_history"]:
        assert key in saved
    assert saved["status"] == "waiting" and saved["pending_question"]["question_id"] == session.state.pending_question.question_id
    assert [item.get("type") for item in saved["manager_history"]][1:] == ["function_call", "function_call_output"]


def test_status_shows_ids_counters_and_plan_state():
    session = SessionRegistry().create("r")
    session.state = approved_state(PLAN)
    status = session.render_status()
    assert session.conversation_id in status and session.state.research_id in status
    assert "searches 0/15" in status and "clarification rounds 0/5" in status and "manager runs 0/10" in status
    assert "approved" in status


# ---------- review round 1 regressions ----------

async def test_cancel_while_the_page_shows_working_prevents_the_run(use_model):
    model = ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)]])
    use_model(model)
    session = SessionRegistry().create("r")
    gen = session.start()
    await gen.__anext__()  # "working" is shown; the run has not started yet
    session.cancel()
    await drain(gen)
    assert session.state.status == "cancelled" and model.calls == 0 and session.state.decisions == []
    assert session.state.usage.manager_runs == 0 and not session._running


async def test_closing_the_generator_before_the_run_starts_does_not_leave_it_working(use_model):
    use_model(ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)]]))
    session = SessionRegistry().create("r")
    gen = session.start()
    await gen.__anext__()
    await gen.aclose()
    assert session.state.status == "failed" and "interrupted" in session.state.failure_reason and not session._running


async def test_closing_the_generator_during_the_run_stops_it_and_saves_the_log(use_model):
    model = BlockingModel([[tool_call("ask_user", "a1", **ASK_A)]])
    use_model(model)
    session = SessionRegistry().create("r")
    gen, step = await start_and_wait_until_running(session, model)
    step.cancel()
    with pytest.raises(asyncio.CancelledError):
        await step
    await gen.aclose()
    saved = json.loads((research_manager.LOG_DIR / f"{session.state.research_id}.json").read_text())
    assert saved["status"] == "failed" and session._task is None and not session._running


async def test_cancel_after_the_run_settled_on_a_question_clears_it(use_model):
    use_model(ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)]]))
    session = SessionRegistry().create("r")
    gen = session.start()
    updates = []
    async for update in gen:
        updates.append(update)
        if session.state.status == "waiting" and session._running:  # final yield, run still marked active
            session.cancel()
    assert session.state.status == "cancelled" and session.state.pending_question is None
    assert session.state.clarifications[-1].kind == "cancel"


async def test_planner_results_that_are_refused_count_toward_retries(inner_runner):
    empty = PLAN.model_copy(update={"searches": []})
    inner_runner({"Planner Agent": lambda _: result(empty)})
    state = with_limits(ResearchState(original_request="r"), max_retries=1)
    for _ in range(2):
        await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="", rationale="x")
    assert state.usage.retries == 1
    out = await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="", rationale="x")
    assert out["status"] == "blocked" and out["reason"].startswith("Run limit reached")


def test_bad_limit_values_in_env_give_a_clear_error(monkeypatch):
    from run_limits import RunLimits
    monkeypatch.setenv("MAX_SEARCHES", "ten")
    with pytest.raises(ValueError, match="MAX_SEARCHES in .env must be a whole number"):
        RunLimits.from_env()
    monkeypatch.setenv("MAX_SEARCHES", "0")
    with pytest.raises(ValueError, match="at least 1"):
        RunLimits.from_env()


async def test_a_research_cancelled_before_its_first_run_cannot_be_started(use_model):
    model = ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)]])
    use_model(model)
    session = SessionRegistry().create("r")
    session.cancel()
    with pytest.raises(InvalidReply, match="cannot be started again"):
        await drain(session.start())
    assert model.calls == 0 and session.state.status == "cancelled"


@pytest.mark.parametrize("error", [RuntimeError("API error"), "max_turns"])
async def test_a_cancel_that_arrived_first_keeps_the_cancelled_label_when_the_run_had_failed(error):
    from agents.exceptions import MaxTurnsExceeded
    session = SessionRegistry().create("r")

    async def failed_run():
        raise MaxTurnsExceeded("limit") if error == "max_turns" else error

    session._task = asyncio.ensure_future(failed_run())
    await asyncio.sleep(0)  # the run has already ended with its error
    session._cancel_requested = True
    session.state.status = "cancelled"
    await session._settle()
    assert session.state.status == "cancelled" and session.state.failure_reason == ""


async def test_tokens_of_a_failed_inner_run_are_counted(monkeypatch):
    from types import SimpleNamespace
    import research_tools
    from agents.exceptions import MaxTurnsExceeded

    class Runner:
        @staticmethod
        async def run(agent, message, **kwargs):
            error = MaxTurnsExceeded("inner limit")
            error.run_data = SimpleNamespace(context_wrapper=SimpleNamespace(usage=SimpleNamespace(requests=2, input_tokens=300, output_tokens=40)))
            raise error

    monkeypatch.setattr(research_tools, "Runner", Runner)
    state = approved_state(PLAN)
    out = await invoke(search_web, state, searches=[PLAN.searches[0].model_dump()], rationale="x")
    assert out["outcomes"][0]["status"] == "failed"
    assert (state.usage.requests, state.usage.input_tokens, state.usage.output_tokens, state.usage.inner_agent_runs) == (2, 300, 40, 1)


def test_a_completed_research_that_hit_a_limit_says_so():
    session = SessionRegistry().create("r")
    session.state = approved_state(PLAN)
    from test_tools import REPORT
    session.state.report, session.state.status = REPORT, "completed"
    session.state.usage.searches = session.state.limits.max_searches
    rendered = session.render()
    assert "Run limits were reached" in rendered and "What is missing" in rendered



# ---------- section 5 review: an out-of-date report is never a success ----------

async def test_findings_after_the_report_make_it_out_of_date_and_the_research_fails_with_an_explanation(use_model):
    from test_tools import REPORT
    model = ScriptedModel([
        [tool_call("write_report", "w1", research_question="q", focus_notes="", rationale="enough")],
        [tool_call("search_web", "s1", searches=[PLAN.searches[1].model_dump()], rationale="one more")],
        [text_message("I can't produce a credible report from this source set.")],
    ])
    use_model(model, {"Writer Agent": lambda _: result(REPORT), "Search Agent": search_ok})
    session = SessionRegistry().create("r")
    session.state = approved_state(PLAN)
    s1 = session.state.register_source("Page", "https://e.example/1", "q")
    session.state.outcomes.append(SearchOutcome(query="q", topic="teaching", status="success", summary="s", sources=[s1]))
    updates = await drain(session.start())
    assert session.state.report is not None and not session.state.report_is_current
    assert session.state.status == "failed" and "credible report" in session.state.failure_reason
    assert "before later findings" in updates[-1]


def test_a_report_written_after_all_findings_is_current():
    from test_tools import REPORT
    state = approved_state(PLAN)
    state.outcomes.append(SearchOutcome(query="q", topic="teaching", status="success", summary="s", sources=[]))
    state.report, state.report_after_findings = REPORT, 1
    assert state.report_is_current
    state.outcomes.append(SearchOutcome(query="q2", topic="teaching", status="failed", summary="", sources=[]))
    assert state.report_is_current  # a failed search adds no finding
