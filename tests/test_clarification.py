"""Section 2: clarification points A/B/C, the plan-approval gate and the conversation rules (all offline)."""

import pytest

import research_manager
from conftest import ScriptedModel, approved_state, invoke, message_with_citations, result, text_message, tool_call
from contracts import Clarification
from manager_agent import manager_agent
from planner_agent import WebSearchPlan
from research_manager import InvalidReply, ResearchSession
from research_state import ResearchState
from research_tools import ask_user, plan_research, search_web, write_report
from search_agent import SearchOutcome, search_agent
from test_tools import PLAN, REPORT

ONE_Q = [{"text": "Which topics should we keep?", "options": ["all", "teaching only"]}]

NARROWED = WebSearchPlan.model_validate({
    "research_question": "AI agents in higher education teaching: measurable outcomes",
    "topics": ["teaching"],
    "searches": [{"query": "AI tutor university randomized trial learning outcomes", "reason": "measurable outcomes", "topic": "teaching"}],
})
WIDENED = WebSearchPlan.model_validate({
    "research_question": "AI agents in higher education, including assessment",
    "topics": ["teaching", "assessment"],
    "searches": [{"query": "AI grading university", "reason": "assessment", "topic": "assessment"}],
})


def search_ok(message):
    return result("Summary", [message_with_citations(search_agent, "Summary", [("Page", f"https://e.example/{abs(hash(message))}")])])


# ---------- approval gate (point B) ----------

async def test_search_is_blocked_until_the_plan_is_approved(inner_runner):
    fake = inner_runner({"Planner Agent": lambda _: result(PLAN), "Search Agent": search_ok})
    state = ResearchState(original_request="r")
    out = await invoke(search_web, state, searches=[PLAN.searches[0].model_dump()], rationale="eager")
    assert out["status"] == "blocked" and "no research plan" in out["reason"]
    planned = await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="", rationale="x")
    assert planned["approved"] is False
    out = await invoke(search_web, state, searches=[PLAN.searches[0].model_dump()], rationale="eager")
    assert out["status"] == "blocked" and "not approved" in out["reason"]
    assert [name for name, _ in fake.calls] == ["Planner Agent"]  # the search agent never ran


async def test_point_b_shows_the_actual_plan_and_is_bound_to_its_version(inner_runner):
    inner_runner({"Planner Agent": lambda _: result(PLAN)})
    state = ResearchState(original_request="r")
    await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="", rationale="x")
    out = await invoke(ask_user, state, point="B", context="Please review the plan.", questions=ONE_Q, rationale="first search needs approval")
    assert out["plan_version"] == 1
    context = state.pending_question.request.context
    assert "Plan version 1" in context and PLAN.research_question in context
    assert all(item.query in context for item in PLAN.searches) and all(topic in context for topic in PLAN.topics)


async def test_point_b_is_refused_without_a_plan_or_when_the_plan_is_already_approved():
    out = await invoke(ask_user, ResearchState(original_request="r"), point="B", context="c", questions=ONE_Q, rationale="x")
    assert out["status"] == "blocked"
    state = approved_state(PLAN)
    state.user_approved_version = 1
    out = await invoke(ask_user, state, point="B", context="c", questions=ONE_Q, rationale="x")
    assert out["status"] == "blocked" and "already approved" in out["reason"]


async def test_refining_queries_with_the_same_question_and_topics_keeps_the_approval(inner_runner):
    refined = PLAN.model_copy(update={"searches": [PLAN.searches[0].model_copy(update={"query": "AI teaching assistant RCT 2025"})]})
    inner_runner({"Planner Agent": lambda _: result(refined)})
    state = approved_state(PLAN)
    out = await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="sharper queries", rationale="refine")
    assert out["plan_version"] == 2 and out["approved"] is True


async def test_a_changed_research_question_requires_new_approval_even_with_fewer_topics(inner_runner):
    inner_runner({"Planner Agent": lambda _: result(NARROWED)})  # fewer topics, but a different research question
    state = approved_state(PLAN)
    out = await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="focus on teaching", rationale="narrow")
    assert out["approved"] is False and "changed research question" in out["approval_note"]


async def test_a_new_topic_requires_new_approval(inner_runner):
    inner_runner({"Planner Agent": lambda _: result(WIDENED), "Search Agent": search_ok})
    state = approved_state(PLAN)
    out = await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="add assessment", rationale="widen")
    assert out["approved"] is False and "assessment" in out["approval_note"]
    blocked = await invoke(search_web, state, searches=[WIDENED.searches[0].model_dump()], rationale="x")
    assert blocked["status"] == "blocked"
    asked = await invoke(ask_user, state, point="B", context="Scope changed.", questions=ONE_Q, rationale="new topic")
    assert asked["plan_version"] == 2


async def test_search_outside_the_approved_topics_is_refused_but_a_refined_query_is_not(inner_runner):
    fake = inner_runner({"Search Agent": search_ok})
    state = approved_state(PLAN)
    out = await invoke(search_web, state, searches=[{"query": "AI grading", "reason": "r", "topic": "assessment"}], rationale="x")
    assert out["status"] == "blocked" and "outside the approved scope" in out["reason"]
    refined = {"query": "AI teaching assistant RCT 2025 university exam scores", "reason": "refined", "topic": "Teaching"}
    out = await invoke(search_web, state, searches=[refined], rationale="refine inside scope")
    assert out["outcomes"][0]["status"] == "success" and len(fake.calls) == 1


# ---------- points A and C, repeated questions ----------

async def test_point_a_is_only_allowed_before_a_plan_exists():
    out = await invoke(ask_user, approved_state(PLAN), point="A", context="c", questions=ONE_Q, rationale="x")
    assert out["status"] == "blocked"


async def test_point_c_needs_successful_findings():
    state = approved_state(PLAN)
    out = await invoke(ask_user, state, point="C", context="c", questions=ONE_Q, rationale="x")
    assert out["status"] == "blocked"
    state.outcomes.append(SearchOutcome(query="q", topic="teaching", status="success", summary="s", sources=[]))
    out = await invoke(ask_user, state, point="C", context="We found pilots and running services.", questions=ONE_Q, rationale="direction")
    assert out["request"]["point"] == "C"


async def test_a_question_that_was_already_answered_is_refused():
    state = ResearchState(original_request="r")
    state.clarifications.append(Clarification(question_id="q-1", point="A", questions=["Schools or higher education?"], kind="answer", answer="higher education"))
    out = await invoke(ask_user, state, point="A", context="c", questions=[{"text": "schools or  Higher Education?", "options": []}], rationale="x")
    assert out["status"] == "blocked" and "Already asked" in out["reason"]


async def test_report_uses_only_findings_inside_the_approved_scope(inner_runner):
    fake = inner_runner({"Writer Agent": lambda _: result(REPORT)})
    state = approved_state(PLAN)
    a = state.register_source("Teaching page", "https://t.example/", "q teaching")
    b = state.register_source("Services page", "https://s.example/", "q services")
    state.outcomes += [
        SearchOutcome(query="q teaching", topic="teaching", status="success", summary="teaching summary", sources=[a]),
        SearchOutcome(query="q services", topic="student services", status="success", summary="services summary", sources=[b]),
    ]
    state.approved_topics = ["teaching"]  # the user narrowed the scope at point C
    await invoke(write_report, state, research_question="q", focus_notes="teaching only", rationale="x")
    writer_input = fake.calls[0][1]
    assert "teaching summary" in writer_input and "services summary" not in writer_input


# ---------- answers and resume (ResearchSession, streamed path used by the UI) ----------

@pytest.fixture
def scripted_session(monkeypatch, inner_runner):
    def make(turns, handlers=None, query="Research AI agents in education"):
        model = ScriptedModel(turns)
        monkeypatch.setattr(research_manager, "manager_agent", manager_agent.clone(model=model))
        inner = inner_runner(handlers or {})
        return ResearchSession(query), model, inner
    return make


async def drain(gen):
    return [update async for update in gen]


async def test_full_clarification_flow_a_then_b_change_then_approve_then_search(scripted_session):
    """Scenarios 1 and 2 offline: A answered, plan changed at B, re-shown, approved, then searched."""
    planner_outputs = iter([PLAN, NARROWED])
    session, model, inner = scripted_session(
        [
            [tool_call("ask_user", "c1", point="A", context="Broad request.", questions=[{"text": "Schools or higher education?", "options": ["schools", "higher education"]}], rationale="audience missing")],
            [tool_call("plan_research", "c2", updated_request="AI agents in higher education", constraints=["audience: higher education"], clarifications=["Schools or higher education? -> higher education"], plan_feedback="", rationale="audience known")],
            [tool_call("ask_user", "c3", point="B", context="Review the plan.", questions=ONE_Q, rationale="approval before first search")],
            [tool_call("plan_research", "c4", updated_request="AI agents in higher education: measurable outcomes", constraints=["audience: higher education", "measurable outcomes"], clarifications=[], plan_feedback="focus on measurable outcomes in teaching", rationale="user narrowed the plan")],
            [tool_call("ask_user", "c5", point="B", context="Revised plan.", questions=[{"text": "Approve the revised plan?", "options": []}], rationale="revised plan needs approval")],
            [tool_call("search_web", "c6", searches=[s.model_dump() for s in NARROWED.searches], rationale="plan v2 approved")],
            [text_message("Stopping here for the test.")],
        ],
        {"Planner Agent": lambda _: result(next(planner_outputs)), "Search Agent": search_ok},
    )
    await drain(session.start())
    state = session.state
    assert state.status == "waiting" and state.pending_question.request.point == "A"

    await drain(session.answer(state.research_id, state.pending_question.question_id, "answer", "higher education"))
    assert state.status == "waiting" and state.pending_question.request.point == "B" and state.pending_question.plan_version == 1
    assert "higher education" in str(model.inputs[1])  # the answer reached the same manager's history

    await drain(session.answer(state.research_id, state.pending_question.question_id, "answer", "focus on measurable outcomes in teaching"))
    assert state.pending_question.plan_version == 2 and not state.plan_is_approved
    assert "did NOT approve plan version 1" in str(model.inputs[3])
    assert [name for name, _ in inner.calls] == ["Planner Agent", "Planner Agent"]  # no search while waiting

    await drain(session.answer(state.research_id, state.pending_question.question_id, "approve_plan"))
    assert state.approved_plan_version == 2 and state.approved_topics == ["teaching"]
    assert [name for name, _ in inner.calls][-1] == "Search Agent"
    assert [c.kind for c in state.clarifications] == ["answer", "answer", "approve_plan"]
    # Same conversation continued, not restarted: the last turn's input starts with the original request
    # and contains every earlier tool call of this research.
    last = model.inputs[-1]
    assert last[0] == {"content": "Research AI agents in education", "role": "user"}
    assert [i["call_id"] for i in last if i.get("type") == "function_call"] == ["c1", "c2", "c3", "c4", "c5", "c6"]


async def test_invalid_replies_are_rejected_without_running_the_manager(scripted_session):
    session, model, _ = scripted_session([[tool_call("ask_user", "c1", point="A", context="c", questions=ONE_Q, rationale="x")]])
    await drain(session.start())
    qid = session.state.pending_question.question_id
    for question_id, kind, text, message in [
        ("q-wrong", "answer", "x", "not the pending question"),
        (qid, "answer", "   ", "empty"),
        (qid, "approve_plan", "", "Only the plan shown at point B"),
    ]:
        with pytest.raises(InvalidReply, match=message):
            await drain(session.answer(session.state.research_id, question_id, kind, text))
    assert model.calls == 1 and session.state.pending_question.question_id == qid and session.state.clarifications == []


async def test_proceeding_on_assumptions_never_approves_a_plan(scripted_session, inner_runner):
    session, model, _ = scripted_session([[tool_call("ask_user", "c1", point="B", context="c", questions=ONE_Q, rationale="x")]])
    session.state.plan, session.state.plan_version = PLAN, 1
    await drain(session.start())
    with pytest.raises(InvalidReply, match="does not approve"):
        await drain(session.answer(session.state.research_id, session.state.pending_question.question_id, "assume"))
    assert not session.state.plan_is_approved


async def test_assumptions_at_point_a_are_passed_to_the_manager(scripted_session):
    session, model, _ = scripted_session([
        [tool_call("ask_user", "c1", point="A", context="c", questions=ONE_Q, rationale="x")],
        [text_message("ok")],
    ])
    await drain(session.start())
    await drain(session.answer(session.state.research_id, session.state.pending_question.question_id, "assume", "assume global scope"))
    assert "proceed on explicit assumptions" in str(model.inputs[1]) and "assume global scope" in str(model.inputs[1])


async def test_cancel_ends_the_research_without_running_the_manager_again(scripted_session):
    session, model, _ = scripted_session([[tool_call("ask_user", "c1", point="A", context="c", questions=ONE_Q, rationale="x")]])
    await drain(session.start())
    updates = await drain(session.answer(session.state.research_id, session.state.pending_question.question_id, "cancel"))
    assert session.state.status == "cancelled" and model.calls == 1 and "cancelled" in updates[-1]
    with pytest.raises(ValueError):
        await drain(session.answer(session.state.research_id, "q-any", "answer", "late answer"))


# ---------- review round 1 regressions ----------

async def test_the_same_point_b_question_can_be_asked_for_a_new_plan_version(inner_runner):
    inner_runner({"Planner Agent": lambda _: result(PLAN)})
    state = ResearchState(original_request="r")
    await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="", rationale="x")
    await invoke(ask_user, state, point="B", context="v1", questions=ONE_Q, rationale="x")
    state.clarifications.append(Clarification(question_id=state.pending_question.question_id, point="B", questions=[ONE_Q[0]["text"]], kind="answer", answer="teaching only", plan_version=1))
    state.pending_question = None
    await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="teaching only", rationale="x")
    out = await invoke(ask_user, state, point="B", context="v2", questions=ONE_Q, rationale="revised plan")
    assert out.get("plan_version") == 2


async def test_a_plan_whose_searches_use_unknown_topics_is_refused(inner_runner):
    bad = WebSearchPlan.model_validate({
        "research_question": "q", "topics": ["Teaching and learning"],
        "searches": [{"query": "x", "reason": "r", "topic": "Teaching"}],
    })
    inner_runner({"Planner Agent": lambda _: result(bad)})
    state = ResearchState(original_request="r")
    out = await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="", rationale="x")
    assert out["status"] == "failed" and "not in the plan's topics" in out["reason"]
    assert state.plan is None and state.plan_version == 0


async def test_approve_with_typed_text_is_refused(scripted_session):
    session, model, _ = scripted_session([[tool_call("ask_user", "c1", point="B", context="c", questions=ONE_Q, rationale="x")]])
    session.state.plan, session.state.plan_version = PLAN, 1
    await drain(session.start())
    with pytest.raises(InvalidReply, match="clicked Approve plan"):
        await drain(session.answer(session.state.research_id, session.state.pending_question.question_id, "approve_plan", "focus on higher education only"))
    assert not session.state.plan_is_approved and model.calls == 1


async def test_a_report_from_before_the_latest_answer_is_not_shown_as_completed(scripted_session):
    session, model, _ = scripted_session([
        [tool_call("ask_user", "c1", point="C", context="Two directions.", questions=ONE_Q, rationale="direction")],
        [text_message("Done.")],  # the manager ends without rewriting the report
    ])
    state = session.state
    state.plan, state.plan_version, state.approved_plan_version, state.approved_topics = PLAN, 1, 1, list(PLAN.topics)
    state.outcomes.append(SearchOutcome(query="q", topic="teaching", status="success", summary="s", sources=[]))
    state.report = REPORT  # written before the point-C question
    await drain(session.start())
    await drain(session.answer(state.research_id, state.pending_question.question_id, "answer", "teaching only"))
    assert state.status == "failed" and not state.report_is_current


async def test_a_changed_audience_is_not_inherited_and_the_manager_can_still_ask_about_inherited_approval(inner_runner):
    k12 = PLAN.model_copy(update={"research_question": "AI agents in K-12 schools"})
    inner_runner({"Planner Agent": lambda _: result(k12), "Search Agent": search_ok})
    state = approved_state(PLAN)
    state.user_approved_version = 1
    out = await invoke(plan_research, state, updated_request="K-12", constraints=[], clarifications=[], plan_feedback="", rationale="x")
    assert out["approved"] is False  # same topic names, different research question
    blocked = await invoke(search_web, state, searches=[PLAN.searches[0].model_dump()], rationale="x")
    assert blocked["status"] == "blocked"

    # An approval that was inherited can still be put to the user at point B, which suspends it.
    state2 = approved_state(PLAN)
    state2.user_approved_version = 0
    asked = await invoke(ask_user, state2, point="B", context="Please confirm.", questions=ONE_Q, rationale="substantial change")
    assert asked["plan_version"] == 1 and not state2.plan_is_approved


async def test_point_b_is_refused_for_a_version_the_user_approved_explicitly():
    state = approved_state(PLAN)
    state.user_approved_version = 1
    out = await invoke(ask_user, state, point="B", context="c", questions=ONE_Q, rationale="x")
    assert out["status"] == "blocked" and "already approved" in out["reason"]


def test_a_plain_approval_does_not_count_as_a_clarified_detail_but_a_point_b_text_answer_does():
    state = ResearchState(original_request="r")
    state.clarifications.append(Clarification(question_id="q-1", point="B", questions=["Which topics should we keep?"], kind="approve_plan", answer="", plan_version=1))
    assert not state.already_asked("Which topics should we keep?")
    state.clarifications.append(Clarification(question_id="q-2", point="B", questions=["Which topics should we keep?"], kind="answer", answer="teaching only", plan_version=2))
    assert state.already_asked("Which topics should we keep?")


async def test_no_report_while_the_current_plan_is_not_approved(inner_runner):
    fake = inner_runner({"Planner Agent": lambda _: result(NARROWED), "Writer Agent": lambda _: result(REPORT)})
    state = approved_state(PLAN)
    state.outcomes.append(SearchOutcome(query="q", topic="teaching", status="success", summary="s", sources=[]))
    await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="change question", rationale="x")
    out = await invoke(write_report, state, research_question="new question", focus_notes="", rationale="x")
    assert out["status"] == "blocked" and "not approved" in out["reason"]
    assert "Writer Agent" not in [name for name, _ in fake.calls]


async def test_saved_answers_reach_the_planner_even_if_the_manager_omits_them(inner_runner):
    fake = inner_runner({"Planner Agent": lambda _: result(PLAN)})
    state = ResearchState(original_request="r")
    state.clarifications.append(Clarification(question_id="q-1", point="A", questions=["Schools or higher education?"], kind="answer", answer="higher education"))
    await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="", rationale="x")
    assert "higher education" in fake.calls[0][1]


async def test_session_chain_approve_then_inherit_then_point_b_suspends_then_change_blocks_search(scripted_session):
    refined = PLAN.model_copy(update={"searches": [PLAN.searches[0].model_copy(update={"query": "sharper query"})]})
    planner_outputs = iter([PLAN, refined])
    session, model, inner = scripted_session(
        [
            [tool_call("plan_research", "c1", updated_request="r", constraints=[], clarifications=[], plan_feedback="", rationale="plan")],
            [tool_call("ask_user", "c2", point="B", context="Review.", questions=ONE_Q, rationale="approval")],
            [tool_call("plan_research", "c3", updated_request="r", constraints=[], clarifications=[], plan_feedback="sharper", rationale="refine")],
            [tool_call("ask_user", "c4", point="B", context="Audience may have changed.", questions=[{"text": "Is the audience still higher education?", "options": []}], rationale="possible scope change")],
            [tool_call("search_web", "c5", searches=[s.model_dump() for s in refined.searches], rationale="try anyway")],
            [text_message("Waiting for a new plan.")],
        ],
        {"Planner Agent": lambda _: result(next(planner_outputs)), "Search Agent": search_ok},
    )
    state = session.state
    await drain(session.start())
    await drain(session.answer(state.research_id, state.pending_question.question_id, "approve_plan"))
    assert state.user_approved_version == 1 and state.approved_research_question == PLAN.research_question
    assert state.plan_version == 2 and state.pending_question.plan_version == 2  # v2 inherited, then put to the user
    assert not state.plan_is_approved  # asking at B suspended the inherited approval
    await drain(session.answer(state.research_id, state.pending_question.question_id, "answer", "no, switch to K-12"))
    assert "Search Agent" not in [name for name, _ in inner.calls]
    assert state.decisions[-1].action == "search_web" and state.decisions[-1].status == "blocked"
