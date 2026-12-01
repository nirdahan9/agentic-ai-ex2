from conftest import approved_state, invoke, message_with_citations, result
from planner_agent import WebSearchPlan
from research_state import ResearchState
from research_tools import ask_user, plan_research, search_web, tool_catalog, write_report
from search_agent import search_agent
from writer_agent import ReportData

PLAN = WebSearchPlan.model_validate({
    "research_question": "AI agents in higher education",
    "topics": ["teaching", "student services"],
    "searches": [
        {"query": "AI teaching assistant university study", "reason": "teaching evidence", "topic": "teaching"},
        {"query": "AI chatbot student services university", "reason": "services evidence", "topic": "student services"},
    ],
})

REPORT = ReportData(
    short_summary="s", findings=["f [S1]"], conclusions=["c"], assumptions=["a"], limitations=["l"], information_gaps=["g"],
    markdown_report="# Report\n\nFinding [S1].", follow_up_questions=[],
)


def test_tool_catalog_has_five_documented_tools_with_rationale():
    catalog = {t["name"]: t for t in tool_catalog()}
    assert set(catalog) == {"plan_research", "search_web", "write_report", "ask_user", "send_report"}
    for tool in catalog.values():
        assert tool["description"].strip()
        assert "rationale" in tool["input_schema"]["required"]


async def test_plan_research_runs_planner_once_with_clarifications_and_logs_decision(inner_runner):
    fake = inner_runner({"Planner Agent": lambda _: result(PLAN)})
    state = ResearchState(original_request="Research AI agents in education")
    out = await invoke(
        plan_research, state,
        updated_request="AI agents in higher education", constraints=["goal: survey"],
        clarifications=["schools or higher ed? -> higher education"], plan_feedback="", rationale="request clarified",
    )
    assert out["plan"]["research_question"] == PLAN.research_question
    assert out["plan_version"] == 1 and out["approved"] is False  # a first plan always needs point B
    assert [name for name, _ in fake.calls] == ["Planner Agent"]
    assert "higher education" in fake.calls[0][1] and "goal: survey" in fake.calls[0][1]
    from datetime import date
    assert f"Today's date: {date.today().isoformat()}" in fake.calls[0][1]  # relative time ranges become concrete years
    assert state.plan == PLAN and state.updated_request == "AI agents in higher education"
    assert state.decisions[-1].action == "plan_research" and state.decisions[-1].rationale == "request clarified"


async def test_search_batch_reports_status_per_query_and_only_received_sources(inner_runner):
    def search(message):
        if "teaching" in message:
            return result("Summary A", [message_with_citations(search_agent, "Summary A", [("Page A", "https://a.example/x"), ("Page A", "https://a.example/x")])])
        if "services" in message:
            return result("Summary without citations")
        raise TimeoutError("search timed out")

    inner_runner({"Search Agent": search})
    state = approved_state(PLAN)
    items = [s.model_dump() for s in PLAN.searches] + [{"query": "broken query", "reason": "r", "topic": "teaching"}]
    out = await invoke(search_web, state, searches=items, rationale="plan approved")
    statuses = {o["query"]: o["status"] for o in out["outcomes"]}
    assert statuses == {PLAN.searches[0].query: "success", PLAN.searches[1].query: "empty", "broken query": "failed"}
    failed = next(o for o in out["outcomes"] if o["status"] == "failed")
    assert "TimeoutError" in failed["error"]
    assert list(state.sources) == ["S1"]  # duplicate citation saved once
    assert state.sources["S1"].url == "https://a.example/x" and state.sources["S1"].query == PLAN.searches[0].query


async def test_search_and_write_are_blocked_while_a_question_is_pending(inner_runner):
    fake = inner_runner({})
    state = ResearchState(original_request="r")
    state.plan, state.plan_version = PLAN, 1  # an unapproved plan, so point B is allowed
    await invoke(ask_user, state, point="B", context="plan", questions=[{"text": "Approve?", "options": []}], rationale="need approval")
    out = await invoke(search_web, state, searches=[PLAN.searches[0].model_dump()], rationale="x")
    assert out["status"] == "blocked"
    out = await invoke(write_report, state, research_question="q", focus_notes="", rationale="x")
    assert out["status"] == "blocked"
    out = await invoke(plan_research, state, updated_request="q", constraints=[], clarifications=[], plan_feedback="", rationale="x")
    assert out["status"] == "blocked"
    assert fake.calls == []  # no inner agent ran
    assert [d.status for d in state.decisions] == ["ok", "blocked", "blocked", "blocked"]


async def test_ask_user_assigns_question_id_in_code_and_refuses_bad_requests():
    state = ResearchState(original_request="r")
    too_many = [{"text": f"q{i}", "options": []} for i in range(4)]
    out = await invoke(ask_user, state, point="A", context="c", questions=too_many, rationale="x")
    assert out["status"] in {"blocked", "sdk_error"} and state.pending_question is None

    out = await invoke(ask_user, state, point="A", context="c", questions=[{"text": "Schools or higher ed?", "options": ["schools", "higher education"]}], rationale="scope missing")
    assert out["research_id"] == state.research_id and out["question_id"].startswith("q-")
    assert state.pending_question.question_id == out["question_id"]

    again = await invoke(ask_user, state, point="A", context="c", questions=[{"text": "other", "options": []}], rationale="x")
    assert again["status"] == "blocked"
    assert state.pending_question.question_id == out["question_id"]


async def test_write_report_needs_findings_and_cites_saved_sources(inner_runner):
    fake = inner_runner({"Writer Agent": lambda _: result(REPORT)})
    state = approved_state(PLAN)
    out = await invoke(write_report, state, research_question="q", focus_notes="", rationale="x")
    assert out["status"] == "blocked" and fake.calls == []

    source = state.register_source("Page A", "https://a.example/x", "query a")
    from search_agent import SearchOutcome
    state.outcomes.append(SearchOutcome(query="query a", topic="teaching", status="success", summary="Summary A", sources=[source]))
    state.outcomes.append(SearchOutcome(query="query b", topic="teaching", status="failed", summary="", sources=[], error="boom"))
    out = await invoke(write_report, state, research_question="q", focus_notes="higher education only", rationale="topics covered")
    assert set(out) >= {"findings", "conclusions", "limitations", "markdown_report"}
    writer_input = fake.calls[0][1]
    assert "[S1] Page A - https://a.example/x" in writer_input and "higher education only" in writer_input
    assert "query b" not in writer_input  # failed searches are not findings
    assert state.report.findings == REPORT.findings and state.report_version == 1
    assert "[S1] Page A — https://a.example/x (query: \"query a\")" in state.report.markdown_report


def test_ask_user_schema_bounds_questions():
    schema = ask_user.params_json_schema["properties"]["questions"]
    assert schema["minItems"] == 1 and schema["maxItems"] == 3


async def test_each_outcome_lists_the_query_that_returned_the_source(inner_runner):
    inner_runner({"Search Agent": lambda m: result("Summary", [message_with_citations(search_agent, "Summary", [("Same page", "https://same.example/")])])})
    state = approved_state(PLAN)
    items = [{"query": "q1", "reason": "r", "topic": "teaching"}, {"query": "q2", "reason": "r", "topic": "teaching"}]
    out = await invoke(search_web, state, searches=items, rationale="x")
    by_query = {o["query"]: o["sources"][0] for o in out["outcomes"]}
    assert by_query["q1"]["source_id"] == by_query["q2"]["source_id"] == "S1"  # stable ID
    assert by_query["q1"]["query"] == "q1" and by_query["q2"]["query"] == "q2"
    assert list(state.sources) == ["S1"]


async def test_plan_feedback_reaches_the_planner_even_without_a_previous_plan(inner_runner):
    fake = inner_runner({"Planner Agent": lambda _: result(PLAN)})
    state = ResearchState(original_request="r")
    await invoke(plan_research, state, updated_request="r", constraints=[], clarifications=[], plan_feedback="only universities", rationale="x")
    assert "only universities" in fake.calls[0][1]



def test_planner_is_told_to_keep_the_users_time_range():
    from planner_agent import INSTRUCTIONS
    assert "keep the time range" in INSTRUCTIONS and "keep the same years as the previous plan" in INSTRUCTIONS
