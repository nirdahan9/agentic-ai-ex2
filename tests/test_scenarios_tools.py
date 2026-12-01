"""Offline tests for the scenario driver helpers and the evidence exporter (no API calls)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scenarios"))

import export  # noqa: E402
import research_manager  # noqa: E402
from conftest import ScriptedModel, tool_call  # noqa: E402
from manager_agent import manager_agent  # noqa: E402
from research_manager import SessionRegistry  # noqa: E402

LOG = {
    "research_id": "r1", "conversation_id": "c-1", "status": "completed", "failure_reason": "",
    "original_request": "orig", "updated_request": "upd",
    "clarifications": [
        {"question_id": "q-1", "point": "A", "questions": ["Which level?"], "kind": "answer", "answer": "higher ed", "plan_version": None, "context": "Broad."},
        {"question_id": "q-2", "point": "B", "questions": ["Keep all?"], "kind": "approve_plan", "answer": "", "plan_version": 1, "context": "**Plan version 1**\nTopics: a"},
        {"question_id": "q-3", "point": "C", "questions": ["Which way?"], "kind": "assume", "answer": "", "plan_version": None, "context": ""},
    ],
    "pending_question": None,
    "sends": [{"send_id": "m-1", "report_version": 1, "channel": "Email — SIMULATION", "recipient": "Person@Example.com",
               "subject": "S", "decision": "approved", "result": "simulated", "error": ""}],
    "usage": {"searches": 2, "clarification_rounds": 3, "retries": 0, "manager_runs": 3, "inner_agent_runs": 4, "input_tokens": 10, "output_tokens": 5},
    "limits": {"max_searches": 15, "max_clarification_rounds": 5, "max_retries": 3, "max_manager_runs": 10},
    "decisions": [{"step": 1, "action": "search_web", "status": "ok", "rationale": "r | x", "input_summary": "i", "output_summary": "o\nline"}],
    "outcomes": [{"query": "a | b", "topic": "t", "status": "failed", "error": "Timeout\nmore", "sources": []}],
    "report": {"markdown_report": "# Report"},
}


@pytest.mark.parametrize("mock, banner", [(True, "MOCK SEARCH"), (False, "REAL RUN")])
def test_every_exported_file_starts_with_its_evidence_banner(tmp_path, mock, banner):
    path = tmp_path / "r1.json"
    path.write_text(json.dumps(LOG))
    export.export(path, tmp_path, mock)
    for name in ["transcript.md", "tool_log.md", "report.md"]:
        assert banner in (tmp_path / name).read_text().splitlines()[0]


def test_transcript_shows_context_every_reply_kind_and_send_decisions():
    text = export.transcript(LOG, mock=False)
    assert "> **Plan version 1**" in text and "Answer: higher ed" in text
    assert "Clicked **Approve plan** (version 1)" in text and "Clicked **Proceed on assumptions**" in text
    assert "Decision: **approved**, result: **simulated**" in text


def test_tool_log_tables_escape_pipes_and_newlines():
    text = export.tool_log(LOG, mock=True)
    assert "r \\| x" in text and "a \\| b" in text and "Timeout more" in text
    table_rows = [line for line in text.splitlines() if line.startswith("| ") and "search" in line.lower() or line.startswith("| a")]
    assert all(line.count("|") - line.count("\\|") >= 5 for line in table_rows)


def test_a_run_without_a_report_says_so():
    assert "without a report" in export.report(dict(LOG, report=None, status="failed"), mock=False)


def test_redaction_replaces_configured_addresses_case_insensitively(tmp_path, monkeypatch):
    monkeypatch.setenv("EMAIL_ADDRESS", "person@example.com")
    monkeypatch.setenv("EMAIL_RECIPIENT", "")
    (tmp_path / "a.md").write_text("to Person@Example.com and person@example.com")
    (tmp_path / "b.json").write_text('{"recipient": "PERSON@EXAMPLE.COM"}')
    (tmp_path / "c.txt").write_text("person@example.com")  # other file types are not evidence files
    assert export.redact_tree(tmp_path) == 2
    assert "@" not in (tmp_path / "a.md").read_text() and "@" not in (tmp_path / "b.json").read_text()


async def test_clarification_context_is_kept_on_answer_and_on_cancel(monkeypatch, inner_runner):
    ask = dict(point="A", context="Broad request context.", questions=[{"text": "Which level?", "options": []}], rationale="x")
    model = ScriptedModel([[tool_call("ask_user", "a1", **ask)], [tool_call("ask_user", "a2", **dict(ask, questions=[{"text": "Which region?", "options": []}]))]])
    monkeypatch.setattr(research_manager, "manager_agent", manager_agent.clone(model=model))
    inner_runner({})
    session = SessionRegistry().create("r")
    async for _ in session.start():
        pass
    async for _ in session.answer(session.state.research_id, session.state.pending_question.question_id, "answer", "higher ed"):
        pass
    session.cancel()
    assert [c.context for c in session.state.clarifications] == ["Broad request context.", "Broad request context."]
    assert [c.kind for c in session.state.clarifications] == ["answer", "cancel"]


async def test_mock_search_runner_mocks_only_the_search_agent(monkeypatch):
    import run_scenarios
    from planner_agent import planner_agent
    from search_agent import search_agent

    called = []

    async def fake_real_run(agent, message, **kwargs):
        called.append(agent.name)
        return "real"

    monkeypatch.setattr(run_scenarios.RealRunner, "run", staticmethod(fake_real_run))
    run_scenarios.MOCK_PLAN.set(run_scenarios.mock_simple)
    run_scenarios.MOCK_TAG.set("conversation-X")
    assert await run_scenarios.MockSearchRunner.run(planner_agent, "plan this") == "real"
    mocked = await run_scenarios.MockSearchRunner.run(search_agent, "Search term: ai tutors\nReason for searching: r")
    assert called == ["Planner Agent"] and mocked.final_output.startswith("[MOCK]")
    annotation = mocked.new_items[0].raw_item.content[0].annotations[0]
    assert annotation.title.startswith("[MOCK]") and annotation.url.startswith("https://mock.example/conversation-X/")


# ---------- driver save and error paths (offline) ----------

@pytest.fixture
def driver_dirs(tmp_path, monkeypatch):
    import run_scenarios
    monkeypatch.setattr(run_scenarios, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(run_scenarios, "LIVE_LOGS", tmp_path / "live")
    monkeypatch.setenv("EMAIL_ADDRESS", "person@example.com")
    return run_scenarios, tmp_path


def test_driver_save_writes_redacted_evidence_per_conversation_and_keeps_live_logs_out_of_results(driver_dirs):
    run_scenarios, tmp = driver_dirs
    (tmp / "results" / "mock" / "MX").mkdir(parents=True)
    (tmp / "results" / "mock" / "MX" / "stale.json").write_text("{}")  # from an earlier run
    driver = run_scenarios._setup("MX", mock=True)
    assert not (tmp / "results" / "mock" / "MX" / "stale.json").exists()  # a rerun starts from a clean folder
    registry = SessionRegistry()
    sessions = [registry.create("first request"), registry.create("second request")]
    for session in sessions:
        session.log.append("sent to person@example.com")
        session.state.status = "completed"
    driver.sessions += sessions
    driver.save()
    for session in sessions:
        folder = tmp / "results" / "mock" / "MX" / session.state.research_id
        saved = json.loads((folder / f"{session.state.research_id}.json").read_text())
        assert saved["evidence_type"] == "mock_search"
        assert {"transcript.md", "tool_log.md", "report.md"} <= {p.name for p in folder.iterdir()}
    everything = "".join(p.read_text() for p in (tmp / "results").rglob("*") if p.is_file())
    assert "person@example.com" not in everything and "MOCK SEARCH" in everything
    assert not list((tmp / "results" / "mock" / "MX").glob("*.json"))  # no root copy of a live log
    assert list((tmp / "live" / "MX").glob("*.json"))  # the unredacted live log stays in the gitignored folder


async def test_an_aborted_run_is_recorded_saved_and_the_next_run_still_runs(driver_dirs, monkeypatch):
    run_scenarios, tmp = driver_dirs
    ran = []

    async def broken():
        driver = run_scenarios._setup("MBROKEN", mock=True)
        session = SessionRegistry().create("r")
        driver.sessions.append(session)
        session._save_log()
        raise RuntimeError("boom in the middle")

    async def fine():
        ran.append("fine")

    monkeypatch.setitem(run_scenarios.RUNS, "BROKEN", broken)
    monkeypatch.setitem(run_scenarios.RUNS, "FINE", fine)
    await run_scenarios.main(["BROKEN", "FINE"])
    steps = (tmp / "results" / "mock" / "MBROKEN" / "driver_steps.md").read_text()
    assert "RUN ABORTED" in steps and "boom in the middle" in steps and ran == ["fine"]
    assert list((tmp / "results" / "mock" / "MBROKEN").rglob("transcript.md"))
