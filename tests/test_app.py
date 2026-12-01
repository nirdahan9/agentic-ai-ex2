"""App-level wiring (offline): runs continue in the background, replies are validated before anything
runs, a repeated New research click does not start a duplicate research."""

import asyncio

import pytest

import app
import research_manager
from conftest import ScriptedModel, text_message, tool_call
from manager_agent import manager_agent
from research_manager import SessionRegistry

ASK_A = dict(point="A", context="Broad request.", questions=[{"text": "Schools or higher education?", "options": []}], rationale="audience missing")


@pytest.fixture
def fresh_registry(monkeypatch, inner_runner):
    registry = SessionRegistry()
    monkeypatch.setattr(app, "REGISTRY", registry)
    inner_runner({})
    return registry


async def wait_for(predicate, timeout=2.0):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not predicate():
        assert loop.time() < end, "condition not reached"
        await asyncio.sleep(0.01)


async def test_start_runs_in_the_background_and_a_repeated_click_does_not_duplicate(monkeypatch, fresh_registry):
    model = ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)]])
    monkeypatch.setattr(research_manager, "manager_agent", manager_agent.clone(model=model))
    await app.start_research("Research AI agents in education")
    out = await app.start_research("Research AI agents in education")
    assert "already started" in out[3]  # shown in the notice, which the timer does not overwrite
    assert len(fresh_registry.choices()) == 1
    session = fresh_registry.get(fresh_registry.choices()[0][1])
    await wait_for(lambda: session.state.status == "waiting")
    assert model.calls == 1


async def test_a_reply_is_routed_by_the_shown_ids_and_invalid_replies_are_shown_not_run(monkeypatch, fresh_registry):
    model = ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)], [text_message("stop")]])
    monkeypatch.setattr(research_manager, "manager_agent", manager_agent.clone(model=model))
    _, _, shown, _, _ = await app.start_research("Research AI agents in education")
    session = fresh_registry.get(shown["conversation_id"])
    await wait_for(lambda: session.state.status == "waiting")
    shown = (await app.show_conversation(session.conversation_id))[2]

    _, _, _, notice, kept_text = await app._reply("answer")("   ", shown)  # empty answer: rejected, nothing runs
    assert "empty" in notice and kept_text == "   " and model.calls == 1

    await app._reply("answer")("higher education", shown)
    await wait_for(lambda: session.state.status in ("completed", "failed"))
    assert model.calls == 2 and session.state.clarifications[0].answer == "higher education"

    _, _, _, notice, _ = await app._reply("answer")("again", shown)  # the same question again: rejected
    assert "no question waiting" in notice.lower() or "not the pending question" in notice


def test_every_handler_that_touches_a_session_runs_on_the_event_loop():
    import inspect
    for handler in [app.start_research, app.show_conversation, app.cancel_research, app._reply("answer")]:
        assert inspect.iscoroutinefunction(handler), handler.__name__


async def test_cancel_through_the_app_stops_a_background_run(monkeypatch, fresh_registry):
    from test_pause_resume import BlockingModel
    model = BlockingModel([[tool_call("ask_user", "a1", **ASK_A)], [text_message("never")]])
    monkeypatch.setattr(research_manager, "manager_agent", manager_agent.clone(model=model))
    _, _, shown, _, _ = await app.start_research("Research AI agents in education")
    session = fresh_registry.get(shown["conversation_id"])
    await asyncio.wait_for(model.entered.wait(), 2)
    await app.cancel_research(shown)
    model.release.set()
    await wait_for(lambda: not session._running)
    assert session.state.status == "cancelled" and model.calls == 0 and session.state.pending_question is None
    assert (research_manager.LOG_DIR / f"{session.state.research_id}.json").exists()


async def test_approving_a_plan_version_that_is_no_longer_shown_is_refused(monkeypatch, fresh_registry):
    from test_tools import PLAN
    model = ScriptedModel([[tool_call("ask_user", "b1", point="B", context="Review.", questions=[{"text": "Keep all topics?", "options": []}], rationale="approval")]])
    monkeypatch.setattr(research_manager, "manager_agent", manager_agent.clone(model=model))
    session = fresh_registry.create("r")
    session.state.plan, session.state.plan_version = PLAN, 2
    await app._launch(session, session.start())
    await wait_for(lambda: session.state.status == "waiting")
    shown = dict((await app.show_conversation(session.conversation_id))[2], plan_version=1)  # the page still showed v1
    _, _, _, notice, _ = await app._reply("approve_plan")("", shown)
    assert "changed to version 2" in notice and not session.state.plan_is_approved


async def test_the_same_request_from_two_browser_sessions_starts_two_conversations(monkeypatch, fresh_registry):
    from types import SimpleNamespace
    model = ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)], [tool_call("ask_user", "a2", **ASK_A)]])
    monkeypatch.setattr(research_manager, "manager_agent", manager_agent.clone(model=model))
    await app.start_research("Research AI agents in education", SimpleNamespace(session_hash="tab-1"))
    await app.start_research("Research AI agents in education", SimpleNamespace(session_hash="tab-2"))
    assert len(fresh_registry.choices()) == 2


async def test_an_error_after_the_run_is_recorded_and_saved(monkeypatch, fresh_registry):
    import json
    model = ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)]])
    monkeypatch.setattr(research_manager, "manager_agent", manager_agent.clone(model=model))
    session = fresh_registry.create("r")

    async def broken_updates():
        yield "first step"
        session.state.status = "working"
        raise RuntimeError("boom after the run")

    await app._launch(session, broken_updates())
    await wait_for(lambda: session.state.status == "failed")
    await asyncio.sleep(0)
    saved = json.loads((research_manager.LOG_DIR / f"{session.state.research_id}.json").read_text())
    assert saved["status"] == "failed" and "boom after the run" in saved["failure_reason"]


class Page:
    """Stands in for gr.Request: Gradio's per-page session hash."""
    def __init__(self, session_hash):
        self.session_hash = session_hash


async def test_a_stale_timer_tick_does_not_switch_the_page_away_from_a_new_research(monkeypatch, fresh_registry):
    # A tick sent before New research (inputs: the old selection and labels) can run after the click. It must
    # show the new research and may update the list of choices, but must not set the dropdown value.
    monkeypatch.setattr(app, "_SELECTED", {})
    model = ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)], [tool_call("ask_user", "a2", **ASK_A)]])
    monkeypatch.setattr(research_manager, "manager_agent", manager_agent.clone(model=model))
    page = Page("page-1")
    old = (await app.start_research("Old research", page))[4]["value"]
    new = (await app.start_research("New research", page))[4]["value"]
    assert old != new
    report, _, shown, dropdown, labels = await app.tick(old, [], page)  # stale inputs from before the click
    assert shown["conversation_id"] == new and new in report
    assert "value" not in dropdown
    assert new in [cid for _, cid in dropdown["choices"]]
    assert labels == app._labels()
    assert app.conversation_dropdown.allow_custom_value  # a stale list must not make Gradio refuse the selection


async def test_dropdown_text_that_names_no_conversation_keeps_the_current_one(monkeypatch, fresh_registry):
    monkeypatch.setattr(app, "_SELECTED", {})
    model = ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)]])
    monkeypatch.setattr(research_manager, "manager_agent", manager_agent.clone(model=model))
    page = Page("page-1")
    current = (await app.start_research("Research AI agents in education", page))[4]["value"]
    _, _, shown, notice, dropdown = await app.pick("zzz", page)
    assert shown["conversation_id"] == current
    assert dropdown["value"] == current and "No conversation matches" in notice
    *_, shown, _, _ = await app.tick("zzz", [], page)
    assert shown["conversation_id"] == current


async def test_refresh_with_unknown_text_and_an_empty_new_research_keep_the_current_conversation(monkeypatch, fresh_registry):
    monkeypatch.setattr(app, "_SELECTED", {})
    model = ScriptedModel([[tool_call("ask_user", "a1", **ASK_A)]])
    monkeypatch.setattr(research_manager, "manager_agent", manager_agent.clone(model=model))
    page = Page("page-1")
    current = (await app.start_research("Research AI agents in education", page))[4]["value"]
    _, _, shown, _, dropdown = await app.refresh("zzz", page)
    assert shown["conversation_id"] == current and dropdown["value"] == current
    _, _, shown, notice, dropdown = await app.start_research("   ", page)
    assert shown["conversation_id"] == current and dropdown["value"] == current and "Type a research question" in notice
    app.forget_page(page)
    assert "page-1" not in app._SELECTED
