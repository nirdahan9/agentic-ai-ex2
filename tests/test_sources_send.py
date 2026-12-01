"""Section 4: sources in the report, citation checks, and the separate send tool with approval (offline)."""

import pytest
from agents import Runner

import messenger
import research_manager
from conftest import ScriptedModel, approved_state, invoke, message_with_citations, result, text_message, tool_call
from contracts import Clarification
from email_agent import EmailDraft
from manager_agent import manager_agent
from research_manager import InvalidReply, SessionRegistry
from research_tools import search_web, send_report, write_report
from search_agent import SearchOutcome, search_agent
from test_tools import PLAN, REPORT
from writer_agent import ReportData

DRAFT = EmailDraft(subject="AI agents in higher education", text_body="# Report\n\nReport text [S1]")


def state_with_findings():
    """Approved plan; S1 in scope (teaching), S2 out of scope (student services, after narrowing)."""
    state = approved_state(PLAN)
    s1 = state.register_source("Teaching study", "https://t.example/study", "q teaching")
    s2 = state.register_source("Services page", "https://s.example/page", "q services")
    state.outcomes += [
        SearchOutcome(query="q teaching", topic="teaching", status="success", summary="teaching summary", sources=[s1]),
        SearchOutcome(query="q services", topic="student services", status="success", summary="services summary", sources=[s2]),
    ]
    state.approved_topics = ["teaching"]
    return state


def report(**changes) -> ReportData:
    return REPORT.model_copy(update=changes)


# ---------- the report and its sources ----------

async def test_report_has_assumptions_limitations_gaps_and_a_sources_list_built_from_saved_sources(inner_runner):
    inner_runner({"Writer Agent": lambda _: result(report())})
    state = state_with_findings()
    await invoke(write_report, state, research_question="q", focus_notes="", rationale="x")
    md = state.report.markdown_report
    for heading in ["## Assumptions", "## Limitations", "## Information gaps", "## Sources"]:
        assert heading in md
    assert '[S1] Teaching study — https://t.example/study (query: "q teaching")' in md
    assert "https://s.example/page" not in md  # not cited, not listed
    assert state.report_cited_ids == ["S1"] and state.report_version == 1


@pytest.mark.parametrize("bad, problem", [
    (dict(findings=["claim [S9]"]), "not given to it"),
    (dict(markdown_report="See https://invented.example/paper [S1]"), "did not return"),
    (dict(findings=["no citation"], markdown_report="No citations here."), "cites no source"),
    (dict(findings=["services claim [S2]"]), "not given to it"),  # S2 exists but is outside the approved scope
])
async def test_a_report_that_cites_what_was_not_received_is_refused(inner_runner, bad, problem):
    inner_runner({"Writer Agent": lambda _: result(report(**bad))})
    state = state_with_findings()
    out = await invoke(write_report, state, research_question="q", focus_notes="", rationale="x")
    assert out["status"] == "failed" and problem in out["reason"]
    assert state.report is None and "write_report" in state.failed_actions  # a new attempt counts as a retry


async def test_a_received_url_in_the_text_is_accepted(inner_runner):
    inner_runner({"Writer Agent": lambda _: result(report(markdown_report="Study at https://t.example/study [S1]."))})
    state = state_with_findings()
    await invoke(write_report, state, research_question="q", focus_notes="", rationale="x")
    assert state.report is not None


async def test_the_users_assumptions_appear_in_the_report(inner_runner):
    inner_runner({"Writer Agent": lambda _: result(report())})
    state = state_with_findings()
    state.clarifications.append(Clarification(question_id="q-1", point="A", questions=["Which region?"], kind="assume", answer="assume global"))
    await invoke(write_report, state, research_question="q", focus_notes="", rationale="x")
    assert "proceed on explicit assumptions for: Which region? (assume global)" in state.report.markdown_report


# ---------- the send tool ----------

def report_ready_state():
    state = state_with_findings()
    state.report, state.report_version, state.report_cited_ids = report(), 1, ["S1"]
    state.report_after_findings = state.successful_findings  # written after all current findings
    return state


async def test_send_report_prepares_a_draft_and_never_sends(inner_runner, monkeypatch):
    sent = []
    monkeypatch.setattr(messenger, "send_email", lambda *a, **k: sent.append(a))
    monkeypatch.setenv("EMAIL_MODE", "send")
    monkeypatch.setenv("EMAIL_RECIPIENT", "team@example.com")
    monkeypatch.setenv("EMAIL_SMTP_SERVER", "smtp.example.com")
    inner_runner({"Email Agent": lambda _: result(DRAFT)})
    state = report_ready_state()
    out = await invoke(send_report, state, rationale="offer to send")
    assert out["recipient"] == "team@example.com" and out["subject"] == DRAFT.subject and out["mode"] == "send"
    assert "SMTP" in out["channel"] and state.pending_send.send_id == out["send_id"] and sent == []


async def test_send_report_needs_a_current_report_and_only_once_per_report(inner_runner):
    inner_runner({"Email Agent": lambda _: result(DRAFT)})
    state = state_with_findings()
    out = await invoke(send_report, state, rationale="x")
    assert out["status"] == "blocked" and "no current report" in out["reason"]
    state = report_ready_state()
    from contracts import SendRecord
    state.sends.append(SendRecord(send_id="m-1", report_version=1, channel="c", recipient="r", subject="s", decision="rejected", result="not_sent"))
    out = await invoke(send_report, state, rationale="x")
    assert out["status"] == "blocked" and "already offered" in out["reason"]


async def test_an_email_draft_with_an_invented_url_is_refused(inner_runner):
    inner_runner({"Email Agent": lambda _: result(DRAFT.model_copy(update={"text_body": "See [the paper](https://invented.example/p) [S1]"}))})
    state = report_ready_state()
    out = await invoke(send_report, state, rationale="x")
    assert out["status"] == "failed" and state.pending_send is None


async def test_no_search_while_a_send_decision_is_pending(inner_runner):
    fake = inner_runner({"Email Agent": lambda _: result(DRAFT), "Search Agent": lambda m: result("s")})
    state = report_ready_state()
    await invoke(send_report, state, rationale="x")
    out = await invoke(search_web, state, searches=[PLAN.searches[0].model_dump()], rationale="x")
    assert out["status"] == "blocked" and "send decision" in out["reason"]
    assert "Search Agent" not in [name for name, _ in fake.calls]


# ---------- the send decision through the session ----------

@pytest.fixture
def send_session(monkeypatch, inner_runner):
    def make(mode="simulate", smtp=None):
        monkeypatch.setenv("EMAIL_MODE", mode)
        monkeypatch.setenv("EMAIL_RECIPIENT", "me@example.com")
        monkeypatch.setenv("EMAIL_ADDRESS", "sender@example.com")
        monkeypatch.setenv("EMAIL_SMTP_SERVER", "smtp.example.com")  # configured, but send_email is always patched
        sent = []

        def fake_send(subject, text, html, to=None):
            if smtp:
                raise smtp
            sent.append((subject, to))
        monkeypatch.setattr(messenger, "send_email", fake_send)
        model = ScriptedModel([[tool_call("send_report", "m1", rationale="offer to send")]])
        monkeypatch.setattr(research_manager, "manager_agent", manager_agent.clone(model=model))
        inner_runner({"Email Agent": lambda _: result(DRAFT)})
        session = SessionRegistry().create("r")
        session.state = report_ready_state()
        session.state.conversation_id = session.conversation_id
        return session, sent, model
    return make


async def drain(gen):
    return [u async for u in gen]


async def test_the_send_is_shown_for_approval_with_channel_recipient_subject_and_content(send_session):
    session, sent, model = send_session()
    updates = await drain(session.start())
    assert session.state.status == "waiting" and model.calls == 1 and sent == []
    shown = updates[-1]
    for part in ["**Channel:** Email — SIMULATION", "**Recipient:** me@example.com", f"**Subject:** {DRAFT.subject}", DRAFT.text_body]:
        assert part in shown
    assert "# Report" in shown  # the report itself is shown too


async def test_approve_in_simulation_sends_nothing_and_keeps_the_report(send_session):
    session, sent, _ = send_session()
    await drain(session.start())
    view = await session.decide_send(session.state.research_id, session.state.pending_send.send_id, approve=True)
    assert sent == [] and session.state.sends[-1].result == "simulated" and session.state.status == "completed"
    assert "# Report" in view and session.state.pending_send is None


async def test_approve_in_send_mode_sends_once_to_the_configured_recipient(send_session):
    session, sent, _ = send_session(mode="send")
    await drain(session.start())
    rid, mid = session.state.research_id, session.state.pending_send.send_id
    await session.decide_send(rid, mid, approve=True)
    with pytest.raises(InvalidReply):
        await session.decide_send(rid, mid, approve=True)  # a second click cannot send twice
    assert sent == [(DRAFT.subject, "me@example.com")] and session.state.sends[-1].result == "sent"


async def test_a_failed_send_is_reported_and_the_report_stays(send_session):
    session, _, _ = send_session(mode="send", smtp=ConnectionRefusedError("smtp down"))
    await drain(session.start())
    view = await session.decide_send(session.state.research_id, session.state.pending_send.send_id, approve=True)
    record = session.state.sends[-1]
    assert record.result == "failed" and "smtp down" in record.error and "# Report" in view


async def test_reject_keeps_the_report_and_sends_nothing(send_session):
    session, sent, _ = send_session(mode="send")
    await drain(session.start())
    view = await session.decide_send(session.state.research_id, session.state.pending_send.send_id, approve=False)
    assert sent == [] and session.state.sends[-1].decision == "rejected" and "# Report" in view


async def test_a_send_decision_is_not_a_clarification_and_vice_versa(send_session):
    session, sent, model = send_session()
    await drain(session.start())
    with pytest.raises(InvalidReply, match="no question waiting"):
        await drain(session.answer(session.state.research_id, session.state.pending_send.send_id, "answer", "yes, send it"))
    assert session.state.pending_send is not None and session.state.clarifications == [] and model.calls == 1




async def test_a_search_in_the_same_turn_as_send_report_never_runs(inner_runner):
    fake = inner_runner({"Email Agent": lambda _: result(DRAFT), "Search Agent": lambda m: result("s", [message_with_citations(search_agent, "s", [("P", "https://p.example/")])])})
    state = report_ready_state()
    model = ScriptedModel([[tool_call("search_web", "s1", searches=[PLAN.searches[0].model_dump()], rationale="eager"),
                            tool_call("send_report", "m1", rationale="offer")]])
    await Runner.run(manager_agent.clone(model=model), "r", context=state)
    assert "Search Agent" not in [name for name, _ in fake.calls] and state.pending_send is not None and model.calls == 1


async def test_a_received_url_with_html_escaped_ampersands_is_accepted_in_the_email(inner_runner):
    inner_runner({"Email Agent": lambda _: result(DRAFT.model_copy(update={"text_body": 'Study: https://t.example/study?a=1&amp;b=2 [S1]'}))})
    state = report_ready_state()
    state.sources["S1"] = state.sources["S1"].model_copy(update={"url": "https://t.example/study?a=1&b=2"})
    out = await invoke(send_report, state, rationale="x")
    assert out.get("send_id") and state.pending_send is not None



# ---------- review round 1 regressions ----------

async def test_the_html_that_is_sent_is_rendered_from_the_approved_text(send_session):
    session, sent, _ = send_session()
    await drain(session.start())
    pending = session.state.pending_send
    from email_agent import render_html
    assert pending.html_body == render_html(pending.text_body)
    assert "<h1>Report</h1>" in pending.html_body and "Report text [S1]" in pending.html_body
    assert "generated by code from exactly this text" in session.render()


def test_raw_html_in_the_text_is_escaped_in_the_email():
    from email_agent import render_html
    assert "<script>" not in render_html("hello <script>alert(1)</script>")


@pytest.mark.parametrize("url", ["https://en.wikipedia.org/wiki/Mercury_(planet)", "https://a.example/it's", "https://a.example/x?a=1&b=2"])
def test_received_urls_with_parentheses_quotes_or_ampersands_are_recognized(url):
    from research_tools import check_citations
    for text in [f"See {url} [S1].", f"**{url}** [S1]", f"[link]({url}) [S1]", f"{url.replace('&', '&amp;')} [S1]"]:
        assert check_citations(text, {"S1"}, {url}) == [], text


@pytest.mark.parametrize("text, problem", [
    ("See [S1–S9].", "cannot be checked"),
    ("See [S1][S2-S9].", "cannot be checked"),
    ("See www.invented.example/paper [S1].", "did not return"),
    ("See [S1](//evil.example/x).", "did not return"),
    ("Mail [x](mailto:a@b.example) [S1].", "did not return"),
    ("ftp://evil.example/file [S1]", "did not return"),
    ("See [S1, S9].", "not given to it"),
])
def test_ranges_malformed_groups_and_scheme_less_urls_are_caught(text, problem):
    from research_tools import check_citations
    assert any(problem in p for p in check_citations(text, {"S1"}, set()))


async def test_writer_sections_that_the_code_adds_are_not_duplicated(inner_runner):
    md = "# Report\n\nBody [S1].\n\n## Limitations\n\n- writer list\n\n## Sources\n\n- [S1] something\n\n## Conclusion\n\nEnd."
    inner_runner({"Writer Agent": lambda _: result(report(markdown_report=md))})
    state = state_with_findings()
    await invoke(write_report, state, research_question="q", focus_notes="", rationale="x")
    final = state.report.markdown_report
    assert final.count("## Limitations") == 1 and final.count("## Sources") == 1 and "writer list" not in final
    assert "## Conclusion" in final and "End." in final
    assert "removed writer sections" in state.decisions[-1].output_summary


async def test_a_failing_send_report_counts_toward_retries(inner_runner):
    bad = DRAFT.model_copy(update={"text_body": "See https://invented.example [S1]"})
    inner_runner({"Email Agent": lambda _: result(bad)})
    import dataclasses
    state = report_ready_state()
    state.limits = dataclasses.replace(state.limits, max_retries=1)
    await invoke(send_report, state, rationale="x")
    await invoke(send_report, state, rationale="x")  # retry 1/1
    out = await invoke(send_report, state, rationale="x")
    assert out["status"] == "blocked" and out["reason"].startswith("Run limit reached") and state.usage.retries == 1


async def test_cancel_during_smtp_is_refused_and_the_status_stays_consistent(send_session, monkeypatch):
    import asyncio
    session, _, _ = send_session(mode="send")
    await drain(session.start())
    release = asyncio.Event()

    def slow_send(*args, **kwargs):
        import time
        while not release.is_set():
            time.sleep(0.01)
    monkeypatch.setattr(messenger, "send_email", slow_send)
    decision = asyncio.ensure_future(session.decide_send(session.state.research_id, session.state.pending_send.send_id, approve=True))
    await asyncio.sleep(0.05)
    with pytest.raises(InvalidReply, match="being sent"):
        session.cancel()
    release.set()
    await decision
    assert session.state.status == "completed" and session.state.sends[-1].result == "sent"


async def test_cancel_with_only_a_send_offer_keeps_the_research_completed(send_session):
    session, sent, _ = send_session(mode="send")
    await drain(session.start())
    session.cancel()
    assert session.state.status == "completed" and sent == [] and session.state.sends[-1].decision == "cancelled"


async def test_app_send_buttons_route_by_the_shown_send_id(send_session, monkeypatch):
    import app
    session, sent, _ = send_session()
    registry = SessionRegistry()
    registry._sessions[session.conversation_id] = session
    monkeypatch.setattr(app, "REGISTRY", registry)
    await drain(session.start())
    shown = (await app.show_conversation(session.conversation_id))[2]
    stale = dict(shown, send_id="m-old")
    _, _, _, notice, _ = await app._send_decision(True)(stale)
    assert "not the message waiting" in notice and session.state.pending_send is not None
    _, _, _, notice, _ = await app._send_decision(False)(shown)
    assert "rejected" in notice.lower() and session.state.sends[-1].decision == "rejected"



# ---------- review round 2 regressions ----------

async def test_only_exact_reserved_headings_are_stripped_and_checks_use_the_stripped_body(inner_runner):
    md = ("# Report\n\n## Sources of renewable energy in Israel\n\nSolar is 10% [S1].\n\n"
          "## Limitations of the 2023 law\n\nThe law caps X [S1].\n\n## Limitations:\n\n- writer list [S9]\n")
    inner_runner({"Writer Agent": lambda _: result(report(markdown_report=md, findings=["f [S1]"]))})
    state = state_with_findings()
    out = await invoke(write_report, state, research_question="q", focus_notes="", rationale="x")
    final = state.report.markdown_report
    assert "Sources of renewable energy in Israel" in final and "Limitations of the 2023 law" in final
    assert "writer list" not in final and out.get("status") != "failed"  # [S9] sat only in the stripped section


async def test_a_body_whose_only_citations_were_in_a_stripped_section_is_refused(inner_runner):
    md = "# Report\n\nNo citations in the body.\n\n## Sources\n\n- [S1] x\n"
    inner_runner({"Writer Agent": lambda _: result(report(markdown_report=md, findings=["no citation"]))})
    state = state_with_findings()
    out = await invoke(write_report, state, research_question="q", focus_notes="", rationale="x")
    assert out["status"] == "failed" and "cites no source" in out["reason"]


async def test_the_code_built_sources_list_passes_the_email_check_even_with_odd_titles(inner_runner):
    state = state_with_findings()
    state.sources["S1"] = state.sources["S1"].model_copy(update={"title": "www.gov.il - Galaxy [S23] review", "query": "site:www.gov.il solar"})
    state.outcomes[0].sources[0] = state.sources["S1"]
    inner_runner({"Writer Agent": lambda _: result(report())})
    await invoke(write_report, state, research_question="q", focus_notes="", rationale="x")
    faithful = DRAFT.model_copy(update={"text_body": state.report.markdown_report})
    inner_runner({"Email Agent": lambda _: result(faithful)})
    out = await invoke(send_report, state, rationale="x")
    assert out.get("send_id"), out


def test_brackets_with_s_followed_by_digits_inside_words_are_not_citations():
    from research_tools import check_citations
    assert check_citations("Uses [CSS3] and [MS365] tools [S1].", {"S1"}, set()) == []


async def test_a_failed_research_drops_a_pending_send_and_it_cannot_be_sent(send_session):
    session, sent, _ = send_session(mode="send")
    await drain(session.start())
    send_id = session.state.pending_send.send_id
    session._fail("simulated failure")
    assert session.state.pending_send is None and session.state.sends[-1].result == "not_sent"
    with pytest.raises(InvalidReply):
        await session.decide_send(session.state.research_id, send_id, approve=True)
    assert sent == [] and session.state.status == "failed"


# ---------- review round 3 / verifier regressions ----------

@pytest.mark.parametrize("text", [
    "See https://t.example/study-fake-2025 [S1].",            # invented deep link that starts with a received URL
    "See https://t.example/study/extra [S1].",
    "Text [S1]\n\n[S1]: evil.example/fake",                  # reference-style definition
    "Read [more][r] [S1]\n\n[r]: //evil.example/x",
    "Write to <evil@evil.example> [S1].",                    # email autolink
])
def test_invented_links_hidden_behind_received_strings_or_markdown_forms_are_caught(text):
    from research_tools import check_citations
    problems = check_citations(text, {"S1"}, {"https://t.example/study"}, {"study", "t.example"})
    assert any("did not return" in p for p in problems), text


def test_a_received_url_followed_by_punctuation_is_accepted():
    from research_tools import check_citations
    for text in ["See https://t.example/study.", "(https://t.example/study)", "https://t.example/study, then [S1]"]:
        assert check_citations(text + " [S1]", {"S1"}, {"https://t.example/study"}) == [], text


def test_a_short_title_inside_an_invented_url_does_not_hide_it():
    from research_tools import check_citations
    problems = check_citations("Body https://invented.example/paper [S1]", {"S1"}, {"https://t.example/study"}, {"invented"})
    assert any("did not return" in p for p in problems)


def test_headings_inside_fenced_code_are_not_treated_as_sections():
    from research_tools import strip_code_sections
    md = "# Report\n\n```\n# Sources\n```\nbody [S1]\n## Next\nmore\n\n## Sources\n\n- x"
    body, removed = strip_code_sections(md)
    assert "body [S1]" in body and "## Next" in body and "more" in body and "# Sources\n```" in body
    assert removed == ["Sources"] and "- x" not in body


async def test_a_user_assumption_with_a_host_name_does_not_block_sending(inner_runner):
    state = state_with_findings()
    state.clarifications.append(Clarification(question_id="q-1", point="A", questions=["Which data?"], kind="assume", answer="assume data from www.oecd.org"))
    inner_runner({"Writer Agent": lambda _: result(report())})
    await invoke(write_report, state, research_question="q", focus_notes="", rationale="x")
    assert "www.oecd.org" in state.report.markdown_report
    inner_runner({"Email Agent": lambda _: result(DRAFT.model_copy(update={"text_body": state.report.markdown_report}))})
    out = await invoke(send_report, state, rationale="x")
    assert out.get("send_id"), out


async def test_follow_up_questions_are_checked_too(inner_runner):
    inner_runner({"Writer Agent": lambda _: result(report(follow_up_questions=["See https://invented.example/next"]))})
    state = state_with_findings()
    out = await invoke(write_report, state, research_question="q", focus_notes="", rationale="x")
    assert out["status"] == "failed"


async def test_the_email_agent_structured_output_works_through_the_real_runner():
    import json as _json
    from email_agent import email_agent
    model = ScriptedModel([[text_message(_json.dumps({"subject": "Subject", "text_body": "# Body [S1]"}))]])
    run = await Runner.run(email_agent.clone(model=model), "report")
    assert isinstance(run.final_output, EmailDraft) and run.final_output.subject == "Subject"



# ---------- user-chosen recipient and the send offer below the report ----------

async def test_the_user_can_change_the_recipient_before_approving(send_session):
    session, sent, _ = send_session(mode="send")
    await drain(session.start())
    await session.decide_send(session.state.research_id, session.state.pending_send.send_id, True, recipient=" colleague@example.org ")
    assert sent == [(DRAFT.subject, "colleague@example.org")]
    record = session.state.sends[-1]
    assert record.recipient == "colleague@example.org" and record.result == "sent"
    assert "address changed by the user" in session.log[-1]


@pytest.mark.parametrize("bad", [
    "not-an-address", "a@b.example, c@d.example", "a@b.example\nBcc: x@y.example", "<a@b.example>",
    "=?utf-8?q?a=40e.com=2C?=x@b.com",            # encoded word hiding a second recipient
    "g:a@b.com", "a@b:c.com",                     # group syntax / stray colon
    "a@b.com(c)x.com", "a)b@c.com",               # comments
    "a@[1.2.3.4].com", "a\x00b@c.com", "a@b.c0m",
    ".a@c.com", "a.@c.com", "john..doe@corp.com",  # dots that many servers refuse
])
async def test_an_invalid_recipient_is_refused_and_nothing_is_sent(send_session, bad):
    session, sent, _ = send_session(mode="send")
    await drain(session.start())
    with pytest.raises(InvalidReply, match="not a single valid email address"):
        await session.decide_send(session.state.research_id, session.state.pending_send.send_id, True, recipient=bad)
    assert sent == [] and session.state.pending_send is not None  # still waiting; the user can fix the address


async def test_send_mode_without_a_configured_sender_is_refused_up_front(send_session, monkeypatch):
    session, sent, model = send_session(mode="send")
    monkeypatch.setenv("EMAIL_RECIPIENT", "")
    monkeypatch.setenv("EMAIL_ADDRESS", "")
    out = await invoke(send_report, session.state, rationale="x")
    assert out["status"] == "failed" and "not configured" in out["reason"] and session.state.pending_send is None


async def test_simulation_without_a_recipient_says_so_plainly(send_session, monkeypatch):
    session, sent, _ = send_session(mode="simulate")
    monkeypatch.setenv("EMAIL_RECIPIENT", "")
    monkeypatch.setenv("EMAIL_ADDRESS", "")
    await drain(session.start())
    assert "simulation only" in session.state.pending_send.recipient


async def test_a_typed_recipient_is_ignored_when_rejecting(send_session):
    session, sent, _ = send_session(mode="send")
    await drain(session.start())
    await session.decide_send(session.state.research_id, session.state.pending_send.send_id, False, recipient="someone@example.org")
    assert sent == [] and session.state.sends[-1].decision == "rejected"


async def test_the_send_offer_is_shown_after_the_report(send_session):
    session, _, _ = send_session()
    await drain(session.start())
    view = session.render()
    assert view.index("# Report") < view.index("Send this report?")
    assert "**Recipient** box" in view



def test_exported_evidence_redacts_typed_recipients_but_keeps_test_domains(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scenarios"))
    import export
    monkeypatch.setenv("EMAIL_ADDRESS", "")
    monkeypatch.setenv("EMAIL_RECIPIENT", "")
    (tmp_path / "t.md").write_text("sent to colleague@university.edu; fixture tester@example.com; mock https://mock.example/x")
    export.redact_tree(tmp_path)
    text = (tmp_path / "t.md").read_text()
    assert "colleague@university.edu" not in text and "<email-address>" in text
    assert "tester@example.com" in text and "mock.example" in text


def test_a_valid_plain_address_is_accepted_exactly_as_typed():
    from research_manager import valid_single_address
    for good in ["colleague@university.edu", "first.last+tag@sub.example.org"]:
        assert valid_single_address(good)



async def test_the_notice_after_approval_says_what_actually_happened(send_session, monkeypatch):
    import app
    session, sent, _ = send_session(mode="send", smtp=ConnectionRefusedError("smtp down"))
    registry = SessionRegistry()
    registry._sessions[session.conversation_id] = session
    monkeypatch.setattr(app, "REGISTRY", registry)
    await drain(session.start())
    shown = (await app.show_conversation(session.conversation_id))[2]
    _, _, _, notice, _ = await app._send_decision(True)(shown, "")
    assert "failed" in notice and "smtp down" in notice
