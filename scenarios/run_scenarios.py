"""Acceptance-scenario driver (assignment section 5).

Drives the real ResearchSession (the same code the Gradio app uses) with fixed user replies, saves each
conversation's JSON log and exports transcript.md, tool_log.md and report.md next to it.

  R1, R2 — REAL runs: real manager, planner, search (OpenAI hosted web search) and writer.
  M1-M3  — MOCK search: the manager, planner and writer are real LLM calls, but the search agent is
           replaced by labeled mock results ([MOCK] titles, https://mock.example URLs). Used, as the
           assignment allows, for a branch that is hard to reproduce (point C), conversation
           separation, and failures/limits/cancel.

Usage: .venv/bin/python scenarios/run_scenarios.py R1 R2 M1 M2 M3   (costs money: real LLM calls)
Email sending is always simulated here (EMAIL_MODE=simulate).
"""

import asyncio
import contextvars
import dataclasses
import json
import os
import re
import shutil
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scenarios"))

import research_manager  # noqa: E402
import research_tools  # noqa: E402
from agents import Runner as RealRunner  # noqa: E402
from agents.items import MessageOutputItem  # noqa: E402
from openai.types.responses import ResponseOutputMessage, ResponseOutputText  # noqa: E402
from openai.types.responses.response_output_text import AnnotationURLCitation  # noqa: E402
from research_manager import InvalidReply, SessionRegistry  # noqa: E402
from search_agent import search_agent  # noqa: E402

import export  # noqa: E402

os.environ["EMAIL_MODE"] = "simulate"  # set after the imports (their load_dotenv runs first); read at call time
RESULTS = ROOT / "results"
LIVE_LOGS = ROOT / "logs" / "scenario-runs"  # gitignored: unredacted live logs never land in results/

GENERAL = "Research AI agents in education"
DETAILED = ("Summarize published evidence (2023–2026) on whether AI tutoring agents in university STEM courses improve "
            "exam scores or course pass rates. Audience: a provost deciding on a one-semester pilot. Global scope; "
            "compare randomized or quasi-experimental studies only.")


# ---------------------------------------------------------------- mock search (labeled)

MOCK_TAG: contextvars.ContextVar[str] = contextvars.ContextVar("mock_tag", default="mock")
MOCK_PLAN: contextvars.ContextVar[object] = contextvars.ContextVar("mock_plan", default=None)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def _mock_result(summary: str, citations: list[tuple[str, str]]):
    raw = ResponseOutputMessage(
        id="msg_mock", type="message", role="assistant", status="completed",
        content=[ResponseOutputText(type="output_text", text=summary, annotations=[
            AnnotationURLCitation(type="url_citation", title=t, url=u, start_index=0, end_index=1) for t, u in citations])],
    )
    return SimpleNamespace(final_output=summary, new_items=[MessageOutputItem(agent=search_agent, raw_item=raw)])


class MockSearchRunner:
    """Replaces research_tools.Runner: only the search agent is mocked; every other agent runs for real."""

    calls: list[str] = []

    @staticmethod
    async def run(agent, message, **kwargs):
        if agent is not search_agent:
            return await RealRunner.run(agent, message, **kwargs)
        query = message.split("\n")[0].removeprefix("Search term: ").strip()
        MockSearchRunner.calls.append(query)
        return await MOCK_PLAN.get()(query, MOCK_TAG.get())


async def mock_two_directions(query: str, tag: str):
    """M1: findings that point in two directions (teaching experiments vs running service systems)."""
    q = query.lower()
    url = f"https://mock.example/{tag}/{_slug(query)}"
    if any(w in q for w in ["tutor", "teach", "learning outcome", "exam", "classroom", "course"]):
        return _mock_result("[MOCK] Several 2024–2026 classroom experiments with AI tutoring agents in university courses "
                            "report small exam-score gains, but samples are small and results are mixed.",
                            [(f"[MOCK] Teaching experiment report — {query}", url + "/teaching")])
    if any(w in q for w in ["advis", "service", "admission", "chatbot", "retention", "support", "administr"]):
        return _mock_result("[MOCK] Many universities already run AI service agents for admissions, advising and IT "
                            "support in production; reported outcomes are response times and staff hours, not learning.",
                            [(f"[MOCK] Service deployment report — {query}", url + "/services")])
    return _mock_result("[MOCK] The evidence splits into two different kinds of application: teaching experiments with "
                        "learning outcomes, and production student-service systems with operational outcomes. They are "
                        "measured differently and point to different recommendations.",
                        [(f"[MOCK] Overview — {query}", url + "/overview-1"), (f"[MOCK] Overview (2) — {query}", url + "/overview-2")])


async def mock_simple(query: str, tag: str):
    """M2/M3: one plausible mock finding per query, tagged with the conversation, so mixing would be visible."""
    summary = (f"[MOCK] Mock evidence for '{query}': a 2025 multi-institution report describes pilots of AI agents for "
               "tutoring, advising and administrative support; early results show higher engagement and faster "
               "student support, while measured learning gains are small and mixed. Governance, privacy and staff "
               f"training are named as the main conditions for adoption. (Mock source for conversation '{tag}'.)")
    return _mock_result(summary, [(f"[MOCK] {tag} report — {query}", f"https://mock.example/{tag}/{_slug(query)}")])


_FAILURE_COUNTER = {"n": 0}


async def mock_failures(query: str, tag: str):
    """M3: the first search fails, the second comes back empty, then results succeed."""
    _FAILURE_COUNTER["n"] += 1
    n = _FAILURE_COUNTER["n"]
    if n == 1:
        raise TimeoutError("[MOCK] search service timed out")
    if n == 2:
        return SimpleNamespace(final_output="", new_items=[])
    return await mock_simple(query, tag)


async def mock_slow(query: str, tag: str):
    """M3 cancel: a slow search, so Cancel lands while the manager is running."""
    await asyncio.sleep(4)
    return await mock_simple(query, tag)


# ---------------------------------------------------------------- driving a conversation

class Driver:
    def __init__(self, name: str, out_dir: Path, mock: bool):
        self.name, self.out_dir, self.mock = name, out_dir, mock
        self.steps: list[str] = []
        self.sessions = []

    def note(self, text: str) -> None:
        print(f"[{self.name}] {text}", flush=True)
        self.steps.append(text)

    async def drain(self, gen):
        async for _ in gen:
            pass

    async def run_until_stop(self, session, replies: dict, max_rounds: int = 10) -> None:
        """Start the session and answer every waiting point with the reply policy until it stops."""
        st = session.state
        if st.usage.manager_runs == 0 and st.status == "working":
            await self.drain(session.start())
        for _ in range(max_rounds):
            if st.status != "waiting":
                break
            if st.pending_send is not None:
                approve = replies.get("send", True)
                self.note(f"send offer `{st.pending_send.send_id}` ({st.pending_send.channel}) → {'Approve send' if approve else 'Reject send'}")
                await session.decide_send(st.research_id, st.pending_send.send_id, approve)
                continue
            p = st.pending_question
            point = p.request.point
            seen = sum(1 for c in st.clarifications if c.point == point)
            policy = replies.get(point, ("assume", ""))
            kind, text = policy(seen) if callable(policy) else policy
            self.note(f"point {point} (plan v{p.plan_version}) asked: {[q.text for q in p.request.questions]} → {kind}: {text!r}")
            await self.drain(session.answer(st.research_id, p.question_id, kind, text))
        self.note(f"stopped: status={st.status} failure={st.failure_reason!r}")

    def save(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for session in self.sessions:
            session._save_log()
            log_path = research_manager.LOG_DIR / f"{session.state.research_id}.json"
            target = self.out_dir if len(self.sessions) == 1 else self.out_dir / session.state.research_id
            target.mkdir(parents=True, exist_ok=True)
            if not log_path.exists():
                continue
            data = json.loads(log_path.read_text(encoding="utf-8"))
            data["evidence_type"] = "mock_search" if self.mock else "real"
            (target / log_path.name).write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            export.export(target / log_path.name, target, self.mock)
        export.redact_tree(self.out_dir)  # no personal email address in the evidence files
        banner = export.MOCK_BANNER if self.mock else export.REAL_BANNER
        (self.out_dir / "driver_steps.md").write_text(
            banner + f"# Driver steps — {self.name}\n\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(self.steps, 1)) + "\n",
            encoding="utf-8")


def _setup(name: str, mock: bool, plan=None) -> Driver:
    out = RESULTS / ("mock" if mock else "real") / name
    driver = Driver(name, out, mock)
    CURRENT["driver"] = driver  # set first, so an error below is recorded for this run
    if out.exists():  # a rerun replaces this run's evidence, never mixes old and new files
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    live = LIVE_LOGS / name
    if live.exists():
        shutil.rmtree(live)
    live.mkdir(parents=True, exist_ok=True)
    research_manager.LOG_DIR = live
    research_tools.Runner = MockSearchRunner if mock else RealRunner
    if plan is not None:
        MOCK_PLAN.set(plan)
    return driver


A_BROAD = ("Both schools and universities. Goal: a survey of how AI agents are used, for education leaders. "
           "Global scope, last three years.")
B_NARROW = "Focus on higher education and measurable outcomes."
C_NARROW = "Go deeper into teaching and tutoring applications with measurable learning outcomes; leave out administrative service chatbots."


async def run_r1() -> None:
    d = _setup("R1_general", mock=False)
    s = SessionRegistry().create(GENERAL)
    d.sessions.append(s)
    await d.run_until_stop(s, {
        "A": ("answer", A_BROAD),
        "B": lambda seen: ("answer", B_NARROW) if seen == 0 else ("approve_plan", ""),
        "C": ("answer", C_NARROW),
        "send": True,
    })
    d.save()


async def run_r2() -> None:
    d = _setup("R2_detailed", mock=False)
    s = SessionRegistry().create(DETAILED)
    d.sessions.append(s)
    await d.run_until_stop(s, {"A": ("assume", ""), "B": ("approve_plan", ""), "C": ("assume", ""), "send": False})
    d.save()


async def run_m1() -> None:
    d = _setup("M1_change_during_research", mock=True, plan=mock_two_directions)
    MOCK_TAG.set("m1")
    s = SessionRegistry().create(GENERAL)
    d.sessions.append(s)
    await d.run_until_stop(s, {
        "A": ("answer", "Higher education. Goal: an overview of applications for university leaders. Global, last three years."),
        "B": ("approve_plan", ""),
        "C": ("answer", C_NARROW),
        "send": False,
    })
    d.save()


async def run_m2() -> None:
    d = _setup("M2_two_conversations", mock=True, plan=mock_simple)
    registry = SessionRegistry()
    a = registry.create(GENERAL)
    b = registry.create("Compare AI teaching assistants used in medical schools")
    d.sessions += [a, b]
    MOCK_TAG.set("conversation-A")
    await d.drain(a.start())
    d.note(f"A started and paused: status={a.state.status}, point={a.state.pending_question and a.state.pending_question.request.point}")
    MOCK_TAG.set("conversation-B")
    await d.run_until_stop(b, {"A": ("assume", ""), "B": ("approve_plan", ""), "C": ("assume", ""), "send": False})
    d.note(f"B finished while A waited: B status={b.state.status}, B sources={len(b.state.sources)}; A still {a.state.status}")
    MOCK_TAG.set("conversation-A")
    qid = a.state.pending_question.question_id
    results = await asyncio.gather(
        d.drain(a.answer(a.state.research_id, qid, "answer", "Higher education, global, last three years; overview for university leaders.")),
        d.drain(a.answer(a.state.research_id, qid, "answer", "Higher education, global, last three years; overview for university leaders.")),
        return_exceptions=True,
    )
    d.note("double click on Submit answer for A: " + ", ".join(
        "accepted" if r is None else f"refused ({type(r).__name__}: {r})" for r in results))
    await d.run_until_stop(a, {"B": ("approve_plan", ""), "C": ("assume", ""), "send": False})
    a_urls = {src.url for src in a.state.sources.values()}
    leaked = [u for u in a_urls if "/conversation-B/" in u]
    d.note(f"A resumed from its question: clarifications={[c.kind for c in a.state.clarifications]}, "
           f"A sources={len(a_urls)}, sources from conversation B inside A: {leaked or 'none'}")
    d.save()


async def run_m3() -> None:
    d = _setup("M3_failures_limits_cancel", mock=True, plan=mock_failures)
    MOCK_TAG.set("m3")
    _FAILURE_COUNTER["n"] = 0
    registry = SessionRegistry()
    s = registry.create(GENERAL)
    s.state.limits = dataclasses.replace(s.state.limits, max_searches=4, max_retries=1)
    d.sessions.append(s)
    d.note("limits for this conversation: max_searches=4, max_retries=1; mock search: 1st call times out, 2nd is empty, then results")
    await d.run_until_stop(s, {
        "A": ("answer", "Higher education, global, last three years; overview for university leaders."),
        "B": ("approve_plan", ""), "C": ("assume", ""), "send": False,
    })
    # Cancel while the manager is running (a slow mock search keeps it busy).
    MOCK_PLAN.set(mock_slow)
    MockSearchRunner.calls = []
    c = registry.create("Research AI agents in vocational training")
    d.sessions.append(c)
    await d.drain(c.start())
    while c.state.status == "waiting" and c.state.pending_question is not None:
        p = c.state.pending_question
        kind = "approve_plan" if p.request.point == "B" else "assume"
        if p.request.point == "B":
            task = asyncio.ensure_future(d.drain(c.answer(c.state.research_id, p.question_id, kind, "")))
            for _ in range(200):
                await asyncio.sleep(0.05)
                if MockSearchRunner.calls and c._running:  # a (slow) search is in progress
                    break
            await asyncio.sleep(1)
            d.note(f"Cancel clicked while running (status={c.state.status}, manager running={c._running}, "
                   f"search agent calls started in this conversation={len(MockSearchRunner.calls)}, "
                   f"searches finished={len(c.state.outcomes)})")
            c.cancel()
            await task
            break
        await d.drain(c.answer(c.state.research_id, p.question_id, kind, ""))
    d.note(f"after cancel: status={c.state.status}")
    d.save()


RUNS = {"R1": run_r1, "R2": run_r2, "M1": run_m1, "M2": run_m2, "M3": run_m3}
CURRENT: dict = {}


async def main(names: list[str]) -> None:
    for name in names:
        CURRENT.pop("driver", None)
        try:
            await RUNS[name]()
        except BaseException as error:  # also Ctrl-C: whatever exists is saved and redacted before stopping
            driver = CURRENT.get("driver")
            print(traceback.format_exc(), flush=True)
            if driver is not None:
                driver.note("RUN ABORTED with an error:\n```\n" + traceback.format_exc() + "```")
                driver.save()  # exports and redacts whatever exists
            if not isinstance(error, Exception):
                raise


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or list(RUNS)))
