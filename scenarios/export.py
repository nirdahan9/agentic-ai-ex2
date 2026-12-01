"""Turn a saved conversation log (logs/<research_id>.json) into readable evidence files.

Usage: .venv/bin/python scenarios/export.py <log.json> <out_dir> [--mock]
Writes report.md, transcript.md and tool_log.md next to the JSON. With --mock every file starts with a
MOCK banner, so evidence from mock search can never be mistaken for a real run.
"""

import json
import re
import sys
from pathlib import Path

MOCK_BANNER = ("> **MOCK SEARCH.** The manager agent and the planner/writer agents are real LLM calls, but the web "
               "search results in this run are mock data (titles start with [MOCK], URLs are mock.example). "
               "This is not evidence of real research quality.\n\n")
REAL_BANNER = "> **REAL RUN.** Real LLM calls and real web search (OpenAI hosted WebSearchTool).\n\n"


def _banner(mock: bool) -> str:
    return MOCK_BANNER if mock else REAL_BANNER


def transcript(log: dict, mock: bool) -> str:
    lines = [_banner(mock), f"# Clarification transcript — research `{log['research_id']}`", "",
             f"- Conversation: `{log['conversation_id']}`", f"- Final status: **{log['status']}**"
             + (f" ({log['failure_reason']})" if log.get("failure_reason") else ""),
             f"- Original request: {log['original_request']}", f"- Updated request: {log['updated_request']}", ""]
    for n, c in enumerate(log["clarifications"], start=1):
        lines += [f"## Round {n}: point {c['point']} (question `{c['question_id']}`"
                  + (f", plan version {c['plan_version']}" if c.get("plan_version") else "") + ")", ""]
        if c.get("context"):
            lines += ["**Context shown to the user:**", "", *[f"> {line}" for line in c["context"].splitlines()], ""]
        lines += ["**Questions:**", *[f"{i}. {q}" for i, q in enumerate(c["questions"], start=1)], ""]
        reply = {"answer": f"Answer: {c['answer']}", "approve_plan": f"Clicked **Approve plan** (version {c.get('plan_version')})",
                 "assume": "Clicked **Proceed on assumptions**" + (f": {c['answer']}" if c["answer"] else ""),
                 "cancel": "Clicked **Cancel**"}[c["kind"]]
        lines += [f"**User reply:** {reply}", ""]
    if log.get("pending_question"):
        p = log["pending_question"]
        lines += ["## Still waiting", "", *[f"- {q['text']}" for q in p["request"]["questions"]], ""]
    for s in log.get("sends", []):
        lines += [f"## Send decision for message `{s['send_id']}`", "",
                  f"- Channel: {s['channel']}", f"- Recipient: {s['recipient']}", f"- Subject: {s['subject']}",
                  f"- Decision: **{s['decision']}**, result: **{s['result']}**" + (f" ({s['error']})" if s.get("error") else ""), ""]
    return "\n".join(lines)


def tool_log(log: dict, mock: bool) -> str:
    u, lim = log["usage"], log["limits"]
    lines = [_banner(mock), f"# Tool-call log — research `{log['research_id']}`", "",
             f"Final status: **{log['status']}**" + (f" — {log['failure_reason']}" if log.get("failure_reason") else ""), "",
             f"Usage: searches {u['searches']}/{lim['max_searches']}, clarification rounds {u['clarification_rounds']}/{lim['max_clarification_rounds']}, "
             f"retries {u['retries']}/{lim['max_retries']}, manager runs {u['manager_runs']}/{lim['max_manager_runs']}, "
             f"inner agent runs {u['inner_agent_runs']}, tokens in/out {u['input_tokens']}/{u['output_tokens']}", "",
             "| # | Action | Status | Rationale (manager) | Input | Output summary |", "|---|---|---|---|---|---|"]
    for d in log["decisions"]:
        cells = [str(d["step"]), d["action"], d["status"], d["rationale"], d["input_summary"], d["output_summary"]]
        lines.append("| " + " | ".join(c.replace("|", "\\|").replace("\n", " ") for c in cells) + " |")
    lines += ["", "## Search outcomes", "", "| Query | Topic | Status | Sources |", "|---|---|---|---|"]
    for o in log["outcomes"]:
        sources = ", ".join(f"{s['source_id']}" for s in o["sources"]) or "—"
        status = o["status"] + (f" ({o['error']})" if o.get("error") else "")
        cells = [o["query"], o["topic"], status, sources]
        lines.append("| " + " | ".join(c.replace("|", "\\|").replace("\n", " ") for c in cells) + " |")
    return "\n".join(lines)


def report(log: dict, mock: bool) -> str:
    if not log.get("report"):
        return _banner(mock) + f"# No report\n\nThe research ended as **{log['status']}** without a report."
    return _banner(mock) + log["report"]["markdown_report"]


def export(log_path: Path, out_dir: Path, mock: bool) -> None:
    log = json.loads(log_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "transcript.md").write_text(transcript(log, mock), encoding="utf-8")
    (out_dir / "tool_log.md").write_text(tool_log(log, mock), encoding="utf-8")
    (out_dir / "report.md").write_text(report(log, mock), encoding="utf-8")


_ANY_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_TEST_DOMAIN = re.compile(r"@(?:[A-Za-z0-9-]+\.)*example(?:\.(?:com|org|net))?$", re.IGNORECASE)


def redact_tree(folder: Path) -> int:
    """Replace the configured email addresses (sender/recipient from .env) with a placeholder in every
    evidence file, so personal data never reaches the repository. Returns the number of files changed."""
    import os
    from dotenv import dotenv_values

    env = {**dotenv_values(Path(__file__).resolve().parents[1] / ".env"), **os.environ}
    secrets = {v.strip() for k, v in env.items() if k in ("EMAIL_ADDRESS", "EMAIL_RECIPIENT") and v and v.strip()}
    pattern = re.compile("|".join(re.escape(v) for v in sorted(secrets, key=len, reverse=True)), re.IGNORECASE) if secrets else None
    changed = 0
    for path in folder.rglob("*"):
        if path.suffix not in (".json", ".md") or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        new = pattern.sub("<configured-email-address>", text) if pattern else text
        # Any other real address (e.g. a recipient typed in the UI) is personal data too; test domains stay.
        new = _ANY_EMAIL.sub(lambda m: m.group(0) if _TEST_DOMAIN.search(m.group(0)) else "<email-address>", new)
        if new != text:
            path.write_text(new, encoding="utf-8")
            changed += 1
    return changed


if __name__ == "__main__":
    out = Path(sys.argv[2])
    export(Path(sys.argv[1]), out, "--mock" in sys.argv)
    redact_tree(out)  # never leave a configured email address in exported files
