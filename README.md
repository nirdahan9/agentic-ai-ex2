# Deep Research with a manager agent and tools

Assignment 2, Agentic AI course.

**Submitted by:** Nir Dahan (ניר דהן), Liav Sarfati (ליאב צרפתי), Eden Malka (עדן מלכה)

This upgrades the Lab 4 Deep Research app. Lab 4 ran a fixed sequence: plan, then search, then write, then email. Here a **research manager agent** (OpenAI Agents SDK) decides, one tool call at a time, whether to:
- plan or revise the plan,
- search,
- ask the user,
- write the report,
- offer to send the report.

The app asks clarifying questions at three points: before the plan, on the plan, and during the research. At each point it **pauses and resumes the same research**, keeps every conversation separate, enforces run limits, and shows only sources that the web search actually returned.

| Document | Link |
|---|---|
| **Explanation document** (≤ 4 pages: architecture diagram, tool map, clarification points, pause and resume, effect on results) | [docs/EXPLANATION.pdf](docs/EXPLANATION.pdf), source in [docs/EXPLANATION.md](docs/EXPLANATION.md) |
| **Architecture diagram** | [docs/architecture.png](docs/architecture.png), source in [docs/architecture.svg](docs/architecture.svg) |
| **Acceptance scenarios** (six scenarios, with input, action, result and evidence) | [results/scenarios.md](results/scenarios.md) |
| **The two final reports** (real search) | [R1 general request](results/real/R1_general/report.md) · [R2 detailed request](results/real/R2_detailed/report.md) |
| **Effect of the clarifications** (run R1) | [results/analysis_R1.md](results/analysis_R1.md) |
| **Clarification transcripts and tool-call logs** | `transcript.md` and `tool_log.md` in every run folder under [results/](results/) |
| **Demo video script** | [docs/VIDEO_SCRIPT.md](docs/VIDEO_SCRIPT.md) |

## Setup and run

Requirements: **Python 3.12** and [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install
uv venv --python 3.12
uv pip install -r requirements.txt

# 2. Configure
cp .env.example .env        # set OPENAI_API_KEY; everything else is optional (see below)

# 3. Run the app
.venv/bin/python app.py     # open http://127.0.0.1:7860
```

**Using the app:**
1. Type a research request and click **New research**.
2. Answer the questions in the box under the report with **Submit answer**, or click **Proceed on assumptions**.
3. At the plan, click **Approve plan**, or type the changes you want and click **Submit answer**.
4. When the report is ready, the app shows the send offer under it. Click **Approve send** or **Reject send**. To send to a different address, type it in the **Recipient** box before you approve; the message still goes out from the configured sender.
5. **Cancel research** stops the research at any time.
6. The **Conversation** list switches between conversations. Each conversation is also saved to `logs/<research_id>.json`.

### Library versions (pinned in `requirements.txt`)

| Library | Version |
|---|---|
| openai-agents | 0.15.1 |
| openai | 2.34.0 |
| gradio | 6.14.0 |
| pydantic | 2.13.3 |
| python-dotenv | 1.2.2 |
| markdown-it-py | 4.3.0 (renders the HTML part of the email) |
| pytest, pytest-asyncio | 9.2.0, 1.5.0 (tests only) |

### Models

| Agent | Model | Setting |
|---|---|---|
| Research manager (decides every step) | `gpt-5.4` | `MANAGER_MODEL_NAME` |
| Planner, search (hosted `WebSearchTool`), writer, email (the Lab 4 agents) | `gpt-5.4-mini` | `DEFAULT_MODEL_NAME` |

The manager is a stronger model because it makes every orchestration decision. The lab agents keep the lab's default model.

### Environment variables (`.env`; names only in [.env.example](.env.example))

| Variable | Required | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | yes | All agents and the hosted web search |
| `MANAGER_MODEL_NAME`, `DEFAULT_MODEL_NAME` | no | Model overrides (defaults above) |
| `HOW_MANY_SEARCHES` | no | Maximum searches in one plan and in one search batch (default 5) |
| `MAX_SEARCHES`, `MAX_CLARIFICATION_ROUNDS`, `MAX_RETRIES`, `MAX_MANAGER_RUNS`, `MANAGER_MAX_TURNS`, `INNER_MAX_TURNS` | no | Run limits (see below) |
| `EMAIL_MODE` | no | `simulate` (default: the message is shown, nothing is sent) or `send` |
| `EMAIL_RECIPIENT` | no | Default recipient of the report (default: `EMAIL_ADDRESS`, i.e. yourself). The user can type another address in the UI before approving; the model never chooses the recipient |
| `EMAIL_ADDRESS`, `EMAIL_SMTP_SERVER`, `EMAIL_APP_PASSWORD` | only for `EMAIL_MODE=send` | SMTP sender (port 587, STARTTLS; Gmail needs an App Password) |
| `RESEARCH_LOG_DIR` | no | Where each conversation's JSON log is saved (default `logs`) |

### Run limits (per research; [run_limits.py](run_limits.py))

| Limit | Default | What happens when it is reached |
|---|---|---|
| `MAX_SEARCHES` (every query in a batch counts) | 15 | `search_web` refuses with "Run limit reached"; the manager writes from what it has or ends with an explanation |
| `MAX_CLARIFICATION_ROUNDS` (every waiting question counts, plan approval included) | 5 | `ask_user` refuses. If the plan is still unapproved, nothing can be searched or written, and the research ends with an explanation |
| `MAX_RETRIES` (re-running a failed or empty query, or a failed planner, writer or email call) | 3 | The retry is refused |
| `MAX_MANAGER_RUNS` (the first run plus every resume) | 10 | No further run. In its last run the manager may not ask a question |
| `MANAGER_MAX_TURNS` (model turns per manager run) | 15 | The run ends as failed, and the history is kept |
| `INNER_MAX_TURNS` (turns per planner, search, writer or email run) | 4 | That inner run fails and the manager is told |

How limits are applied:
- **Counters only grow.** They accumulate across pauses and resumes and are never reset.
- **A limit never approves a plan** in place of the user.
- **Every non-completed end is explained.** A failure, a cancellation, or a report whose run hit a limit shows *what was completed* and *what is missing*.

## Where things are

| Required part | File |
|---|---|
| Manager instructions and tool-use policy | [manager_agent.py](manager_agent.py): `INSTRUCTIONS`, `AskUserTurnGuard`, `stop_when_question_is_pending` |
| Tool definitions and contracts | [research_tools.py](research_tools.py): `plan_research`, `search_web`, `write_report`, `ask_user`, `send_report`. Contracts are in [contracts.py](contracts.py), plus `WebSearchPlan` in [planner_agent.py](planner_agent.py), `SearchOutcome`/`Source` in [search_agent.py](search_agent.py), `ReportData` in [writer_agent.py](writer_agent.py) and `EmailDraft` in [email_agent.py](email_agent.py) |
| State per conversation | [research_state.py](research_state.py) (`ResearchState`) and [research_manager.py](research_manager.py) (`ResearchSession`, `SessionRegistry`, pause and resume, failures, JSON log) |
| UI | [app.py](app.py) (Gradio; the Lab 4 look from [styles.py](styles.py)) |
| Run limits | [run_limits.py](run_limits.py) |
| Email (SMTP) | [messenger.py](messenger.py) |
| Acceptance scenarios driver and evidence export | [scenarios/run_scenarios.py](scenarios/run_scenarios.py), [scenarios/export.py](scenarios/export.py) |

## Tests and acceptance scenarios

```bash
.venv/bin/python -m pytest -q                       # 174 offline tests: scripted models, no API calls, no email
.venv/bin/python scenarios/run_scenarios.py R1 R2   # real runs (paid: real LLM calls and web search)
.venv/bin/python scenarios/run_scenarios.py M1 M2 M3   # real manager, labeled MOCK search results
```

The scenario driver writes to `results/real/` and `results/mock/`. Every file there starts with a REAL or MOCK banner. Configured email addresses are replaced by a placeholder. Email is always simulated in the driver.

## Known limitations

- **Source attribution is per search, not per claim.** Each search returns one summary that can mix several pages, but only the pages the search tool cited become sources. A sentence can therefore be cited to a source that does not contain it.
  - What is verified in code: every URL and every source ID in the report and the email came from the search.
- **Plan scope is checked by topic name.** A search is checked against the approved topics by its topic label, not by its meaning.
- **Repeated questions are caught only when the wording is identical**, after normalization. The same applies to retries of a failed query. Reworded repeats rely on the manager's instructions.
- **The inner-agent limit is per run.** Each inner run is capped by `INNER_MAX_TURNS`. The number of inner runs is bounded indirectly by the search, retry and manager limits, and `usage.inner_agent_runs` is reported, not capped.
- **No authentication.** This is a local, single-user demo: every browser tab of the same server sees all of its conversations. State lives in memory for the server run (logs are saved as JSON, but a conversation cannot be resumed after a restart; the assignment does not require that).
- **A reply can hit a question that just changed.** The page refreshes once a second, and replies carry the IDs of the question and plan version on screen.
  - An approval of a plan version that changed in the meantime is refused.
  - A reply sent in the second before a refresh can still go to the question that was on screen.
- **A failed SMTP send is recorded but not retried.** There is one send offer per report version.
- **Status while a send offer waits.** While a send offer waits, a finished research shows WAITING. Cancelling it records the send as cancelled and keeps the research COMPLETED.
- **Scheme-less domains are not detected.** A bare domain like `example.org/page`, which is not rendered as a link, is not caught. Every `http(s)://`, `www.` or `mailto:` token and every rendered link must exactly match a received URL.
- **Token counters can undercount** an inner run that was cancelled mid-flight or failed with a non-SDK error.
- **Options are shown as text.** The user can always answer freely.
