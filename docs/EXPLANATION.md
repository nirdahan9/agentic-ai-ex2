# Deep Research with a manager agent — explanation

Assignment 2, Agentic AI course · Nir Dahan, Liav Sarfati, Eden Malka · Code: `README.md`; evidence: `results/`

## 1. Architecture

Lab 4 ran a fixed sequence in `ResearchManager.run`: plan → search → write → email. That sequence is gone. A **research manager agent** (`gpt-5.4`, OpenAI Agents SDK) now receives the request, the user's clarifications and every tool result, and chooses the next tool and its parameters. The manager runs **one tool call per turn**, and **every tool result returns to it**. It can revise the plan, search again with a focused batch, ask the user, or write.

The infrastructure code does not decide the order of the research. It only does the following:
- runs the SDK;
- keeps one `ResearchSession` per conversation;
- validates input and replies;
- saves state;
- enforces the approval gate and the run limits;
- turns failures into explained end states.

The diagram is on the last page. The state of a research (`ResearchState`) is passed to the SDK as the run context, so the model never sees it directly. Everything the manager needs reaches it as conversation history, its input, or a tool result.

## 2. Tool map

Each research tool is a `function_tool` that runs **one** Lab 4 agent for a defined task (`ask_user` runs none). Every tool takes a required `rationale`, a short operational reason. Each call is logged as *action + rationale + input + output summary + status*, which is the tool-call log in `results/*/tool_log.md`.

| Tool | Runs | Input | Output contract | Enforced in code |
|---|---|---|---|---|
| `plan_research` | Planner agent | updated request, constraints, clarifications, plan feedback | `PlanResult`: `WebSearchPlan` (research question, topics, queries each with topic and reason) + `plan_version` + approved? | Every call creates a new version. Approval carries over only when the research question is unchanged and every topic was already approved. Searches must use the plan's topic names. |
| `search_web` | Search agent per query, run in parallel inside the batch (hosted `WebSearchTool`) | a batch of queries chosen by the manager | `SearchBatchResult`: per query `success` / `empty` / `failed`, summary, and sources (ID, title, URL, query) | Runs only on the approved plan version and its topics. Sources come only from the URL citations the search returned. Counts against the search and retry limits. |
| `write_report` | Writer agent | updated research question, focus notes | `ReportData`: findings, conclusions, assumptions, limitations, information gaps, markdown | Gets only in-scope findings with their source IDs. The code rejects any unknown source ID, any URL that was not received, and a report with no citations. The code then adds the Assumptions, Limitations, Information gaps and Sources sections. |
| `ask_user` | — | point A/B/C, short context, 1–3 questions | `PendingQuestion` (question ID assigned by code; for point B, the plan and its version) | Stops the run. Per-point rules apply. No repeated questions. Each question counts as a clarification round. |
| `send_report` | Email agent | — (the current report) | `PendingSend`: channel, recipient (default from `.env`; the user may type another before approving; never chosen by the model), subject, content | Stops the run. Nothing is sent until the user clicks **Approve send**. The HTML is rendered by code from the approved text. Simulation is the default. |

`WebSearchPlan` and `ReportData` keep the Lab 4 fields and are extended. All tool outputs are Pydantic models returned as JSON. When code refuses a call, it returns a typed `ToolRefusal`, so the manager reads why and can choose another action.

## 3. Clarification points

The manager's instructions define when to ask, what counts as sufficient information, how to use answers, when to search again and when to finish. The code enforces the rules that must not depend on the model:

| Point | When the manager asks | What the code guarantees |
|---|---|---|
| **A** — before the plan | Details that change the search are missing (goal, audience, geography, time range, alternatives) | Allowed only before a plan exists. 1–3 questions. A question already answered is refused. |
| **B** — plan review | Always before the first search, and again after a substantial scope change | The plan shown is rendered from the state and tied to its version. Only the **Approve plan** button approves it. Free text is a change request, and "proceed on assumptions" never approves. `search_web` and `write_report` refuse an unapproved version. |
| **C** — during the research | Only when the findings show ambiguity, a needed choice of direction, or a gap the user can close; never for a factual contradiction | Allowed only after successful findings. The answer comes back to the same manager, which searches again, re-plans or writes. The report uses only findings inside the approved scope. |

Conversation rules:
- **Answering.** Free-text answers are always possible, with options when they help, and at most 3 questions per round. An empty answer is rejected.
- **Assumptions.** "Proceed on assumptions" makes the manager state its assumptions. They appear in the report's Assumptions section.
- **Cancel.** Cancel is available at any time.

## 4. Pause and resume

**Pausing.**
- `ask_user` and `send_report` end the manager run through a custom `tool_use_behavior`. The run stops only when the tool really created a pending item; a refused call goes back to the manager.
- The SDK runs all tool calls of a turn before the stop is evaluated. To stop a search that the model emits together with `ask_user`, an `on_llm_end` hook (`AskUserTurnGuard`) marks the other calls in that turn as blocked **before any tool runs**.
- While anything is pending, every research tool refuses to run.

**Resuming.**
- A reply is accepted only if its research ID and question ID match the pending question, and for an approval, the plan version that was shown.
- The reply is recorded as a `Clarification`. The **same manager** then continues: its saved history (`to_input_list()`) is passed back to it, followed by a message that carries the reply.
- Findings are never discarded, and the original sequence is never restarted.

**Conversations and double runs.**
- A `SessionRegistry` keeps every conversation of the server run separate.
- A per-conversation guard refuses a second run, so a repeated click is refused.
- Runs are server-side tasks, and the UI shows whichever conversation is selected.

**Saved per conversation.** Each conversation is saved to `logs/<research_id>.json`:
- the conversation ID and research ID;
- the original and the updated request;
- the clarifications and their answers;
- the plan, its version and its approval;
- the findings and the sources;
- the pending question or pending send;
- the report and the send records;
- the usage counters and the decision log;
- the full manager history.

**Distinct states.** WORKING, WAITING, COMPLETED, CANCELLED, FAILED.

**Limits and failures.**
- Defaults: 15 searches, 5 clarification rounds (plan approval included), 3 retries, 10 manager runs, 15 manager turns per run, 4 turns per inner agent.
- Counters accumulate across pauses and are never reset, and a limit never approves a plan.
- `MaxTurnsExceeded`, API errors, exhausted limits, an interrupted run, or a report older than the latest answer or finding all end as **failed**, with a summary of what was completed and what is missing.

## 5. Effect of the clarifications on the results

Two full runs with real search (`results/real/`):

| | R1 — general request | R2 — detailed request |
|---|---|---|
| Request | "Research AI agents in education" | STEM AI tutoring, 2023–2026, randomized or quasi-experimental studies only, provost audience |
| Path chosen by the manager | A → plan v1 → B (change) → plan v2 → B (approve) → search → report | plan → B (approve) → search ×3 → report |
| Clarification rounds | 3 | 1 |
| Result | 8 sources, all cited | 12 sources, 10 cited |

**R1: what the answers changed.**
- Point A answer ("both schools and universities, a survey for education leaders, global, last three years"): plan v1 has separate topics and queries for schools and for universities, all within 2024–2026.
- Point B change ("focus on higher education and measurable outcomes"): plan v2 drops the schools topic, adds *Measurable outcomes, impacts, and evaluation evidence*, and targets every query at higher education. For example: `2024 2025 2026 measurable outcomes AI agents higher education study pilot university retention learning gains workload satisfaction`. Only the v2 queries were ever searched.

**Two content decisions in the R1 report come from these answers:**
1. The report covers **higher education only**: the title, all 8 sources, and no mention of schools.
2. A **structured section on measurable outcomes** separates productivity and service metrics from learning and retention evidence, and marks learning results as mixed. A section on leadership implications follows from the point-A audience.

**Relevance, coverage and source quality.**
- **Relevance is high.** All searches succeeded, and every finding cites a saved source.
- **Coverage is partial.** There is one search per approved topic, the sources are mostly from the US, and only two research sources (S3, S4) measure outcomes.
- **Source quality is mixed.** There are research publications, sector and international bodies (WCET, EDUCAUSE, OECD), and institutional or vendor news, and the report states this mix in its limitations.
- **Limitation:** citations are attached per search summary, not per claim. Every URL and source ID is verified in code, but whether each sentence appears on the page it cites is not.

The full analysis is in `results/analysis_R1.md`, and the six acceptance scenarios are in `results/scenarios.md`. R1, R2 and M1 show different paths chosen by the same code. In M1 (mock search) the manager asked at point C, and the answer redirected the next search.
