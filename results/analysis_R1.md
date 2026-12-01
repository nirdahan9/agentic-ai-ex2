# Effect of the clarifying questions — run R1 (real search)

Run: [`results/real/R1_general/`](real/R1_general/) — research `fdc209b24dc6`, status **completed**. Real manager (`gpt-5.4`), real planner, search and writer (`gpt-5.4-mini`), real web search.

Usage:
- 4 manager runs
- 3 clarification rounds
- 4 searches
- 8 sources, all cited
- about 87K input and 11K output tokens

## 1. Original request, user answers and the updated request

| | Text |
|---|---|
| **Original request** | Research AI agents in education |
| **Point A — questions** | What is your goal for this research? · Which education segment should I focus on? · What geographic scope do you want? |
| **Point A — answer** | Both schools and universities. Goal: a survey of how AI agents are used, for education leaders. Global scope, last three years. |
| **Point B (plan v1) — question** | Which parts of this plan should I keep or narrow before I start searching? |
| **Point B — answer (plan change)** | Focus on higher education and measurable outcomes. |
| **Point B (plan v2)** | Approved with the **Approve plan** button. |
| **Updated request (final)** | Research AI agents in higher education globally over the last three years, with the goal of providing education leaders a survey of how AI agents are used, emphasizing measurable outcomes. |

The full transcript, including the plan shown at each point B, is in [transcript.md](real/R1_general/transcript.md).

## 2. Queries before and after the plan was refined at point B

The v1 queries were never run, because no search happens before approval. The v2 queries are exactly the ones that were searched (tool log step 6).

| | Plan v1 (after point A, not approved) | Plan v2 (after the point-B change, approved and searched) |
|---|---|---|
| Research question | What are the main ways AI agents have been used in education globally **across both schools and universities** over the last three years (2024-2026), as a survey for education leaders? | What are the main ways AI agents have been used **in higher education** globally over the last three years (2024-2026), **and what measurable outcomes have been reported**, for a survey intended for education leaders? |
| Topics | Use cases and deployments of AI agents in schools · Use cases and deployments of AI agents in universities · Impacts, outcomes, and concerns for education leaders · Global adoption patterns and examples | Use cases and deployments of AI agents in higher education · **Measurable outcomes, impacts, and evaluation evidence** · Global adoption patterns and examples · Governance, risks, and implementation issues for education leaders |
| Queries | 1. `2024 2025 2026 AI agents in schools education use cases global examples` <br> 2. `2024 2025 2026 AI agents in universities higher education use cases global examples` <br> 3. `2024 2025 2026 AI agents in education benefits risks outcomes governance privacy leaders` <br> 4. `2024 2025 2026 global adoption AI agents education schools universities international examples` | 1. `2024 2025 2026 AI agents in higher education use cases global examples university student support advising operations` <br> 2. `2024 2025 2026 measurable outcomes AI agents higher education study pilot university retention learning gains workload satisfaction` <br> 3. `2024 2025 2026 global AI agents higher education university examples international adoption` <br> 4. `2024 2025 2026 AI agents higher education governance privacy ethics implementation leaders university` |

How the answers changed the plan:
- **Point A.** v1 has separate topics and queries for schools and for universities. Every v1 query uses the three-year window (2024–2026 at the run date, December 2026), three of the four ask for global examples, and query 3 targets the leaders' concerns (governance, privacy, risks).
- **Point B.** The schools topic and query are dropped, and every query now targets higher education. A new topic and query target measurable outcomes (query 2 names retention, learning gains, workload and satisfaction). The time window stays 2024–2026: the planner now keeps the user's range across revisions.

## 3. Two content decisions in the final report that come from the user's answers

1. **The report covers higher education only.** This follows the point-B answer "Focus on higher education".
   - The report is titled *AI Agents in Higher Education, 2024–2026: Main Uses and Reported Outcomes*, and it never mentions schools or K-12.
   - All 8 sources concern universities or higher-education bodies: Michigan, Chiang Mai, SNHU, Brown/Annenberg, FGCU, WCET, EDUCAUSE and OECD.
   - Plan v1 would have spent half of its searches on schools.
2. **A dedicated, structured section on measurable outcomes.** This follows "measurable outcomes".
   - Section *2. What measurable outcomes have been reported?* splits the evidence into four kinds: productivity and staff efficiency, service responsiveness and engagement volume, learning outcomes, and persistence and retention.
   - It separates perceived results (survey percentages, interaction counts) from experimental ones. One example is the quasi-experimental pilot on learning gains [S4].
   - It flags that learning results are mixed.
   - The point-A answer, "for education leaders", also shapes the report: section *4. Governance and implementation implications for leaders* is built on governance sources [S5][S6].

## 4. Relevance, coverage and source quality

**Relevance — high.**
- All 4 searches succeeded, and every one of the 9 findings in the report cites a saved source.
- Every source concerns AI in higher education, and none concerns K-12, which the user dropped.

**Coverage — partial, and the report says so.**
- Each of the 4 approved topics got one search and two sources. The manager judged this enough, so it did not ask at point C and did not search again.
- Geographic spread: mostly US institutions, plus Chiang Mai University in Thailand and the OECD.
- Measurable outcomes rest on two research sources (S3, S4). Most other sources describe deployments and governance.

**Source quality — mixed.**

| Tier | Sources |
|---|---|
| Research publications | S3 *Sustaining AI-Enabled Student Support: A Four-Year Implementation…* (Brown/Annenberg) · S4 *AI-affordance alignment drives authentic learning gains…* (FGCU scholarly output) |
| International and sector bodies | S5 WCET report · S6 EDUCAUSE *AI Ethical Guidelines* · S7 *OECD Digital Education Outlook 2026* |
| Institutional news and vendor press (weakest) | S1 Michigan Ross news on a Google partnership · S2 AWS press release on Chiang Mai University · S8 SNHU newsroom |

**Weakness found — attribution is per search, not per claim.**
- Each search returns one summary that can mix several pages, but only the pages the search tool cited become sources.
- The writer therefore cites the whole summary to those 1–2 sources. Some specific claims are cited to a source whose title does not obviously contain them:
  - the Virginia Tech ChatGPT Edu survey figures and the Georgia State pilot appear under [S3], the Brown/Annenberg four-year study;
  - UCLA's BruinChat appears under [S7], the OECD outlook.
- **What is guaranteed:** every URL in the report was returned by the search, and every cited ID is a saved source. Both are checked in code.
- **What is not guaranteed:** that each sentence's claim appears on the page it cites. This was not verified, and it is a limitation of using search summaries as findings.

**Effect of the time-window fix.**
- An earlier run of R1 (before the fix; not kept in `results/`, since a rerun replaces the run's folder) narrowed "last three years" to 2023–2025 in the revised plan.
- In this run both v1 and v2 use 2024–2026, and the report states the window as an assumption.
