# Demo video script (≤ 5 minutes)

One recording of a real research in the Gradio UI.
- Search time (about 1–3 minutes) is cut in editing.
- The video shows the three things the assignment asks for:
  - a **plan change after an answer**;
  - the research **continuing from the same point**;
  - **send approval in simulation mode**.

## Before recording

- `.env` has no `EMAIL_MODE=send`. The default is simulation, so nothing is sent.
- Restart the server with `.venv/bin/python app.py`, then open `http://127.0.0.1:7860` in a clean browser window at 110–125% zoom.
- Record with macOS **Cmd+Shift+5**, then *Record selected portion*, with the microphone on.
- Cost: one real research, about $0.50.

## Scenes

| Time | Scene | Do | Show / say |
|---|---|---|---|
| 0:00–0:25 | Opening | — | What changed from Lab 4: a manager agent chooses each step (plan, search, ask, write, offer to send) instead of a fixed sequence. |
| 0:25–0:50 | General request, point A | Type `Research AI agents in education`, click **New research** | Status WORKING → WAITING. Point A asks for missing details. No search has run. |
| 0:50–1:20 | Answer, plan v1 at point B | Paste `Both schools and universities. Goal: a survey of how AI agents are used, for education leaders. Global scope, last three years.` and click **Submit answer** | "Plan version 1" reflects the answers: schools and universities, global, three years. Nothing can be searched before approval. |
| 1:20–2:05 | **Plan change after an answer** | Paste `Focus on higher education and measurable outcomes.` and click **Submit answer**, then open **Tool-call log** | "Plan version 2": schools are dropped and a measurable-outcomes topic is added. The log shows ask_user / plan_research only, with no `search_web`, and the counter shows searches 0/15. |
| 2:05–2:25 | **Continue from the same point** | Leave the box empty and click **Approve plan** | The research ID is the same as before. The same manager continues with its history, and only now does it search, on the approved queries. *(Cut the wait.)* If it asks at point C, paste `Go deeper into teaching and tutoring applications with measurable learning outcomes; leave out administrative service chatbots.` |
| 2:25–3:20 | Report and sources | Scroll through the report | The report covers higher education only and has a measurable-outcomes section. It cites by ID ([S3]) and ends with Assumptions, Limitations, Information gaps, and a Sources list (ID, title, received URL, query) built by code. |
| 3:20–4:05 | **Send in simulation** | Click **Approve send** | The send offer shows channel (SIMULATION), recipient, subject and final content before anything happens. The result is "approved, simulated" and status COMPLETED. Approving a send is a separate action from answering a question. |
| 4:05–4:40 | Tool-call log and saved state | Scroll the **Tool-call log** | The path the manager chose, with a rationale per step. The counters and their limits are shown, and the conversation is saved as JSON with its full history. |
| 4:40–5:00 | Closing | — | Summary, and where the evidence is: `results/`. |

## After recording

1. Trim the waits in QuickTime (**Edit → Trim**) or in iMovie. The final length must be 5:00 or less.
2. Make sure no API key or `.env` content appears. The recipient line shows the configured address; set `EMAIL_RECIPIENT` before recording if you don't want your own address shown.
3. Upload the video (for example YouTube *Unlisted* or Google Drive) and add the link to the README.
