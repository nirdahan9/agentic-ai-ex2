# Deep Research with a manager agent and tools

Assignment 2, Agentic AI course.

**Submitted by:** Nir Dahan (ניר דהן), Liav Sarfati (ליאב צרפתי), Eden Malka (עדן מלכה)

> Work in progress (sections 1–4 implemented; the full README, run limits and documentation come with section 6). The base is the Lab 4 Deep Research app. A research manager agent (`manager_agent.py`) chooses between five tools (`research_tools.py`: `plan_research`, `search_web`, `write_report`, `ask_user`, `send_report`), each running at most one lab agent, instead of the fixed plan → search → write → email sequence. Email sending is simulated by default (`EMAIL_MODE=simulate`); see `.env.example`.

## Setup and run

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). Versions are pinned in `requirements.txt`.

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
cp .env.example .env    # then fill in OPENAI_API_KEY (and the EMAIL_* values for email sending)
.venv/bin/python app.py
.venv/bin/python -m pytest -q   # offline tests, no API calls
```
