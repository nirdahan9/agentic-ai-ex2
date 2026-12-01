# Deep Research with a manager agent and tools

Assignment 2, Agentic AI course.

**Submitted by:** Nir Dahan (ניר דהן), Liav Sarfati (ליאב צרפתי), Eden Malka (עדן מלכה)

> Work in progress. This commit is the unchanged Lab 4 Deep Research app (`research_manager.py`, `app.py`, `planner_agent.py`, `search_agent.py`, `writer_agent.py`, `email_agent.py`, `messenger.py`, `styles.py`), which is the starting point the assignment builds on.

## Setup and run

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). Versions are pinned in `requirements.txt`.

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
cp .env.example .env    # then fill in OPENAI_API_KEY (and the EMAIL_* values for email sending)
uv run python app.py
```
