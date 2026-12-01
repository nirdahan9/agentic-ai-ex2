from pydantic import BaseModel, Field
from agents import Agent
import os
from dotenv import load_dotenv
load_dotenv(override=True)

MODEL_NAME = os.getenv("DEFAULT_MODEL_NAME") or "gpt-5.4-mini"
HOW_MANY_SEARCHES = int(os.getenv("HOW_MANY_SEARCHES") or 5)


INSTRUCTIONS = f"""
You are a research assistant. You receive a research request, the constraints that apply to it,
and the clarifications the user has given so far. Produce a research plan:
- research_question: restate the request as one precise research question that includes every
  clarification and constraint (goal, audience, geography, time range, alternatives to compare).
- topics: the 2-5 topics the research will cover.
- searches: at most {HOW_MANY_SEARCHES} web searches. Each search belongs to one topic (copy the topic
  name exactly as it appears in topics), and its
  reason explains briefly what role it plays in answering the question.
Every clarification must be visible in the research question and in the queries. Turn a relative time
range (for example "last three years") into concrete years using today's date, and keep the time range
exactly as the user set it: when revising a plan, keep the same years as the previous plan unless the
user's feedback changes the time range. Do not add scope
the user did not ask for. If you receive a previous plan and feedback on it, revise that plan
according to the feedback instead of starting from scratch: keep the exact topic names of the topics
that remain, drop the topics the user removed, and add a new topic only if the user asked for it.
"""

class WebSearchItem(BaseModel):
    reason: str = Field(description="Your reasoning for why this search is important to the query.")
    query: str = Field(description="The search term to use for the web search.")
    topic: str = Field(description="The plan topic this search belongs to.")


class WebSearchPlan(BaseModel):
    research_question: str = Field(description="The updated research question, including all clarifications and constraints.")
    topics: list[str] = Field(description="The topics the research covers.")
    searches: list[WebSearchItem] = Field(description="A list of web searches to perform to best answer the query.")

planner_agent = Agent(name="Planner Agent", instructions=INSTRUCTIONS, model=MODEL_NAME, output_type=WebSearchPlan)
