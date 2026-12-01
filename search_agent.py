from typing import Literal

from agents import Agent, WebSearchTool, ModelSettings
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import os

load_dotenv(override=True)
MODEL_NAME = os.getenv("DEFAULT_MODEL_NAME") or "gpt-5.4-mini"

INSTRUCTIONS = """
You are a research assistant. Given a search term, you search the web for that term and
produce a concise summary of the results. The summary must 2-3 paragraphs and less than 300 words.
Capture the main points and be succinct. Cite the web pages you used. Reply only with the summary.
"""

settings = ModelSettings(tool_choice="required")
tools = [WebSearchTool()]

search_agent = Agent(name="Search Agent", instructions=INSTRUCTIONS, tools=tools, model=MODEL_NAME, model_settings=settings)


class Source(BaseModel):
    """A web page that the search tool actually returned (taken from its URL citations, never written by a model)."""

    source_id: str = Field(description="Stable ID of the source within the research, e.g. S3.")
    title: str = Field(description="Page title as returned by the search tool.")
    url: str = Field(description="URL as returned by the search tool.")
    query: str = Field(description="The search query this source came from.")


class SearchOutcome(BaseModel):
    """Result of one search in a batch."""

    query: str
    topic: str
    status: Literal["success", "empty", "failed"] = Field(
        description="success: a summary with at least one source; empty: no summary or no sources; failed: the search raised an error."
    )
    summary: str = Field(description="The search agent's summary, empty if the search failed.")
    sources: list[Source] = Field(description="Sources actually returned for this query.")
    error: str | None = Field(default=None, description="Error message when status is failed.")
