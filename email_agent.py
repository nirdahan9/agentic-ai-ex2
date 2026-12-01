from agents import Agent
from markdown_it import MarkdownIt
from pydantic import BaseModel, Field
import os
from dotenv import load_dotenv
load_dotenv(override=True)

MODEL_NAME = os.getenv("DEFAULT_MODEL_NAME") or "gpt-5.4-mini"


class EmailDraft(BaseModel):
    """What the email agent prepares. The HTML part is rendered by code from text_body, so the content the
    user approves is exactly the content that is sent."""

    subject: str = Field(description="A short, descriptive subject line.")
    text_body: str = Field(description="The full email body in Markdown (headings, lists, bold), with the report's content.")


_MARKDOWN = MarkdownIt("commonmark", {"html": False})  # raw HTML in the text is escaped, not passed through


def render_html(text_body: str) -> str:
    """The HTML part of the email, derived deterministically from the approved text."""
    return f'<div style="font-family: Arial, sans-serif; line-height: 1.5; max-width: 820px">{_MARKDOWN.render(text_body)}</div>'


INSTRUCTIONS = """
You are provided with a detailed report. Turn it into a clean, well presented email: a subject line and a
body in Markdown (the HTML version is generated from your Markdown). Keep the content, the citation IDs
and the Sources section exactly as given: do not add, remove or change any source or URL.
"""

email_agent = Agent(name="Email Agent", instructions=INSTRUCTIONS, model=MODEL_NAME, output_type=EmailDraft)
