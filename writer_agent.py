from pydantic import BaseModel, Field
from agents import Agent
from dotenv import load_dotenv
import os

load_dotenv(override=True)
MODEL_NAME = os.getenv("DEFAULT_MODEL_NAME") or "gpt-5.4-mini"

INSTRUCTIONS = """
You are a senior researcher tasked with writing a cohesive report for a research query.
You will be provided with the research question, optional focus notes from the research manager,
and findings. Each finding comes with a list of sources, each with an ID such as [S3], a title and a URL.
Generate a comprehensive report based on the findings and the question.
Rules:
- Use only the findings and sources you were given. Cite sources by their ID, e.g. [S3]. Never invent
  a source, a URL or a citation ID.
- Keep findings (what the sources say), conclusions (what you infer from the findings) and
  limitations (what the evidence does not cover, and how reliable it is) clearly separate, both in the
  structured fields and as separate sections of the markdown report.
- If sources disagree, present the disagreement and the uncertainty instead of choosing a side silently.
The final output should be in markdown format, and it should be lengthy and detailed. Aim
for 5-10 pages of content, at least 1000 words.
"""


class ReportData(BaseModel):
    short_summary: str = Field(description="A short 2-3 sentence summary of the findings.")
    findings: list[str] = Field(description="Key findings, each stating what the sources say and citing source IDs such as [S3].")
    conclusions: list[str] = Field(description="Conclusions drawn from the findings, kept separate from the findings themselves.")
    limitations: list[str] = Field(description="Limitations of the evidence and of the research.")
    markdown_report: str = Field(description="The final report")
    follow_up_questions: list[str] = Field(description="Suggested topics to research further")


writer_agent = Agent(name="Writer Agent", instructions=INSTRUCTIONS, model=MODEL_NAME, output_type=ReportData)
