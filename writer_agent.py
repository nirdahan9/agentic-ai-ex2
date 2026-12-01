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
- Use only the findings and sources you were given. Cite sources only by their ID in square brackets,
  e.g. [S3] or [S3][S5]. Do not write any URL anywhere, and never invent a source or a citation ID.
- Keep findings (what the sources say) and conclusions (what you infer from the findings) clearly
  separate, both in the structured fields and as separate sections of the markdown report.
- Fill assumptions (what the report takes as given, including the user's stated assumptions in the
  focus notes), limitations (what the evidence does not cover, and how reliable it is) and
  information_gaps (questions the findings could not answer) in their structured fields. Do not write
  sections for assumptions, limitations, information gaps or sources in markdown_report: they are
  added from the structured fields and the saved sources.
- If sources disagree, present the disagreement and the uncertainty instead of choosing a side silently.
The final output should be in markdown format, and it should be lengthy and detailed. Aim
for 5-10 pages of content, at least 1000 words.
"""


class ReportData(BaseModel):
    short_summary: str = Field(description="A short 2-3 sentence summary of the findings.")
    findings: list[str] = Field(description="Key findings, each stating what the sources say and citing source IDs such as [S3].")
    conclusions: list[str] = Field(description="Conclusions drawn from the findings, kept separate from the findings themselves.")
    assumptions: list[str] = Field(description="Assumptions the report relies on, including assumptions the user asked to proceed on.")
    limitations: list[str] = Field(description="Limitations of the evidence and of the research.")
    information_gaps: list[str] = Field(description="Questions the findings could not answer.")
    markdown_report: str = Field(description="The final report")
    follow_up_questions: list[str] = Field(description="Suggested topics to research further")


writer_agent = Agent(name="Writer Agent", instructions=INSTRUCTIONS, model=MODEL_NAME, output_type=ReportData)
