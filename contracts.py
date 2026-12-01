"""Contracts for clarification requests (the ask_user tool) and the decision log."""

from typing import Literal

from pydantic import BaseModel, Field


class ClarificationQuestion(BaseModel):
    text: str = Field(description="One short, focused question about a detail that changes the research.")
    options: list[str] = Field(
        description="Suggested answers the user can pick from. Use an empty list for a free-text-only question. The user can always answer in free text."
    )


class ClarificationRequest(BaseModel):
    point: Literal["A", "B", "C"] = Field(
        description="A: before the plan is formed; B: plan review before the first search (or after a substantial scope change); C: after initial findings, before the final report."
    )
    context: str = Field(description="Short context shown to the user above the questions (for B: the plan; for C: a short summary of the findings).")
    questions: list[ClarificationQuestion] = Field(min_length=1, max_length=3, description="One to three focused questions.")


class PendingQuestion(BaseModel):
    """What the UI receives when the manager calls ask_user. The question ID is assigned by code."""

    research_id: str
    question_id: str
    request: ClarificationRequest
    plan_version: int | None = Field(default=None, description="For point B: the plan version the user is asked to approve.")


AnswerKind = Literal["answer", "approve_plan", "assume", "cancel"]


class Clarification(BaseModel):
    """One answered clarification round, saved in the research state."""

    question_id: str
    point: Literal["A", "B", "C"]
    questions: list[str]
    kind: AnswerKind = Field(description="answer: free text or a chosen option; approve_plan: the user clicked approve for plan_version; assume: proceed on explicit assumptions; cancel: stop the research.")
    answer: str
    plan_version: int | None = None
    context: str = Field(default="", description="The context shown with the questions (for point B, the plan), kept for the transcript.")


class DecisionRecord(BaseModel):
    """One manager decision: the chosen action, its short operational rationale and what came back."""

    step: int
    action: str = Field(description="The tool the manager chose.")
    rationale: str = Field(description="The manager's short operational rationale for this action.")
    input_summary: str
    output_summary: str
    status: Literal["ok", "failed", "blocked"]


class UsageCounters(BaseModel):
    """Usage of one research. Counters only grow; they accumulate across pauses and resumes."""

    searches: int = 0
    clarification_rounds: int = 0
    retries: int = 0
    manager_runs: int = 0
    inner_agent_runs: int = 0
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add_tokens(self, usage) -> None:
        """Add an SDK Usage object (or anything with the same attributes); missing values count as 0."""
        if usage is None:
            return
        self.requests += getattr(usage, "requests", 0) or 0
        self.input_tokens += getattr(usage, "input_tokens", 0) or 0
        self.output_tokens += getattr(usage, "output_tokens", 0) or 0


class PendingSend(BaseModel):
    """A prepared message waiting for the user's approval. Nothing is sent before the user approves."""

    research_id: str
    send_id: str
    report_version: int
    channel: str = Field(description="How the message would be delivered, e.g. email via SMTP or simulation.")
    mode: Literal["send", "simulate"]
    recipient: str
    recipient_configured: bool = Field(default=True, description="False when no recipient is set in .env (in practice only in simulation; send mode requires a configured sender).")
    subject: str
    text_body: str
    html_body: str


class SendRecord(BaseModel):
    """What happened to a prepared message."""

    send_id: str
    report_version: int
    channel: str
    recipient: str
    subject: str
    decision: Literal["approved", "rejected", "cancelled"]
    result: Literal["sent", "simulated", "failed", "not_sent"]
    error: str = ""
