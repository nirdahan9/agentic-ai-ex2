"""Per-research state. It is passed to the SDK as the run context, so tools can read and update it.

The model never sees this object directly; everything the manager needs reaches it through its
input or through tool results.
"""

import uuid
from dataclasses import dataclass, field

from typing import Literal

from contracts import Clarification, DecisionRecord, PendingQuestion, PendingSend, SendRecord, UsageCounters
from planner_agent import WebSearchPlan
from run_limits import DEFAULT_LIMITS, RunLimits
from search_agent import SearchOutcome, Source
from writer_agent import ReportData


def normalize_topic(text: str) -> str:
    """Case- and whitespace-insensitive key for comparing topic names and question texts."""
    return " ".join(text.lower().split())


@dataclass
class ResearchState:
    original_request: str
    research_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    conversation_id: str = ""
    limits: RunLimits = field(default_factory=lambda: DEFAULT_LIMITS)
    usage: UsageCounters = field(default_factory=UsageCounters)
    failure_reason: str = ""
    failed_queries: set[str] = field(default_factory=set)  # normalized queries that failed or came back empty
    failed_actions: set[str] = field(default_factory=set)  # planner/writer tools whose last call failed
    updated_request: str = ""
    plan: WebSearchPlan | None = None
    plan_version: int = 0  # increases with every plan_research call
    approved_plan_version: int | None = None  # the plan version the user approved (or that inherited approval)
    approved_topics: list[str] = field(default_factory=list)  # the approved scope
    user_approved_version: int | None = None  # the last version the user approved explicitly (not by inheritance)
    approved_research_question: str = ""  # the research question of the approved scope
    clarifications: list[Clarification] = field(default_factory=list)
    status: Literal["working", "waiting", "completed", "cancelled", "failed"] = "working"
    report_after_clarifications: int = 0  # how many clarifications existed when the report was written
    report_after_findings: int = 0  # how many successful findings existed when the report was written
    outcomes: list[SearchOutcome] = field(default_factory=list)
    sources: dict[str, Source] = field(default_factory=dict)  # source_id -> Source
    pending_question: PendingQuestion | None = None
    report: ReportData | None = None
    report_version: int = 0  # increases with every report the writer produces
    report_cited_ids: list[str] = field(default_factory=list)  # source IDs the current report cites
    pending_send: PendingSend | None = None
    sends: list[SendRecord] = field(default_factory=list)
    decisions: list[DecisionRecord] = field(default_factory=list)
    # Tool call IDs the manager emitted in the same model turn as a waiting call (ask_user or send_report); code refuses to run them.
    blocked_call_ids: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not self.updated_request:
            self.updated_request = self.original_request

    @property
    def report_is_current(self) -> bool:
        """A report is current only if it was written after the user's latest answer and after the latest
        successful finding (findings gathered after it are not in it)."""
        return (self.report is not None and self.report_after_clarifications == len(self.clarifications)
                and self.report_after_findings == self.successful_findings)

    @property
    def successful_findings(self) -> int:
        return sum(1 for o in self.outcomes if o.status == "success")

    @property
    def plan_is_approved(self) -> bool:
        return self.plan is not None and self.approved_plan_version == self.plan_version

    def in_approved_scope(self, topic: str) -> bool:
        return normalize_topic(topic) in {normalize_topic(t) for t in self.approved_topics}

    def already_asked(self, question_text: str) -> bool:
        # A plain approval at point B answered no detail question, so it does not count; a text answer does.
        asked = {normalize_topic(q) for c in self.clarifications if c.kind != "approve_plan" for q in c.questions}
        return normalize_topic(question_text) in asked

    def register_source(self, title: str, url: str, query: str) -> Source:
        """Return the source for this URL with a stable ID, recording the query that returned it this time.

        The registry keeps the first query that found the URL; the returned copy carries `query`, so each
        search outcome lists the query that actually returned the source.
        """
        for source in self.sources.values():
            if source.url == url:
                return source.model_copy(update={"query": query})
        source = Source(source_id=f"S{len(self.sources) + 1}", title=title or url, url=url, query=query)
        self.sources[source.source_id] = source
        return source

    def log_decision(self, action: str, rationale: str, input_summary: str, output_summary: str, status: str) -> None:
        self.decisions.append(
            DecisionRecord(
                step=len(self.decisions) + 1,
                action=action,
                rationale=rationale,
                input_summary=input_summary,
                output_summary=output_summary,
                status=status,
            )
        )
