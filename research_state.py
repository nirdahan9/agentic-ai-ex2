"""Per-research state. It is passed to the SDK as the run context, so tools can read and update it.

The model never sees this object directly; everything the manager needs reaches it through its
input or through tool results.
"""

import uuid
from dataclasses import dataclass, field

from contracts import DecisionRecord, PendingQuestion
from planner_agent import WebSearchPlan
from search_agent import SearchOutcome, Source
from writer_agent import ReportData


@dataclass
class ResearchState:
    original_request: str
    research_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    updated_request: str = ""
    plan: WebSearchPlan | None = None
    outcomes: list[SearchOutcome] = field(default_factory=list)
    sources: dict[str, Source] = field(default_factory=dict)  # source_id -> Source
    pending_question: PendingQuestion | None = None
    report: ReportData | None = None
    decisions: list[DecisionRecord] = field(default_factory=list)
    # Tool call IDs the manager emitted in the same model turn as ask_user; code refuses to run them.
    blocked_call_ids: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not self.updated_request:
            self.updated_request = self.original_request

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
