import pytest
from pydantic import ValidationError

from contracts import ClarificationQuestion, ClarificationRequest
from planner_agent import WebSearchPlan
from writer_agent import ReportData


def test_plan_contract_keeps_lab_fields_and_adds_question_and_topics():
    plan = WebSearchPlan.model_validate({
        "research_question": "AI agents in higher education: measurable outcomes",
        "topics": ["teaching"],
        "searches": [{"query": "AI tutor RCT university", "reason": "evidence of outcomes", "topic": "teaching"}],
    })
    assert plan.searches[0].reason and plan.searches[0].query  # lab fields kept
    assert {"research_question", "topics", "searches"} <= set(WebSearchPlan.model_fields)


def test_report_contract_separates_findings_conclusions_limitations():
    fields = set(ReportData.model_fields)
    assert {"findings", "conclusions", "limitations"} <= fields
    assert {"short_summary", "markdown_report", "follow_up_questions"} <= fields  # lab fields kept


@pytest.mark.parametrize("count", [0, 4])
def test_clarification_request_allows_one_to_three_questions(count):
    questions = [ClarificationQuestion(text=f"q{i}", options=[]) for i in range(count)]
    with pytest.raises(ValidationError):
        ClarificationRequest(point="A", context="c", questions=questions)


def test_clarification_request_rejects_unknown_point():
    with pytest.raises(ValidationError):
        ClarificationRequest(point="D", context="c", questions=[ClarificationQuestion(text="q", options=[])])


def test_contracts_reject_free_text():
    with pytest.raises(ValidationError):
        WebSearchPlan.model_validate_json('"just search some things"')
    with pytest.raises(ValidationError):
        ReportData.model_validate_json('{"markdown_report": "free text only"}')
