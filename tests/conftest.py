"""Offline test helpers: no test here calls the OpenAI API.

- FakeInnerRunner replaces `research_tools.Runner` so the planner/search/writer agents are not called.
- ScriptedModel is a fake Model for the manager agent that returns pre-scripted tool calls.
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")
os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"  # never export traces from tests

from agents.items import MessageOutputItem, ModelResponse  # noqa: E402
from agents.models.interface import Model  # noqa: E402
from agents.tool_context import ToolContext  # noqa: E402
from agents.usage import Usage  # noqa: E402
from openai.types.responses import Response, ResponseCompletedEvent, ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText  # noqa: E402
from openai.types.responses.response_output_text import AnnotationURLCitation  # noqa: E402

import manager_agent  # noqa: E402,F401  (imported here so its load_dotenv runs before the override below)
import research_tools  # noqa: E402
from research_state import ResearchState  # noqa: E402

# The agent modules call load_dotenv(override=True), which loads the real key. Replace it and point the
# OpenAI client at a closed local port, so a test that forgets to fake a call fails instead of paying.
os.environ["OPENAI_API_KEY"] = "test-key-not-used"
os.environ["OPENAI_BASE_URL"] = "http://127.0.0.1:9/v1"


def message_with_citations(agent, text: str, citations: list[tuple[str, str]]) -> MessageOutputItem:
    annotations = [AnnotationURLCitation(type="url_citation", title=t, url=u, start_index=0, end_index=1) for t, u in citations]
    raw = ResponseOutputMessage(
        id="msg_1", type="message", role="assistant", status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=annotations)],
    )
    return MessageOutputItem(agent=agent, raw_item=raw)


class FakeInnerRunner:
    """Stands in for `Runner` inside research_tools. `handlers` maps agent name -> callable(input) -> result."""

    def __init__(self, handlers: dict):
        self.handlers = handlers
        self.calls: list[tuple[str, str]] = []

    async def run(self, agent, input, **kwargs):
        self.calls.append((agent.name, input))
        return self.handlers[agent.name](input)


@pytest.fixture
def inner_runner(monkeypatch):
    def install(handlers: dict) -> FakeInnerRunner:
        fake = FakeInnerRunner(handlers)
        monkeypatch.setattr(research_tools, "Runner", fake)
        return fake
    return install


async def invoke(tool, state: ResearchState, **arguments) -> dict:
    """Invoke a function tool the way the SDK does and parse its JSON output."""
    args = json.dumps(arguments)
    ctx = ToolContext(context=state, tool_name=tool.name, tool_call_id="call_test", tool_arguments=args)
    output = await tool.on_invoke_tool(ctx, args)
    try:
        return json.loads(output)
    except json.JSONDecodeError:
        return {"status": "sdk_error", "reason": output}  # the SDK rejected the arguments against the schema


def result(final_output, new_items=None):
    return SimpleNamespace(final_output=final_output, new_items=new_items or [])


def tool_call(name: str, call_id: str, **arguments) -> ResponseFunctionToolCall:
    return ResponseFunctionToolCall(type="function_call", name=name, call_id=call_id, arguments=json.dumps(arguments), id=f"fc_{call_id}")


def text_message(text: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id="msg_final", type="message", role="assistant", status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
    )


class ScriptedModel(Model):
    """Returns one scripted response per manager turn, in both run modes, and records each turn's input."""

    def __init__(self, turns: list[list]):
        self.turns = list(turns)
        self.calls = 0
        self.inputs: list = []

    def _next(self, input):
        self.calls += 1
        self.inputs.append(input)
        if not self.turns:
            raise AssertionError("The manager asked for more turns than the test scripted.")
        return self.turns.pop(0)

    async def get_response(self, system_instructions, input, *args, **kwargs) -> ModelResponse:
        return ModelResponse(output=self._next(input), usage=Usage(), response_id=None)

    async def stream_response(self, system_instructions, input, *args, **kwargs):
        response = Response(
            id="resp_fake", created_at=0, model="scripted", object="response", output=self._next(input),
            parallel_tool_calls=False, tool_choice="auto", tools=[],
        )
        yield ResponseCompletedEvent(type="response.completed", response=response, sequence_number=0)


def approved_state(plan, request: str = "r") -> ResearchState:
    """A state whose current plan the user has already approved (plan version 1)."""
    state = ResearchState(original_request=request)
    state.plan, state.plan_version, state.approved_plan_version, state.approved_topics = plan, 1, 1, list(plan.topics)
    state.approved_research_question = plan.research_question
    return state


@pytest.fixture(autouse=True)
def _logs_to_tmp(tmp_path, monkeypatch):
    """Session logs written during tests go to a temporary directory, never to ./logs."""
    import research_manager
    monkeypatch.setattr(research_manager, "LOG_DIR", tmp_path / "logs")


@pytest.fixture(autouse=True)
def _email_settings_pinned(monkeypatch):
    """Email tests never depend on the developer's .env and can never reach a real SMTP server."""
    monkeypatch.setenv("EMAIL_MODE", "simulate")
    monkeypatch.setenv("EMAIL_RECIPIENT", "")
    monkeypatch.setenv("EMAIL_ADDRESS", "tester@example.com")
    monkeypatch.setenv("EMAIL_SMTP_SERVER", "")
