"""The arguments the sync and async dispatch hand to the unified dispatcher, written out."""

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from praisonaiagents import Agent
from praisonaiagents.llm.unified_adapters import LiteLLMAdapter


class Answer(BaseModel):
    text: str


def lookup(query: str) -> str:
    """Look something up."""
    return query


def _reply():
    message = SimpleNamespace(content='{"text": "hi"}', tool_calls=None, reasoning_content=None,
                              refusal=None, role="assistant")
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                           usage=None, model="m")


class Recorder:
    """A dispatcher that keeps its arguments and, like the built-in sync adapters, refuses to stream."""

    model = "gpt-4o-mini"

    def __init__(self, adapter=None):
        self.adapter = adapter
        self.calls = []

    def chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs["stream"]:
            raise ValueError("Streaming is not supported")
        return _reply()

    async def achat_completion(self, **kwargs):
        self.calls.append(kwargs)
        return _reply()


def _plain(name, value):
    if name == "messages":
        return [message["role"] for message in value]
    if name == "tools" and value is not None:
        return [tool["function"]["name"] if isinstance(tool, dict) else tool.__name__ for tool in value]
    if name == "response_format" and value is not None:
        return value["json_schema"]["name"]
    if value is None or isinstance(value, (bool, int, float, str, list)):
        return value
    return getattr(value, "__name__", type(value).__name__)


def _recorded(recorder):
    return [{name: _plain(name, value) for name, value in call.items()} for call in recorder.calls]


TURN = {
    "cancel_token": None, "messages": ["system", "user"], "tools": ["lookup"], "temperature": None,
    "max_tokens": None, "tool_choice": None, "response_format": "Answer", "console": None,
    "display_fn": None, "stream_callback": None, "emit_events": True, "verbose": False,
    "max_iterations": 20, "max_tool_calls_per_turn": 10, "output_continuation": True,
    "parallel_tool_calls": False, "reasoning_steps": False, "task_name": "tn",
    "task_description": "td", "task_id": "ti", "agent_name": "a",
}
AGENT_FIELDS = {"markdown": False, "agent_role": "r", "agent_tools": ["lookup"]}
VERBOSE = {"console": "Console", "display_fn": "_display_generating", "verbose": True}
NATIVE_HOOKS = {
    "usage_callback": "_ReplyCounter", "_followup_backoff": "_wait_for_followup",
    "_usage_agent": "tuple", "_on_stop_reason": "_set_last_stop_reason",
}
SINK = {"deferred_history_sink": "_DeferredResults"}
# Entered outside a turn, the sink is the agent's own method.
DIRECT_SINK = {"deferred_history_sink": "_append_deferred_tool_message"}


@pytest.fixture(autouse=True)
def _no_project_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)


def _expected(mode, route, verbose, stream):
    call = dict(TURN, stream=stream,
                execute_tool_fn="execute_tool" if mode == "chat" else "execute_tool_async")
    call.update(AGENT_FIELDS)
    if verbose:
        call.update(VERBOSE, markdown=True)
    if route == "native":
        call.update(NATIVE_HOOKS, **SINK)
    else:
        call["_return_raw_answer"] = True
        if mode == "chat":
            call.update(DIRECT_SINK)
    return call


def _agent(route, verbose):
    # A ``base_url`` would move the agent to the LiteLLM route.
    model = {"llm": "gpt-4o-mini"} if route == "native" else {
        "llm": "openai/gpt-4o-mini", "base_url": "http://127.0.0.1:9/v1"}
    agent = Agent(name="a", role="r", api_key="sk-local-fake", tools=[lookup],
                  output="verbose" if verbose else "silent", **model)
    adapter = None if route == "native" else LiteLLMAdapter(agent.llm_instance)
    agent._unified_dispatcher = recorder = Recorder(adapter)
    return agent, recorder


@pytest.mark.parametrize("stream", [True, False, "unset"])
@pytest.mark.parametrize("verbose", [False, True], ids=["quiet", "verbose"])
@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_chat_and_achat_arguments(mode, verbose, stream):
    agent, recorder = _agent("native", verbose)
    options = {"task_name": "tn", "task_description": "td", "task_id": "ti", "output_pydantic": Answer}
    if stream != "unset":
        options["stream"] = stream
    if mode == "chat":
        agent.chat("go", **options)
    else:
        asyncio.run(agent.achat("go", **options))

    streamed = stream is True  # unset is not streamed
    expected = [_expected(mode, "native", verbose, streamed)]
    if mode == "chat" and streamed:
        expected = [_expected(mode, "native", verbose, True),
                    _expected(mode, "native", verbose, False)]
    assert _recorded(recorder) == expected


@pytest.mark.parametrize("stream", [True, False, None])
@pytest.mark.parametrize("verbose", [False, True], ids=["quiet", "verbose"])
@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_litellm_route_arguments(mode, verbose, stream):
    # ``chat`` calls the LLM instance itself on this route, so the dispatch is entered directly.
    agent, recorder = _agent("litellm", verbose)
    arguments = dict(
        messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "go"}],
        tools=[lookup], stream=stream, task_name="tn", task_description="td", task_id="ti",
        response_format={"type": "json_schema", "json_schema": {"name": "Answer"}},
    )
    if mode == "chat":
        agent._execute_unified_chat_completion(**arguments)
    else:
        asyncio.run(agent._execute_unified_achat_completion(**arguments))

    expected = [_expected(mode, "litellm", verbose, stream)]
    if mode == "chat" and stream is not False:
        expected = [_expected(mode, "litellm", verbose, True),
                    _expected(mode, "litellm", verbose, False)]
    assert _recorded(recorder) == expected


@pytest.mark.parametrize("stream", [True, False])
def test_both_sync_attempts_get_the_stream_emitter(stream):
    agent, recorder = _agent("native", False)
    agent.stream_emitter.add_callback(lambda event: None)
    agent._execute_unified_chat_completion([{"role": "user", "content": "go"}], stream=stream)

    assert [call["stream_callback"] for call in recorder.calls] == [agent.stream_emitter.emit] * len(recorder.calls)
    assert [call["stream"] for call in recorder.calls] == ([True, False] if stream else [False])
