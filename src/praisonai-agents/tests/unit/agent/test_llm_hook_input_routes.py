"""The hook inputs and blocks of a model call are the same on both routes."""

import asyncio
import dataclasses
import logging

import pytest

from praisonaiagents import Agent
from praisonaiagents.hooks import (
    HookEvent,
    HookRegistry,
    HookResult,
    ModelRequest,
    before_model,
    wrap_tool_call,
)

HISTORY = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
MESSAGES = [{"role": "system", "content": "be brief"}, *HISTORY, {"role": "user", "content": "go"}]
KWARGS = {"system_prompt": "be brief", "chat_history": HISTORY, "prompt": "go", "temperature": 0.3}
TOOLS = [{"type": "function", "function": {"name": "lookup"}}]


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """Keep the developer's files and key out, and put the shared hook globals back."""
    from praisonaiagents.hooks import registry
    from praisonaiagents.trace import redact

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(registry, "_default_registry", HookRegistry())
    monkeypatch.setattr(redact, "_PII_HOOK_ID", None)


def _agent(*hooks, event=HookEvent.BEFORE_LLM):
    registry = HookRegistry()
    for hook in hooks:
        registry.register_function(event=event, func=hook)
    return Agent(name="a", instructions="test", llm="gpt-4o-mini", hooks=registry)


def _fields(data):
    fields = dataclasses.asdict(data)
    del fields["timestamp"]
    return fields


def test_both_routes_build_the_same_inputs(monkeypatch):
    agent = _agent()
    for event in (HookEvent.BEFORE_LLM, HookEvent.AFTER_LLM):
        agent._hook_runner.registry.register_function(event=event, func=lambda data: None)
    monkeypatch.setattr("time.time", lambda: 100.0)  # the latency is measured from the start time

    before = agent._before_llm_input(MESSAGES, 0.3, None)
    assert _fields(before) == _fields(agent._custom_llm_before_input(KWARGS))
    after = agent._after_llm_input(MESSAGES, "done", 99.0, 3, 4, None, None)
    assert _fields(after) == _fields(agent._custom_llm_after_input(KWARGS, "done", [(1, 2), (2, 2)], 99.0))
    assert (after.tokens_used, after.latency_ms, after.model) == (7, 1000.0, "gpt-4o-mini")


def test_history_is_not_copied_without_hooks(monkeypatch):
    agent = _agent()

    def copied(llm_kwargs):
        raise AssertionError("no hook is registered")

    monkeypatch.setattr(agent, "_custom_llm_hook_messages", copied)
    assert agent._custom_llm_before_input(KWARGS) is None
    assert agent._custom_llm_after_input(KWARGS, "done", [], 0.0) is None


def _native(agent):
    return agent._before_llm_gate(list(MESSAGES))[1]


def _custom(agent):
    before = agent._custom_llm_before_input(KWARGS)
    results = agent._hook_runner.execute_sync(HookEvent.BEFORE_LLM, before)
    message = agent._adopt_custom_llm_before(KWARGS, before, results)[1]
    return message.removeprefix("[LLM request blocked by hook: ").removesuffix("]")


def _definitions(agent):
    assert agent._apply_before_tool_definitions_hook(list(TOOLS)) == []


def _adefinitions(agent):
    assert asyncio.run(agent._aapply_before_tool_definitions_hook(list(TOOLS))) == []


def _deny(reason=None):
    return lambda data: HookResult(decision="deny", reason=reason)


@pytest.mark.parametrize("hooks, expected", [
    ([_deny("not today")], "not today"),
    ([_deny()], "Blocked by hook"),
    ([lambda data: HookResult(decision="allow", reason="not this one"), _deny("this one")], "this one"),
], ids=["reason", "no reason", "second denies"])
@pytest.mark.parametrize("place", [_native, _custom, _definitions, _adefinitions])
def test_the_reason_of_a_block(place, hooks, expected, caplog):
    tools = place in (_definitions, _adefinitions)
    agent = _agent(*hooks, event=HookEvent.BEFORE_TOOL_DEFINITIONS if tools else HookEvent.BEFORE_LLM)
    with caplog.at_level(logging.WARNING):
        reason = place(agent)
    if not tools:
        assert reason == expected
    assert f"blocked by {'' if tools else 'BEFORE_LLM '}hook: {expected}" in caplog.text


@pytest.mark.parametrize("own_model_hook", [False, True], ids=["alone", "with an agent hook"])
def test_redaction_still_joins_the_model_hooks(own_model_hook):
    """``enable_pii_redaction()`` reaches every request, after the agent's own hooks."""
    from praisonaiagents.trace.redact import disable_pii_redaction, enable_pii_redaction

    secret = "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789"

    @before_model
    def add_note(request):
        request.messages = [*request.messages, {"role": "user", "content": f"note {secret}"}]
        return request

    @wrap_tool_call
    def tool_hook(request, call_next):
        return call_next(request)

    agent = Agent(name="a", instructions="test", llm="gpt-4o-mini",
                  hooks=[tool_hook, add_note] if own_model_hook else [tool_hook])
    enable_pii_redaction()
    try:
        assert agent._get_tool_middleware_manager() is not None  # the cached manager has no redaction
        request = ModelRequest(messages=[{"role": "tool", "content": f"key {secret}"}], model="m")
        sent = agent._get_model_middleware_manager().run_before_model(request).messages
    finally:
        disable_pii_redaction()
    assert len(sent) == (2 if own_model_hook else 1)
    assert secret not in str(sent)
    assert (agent._get_model_middleware_manager() is None) is not own_model_hook
