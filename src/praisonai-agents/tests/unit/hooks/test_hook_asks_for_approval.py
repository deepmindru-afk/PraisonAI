"""A before_tool hook that answers ``ask`` sends the call to the approver of the agent."""
import asyncio
import json
import time

import pytest

from praisonaiagents import Agent, tool
from praisonaiagents.approval import ApprovalDecision, get_approval_registry
from praisonaiagents.config import ToolConfig
from praisonaiagents.hooks import BeforeToolInput, HookEvent, HookRegistry, HookResult, HookRunner
from praisonaiagents.hooks.types import HookOutput
from praisonaiagents.plugins.manager import _adapt_plugin_hooks
from praisonaiagents.plugins.plugin import Plugin, PluginDecision, PluginHook, PluginInfo
from praisonaiagents.tools.retry import RetryPolicy

KINDS = ["function", "async function", "dict", "command", "plugin", "plugin decision", "hook output"]


class Approver:
    def __init__(self, answer=True, **fields):
        self.answer, self.fields, self.requests = answer, fields, []

    async def request_approval(self, request):
        self.requests.append(request)
        return ApprovalDecision(approved=self.answer, reason="answered", **self.fields)


class _Plugin(Plugin):
    def __init__(self, answer):
        self.answer = answer

    @property
    def info(self):
        return PluginInfo(name="answers", hooks=[PluginHook.BEFORE_TOOL])

    def before_tool(self, tool_name, args):
        return self.answer


def hooks_with(kind, decision, event=HookEvent.BEFORE_TOOL):
    registry, fields = HookRegistry(), {"decision": decision, "reason": "Send this?"}

    async def answers_async(data):
        return HookResult(**fields)

    if kind == "command":
        registry.register_command(event, f"echo '{json.dumps(fields)}'")
    elif kind.startswith("plugin"):
        answer = HookResult(**fields) if kind == "plugin" else PluginDecision(**fields)
        for name, func in _adapt_plugin_hooks(_Plugin(answer)):
            if name == event:
                registry.register_function(name, func)
    else:
        registry.register_function(event, {
            "function": lambda data: HookResult(**fields),
            "async function": answers_async,
            "dict": lambda data: dict(fields),
            "hook output": lambda data: HookOutput(**fields),
        }[kind])
    return registry


@pytest.fixture(autouse=True)
def _own_state(monkeypatch, tmp_path):
    monkeypatch.setattr("praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR", str(tmp_path / "perms"))
    monkeypatch.setattr("praisonaiagents.agent.retry_utils.jittered_backoff", lambda *a, **k: 0.001)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("praisonaiagents.approval._registry", None)  # a fresh registry, restored after


@pytest.fixture(params=["sync", "async", "override"])
def call(request):
    def run(agent, name, tools=None, **arguments):
        if request.param == "sync":
            return agent.execute_tool(name, arguments)
        override = agent.tools if request.param == "override" else None
        return asyncio.run(agent.execute_tool_async(name, arguments, tools_override=override))
    return run


def make(hooks, approval=None, failures=0, **options):
    ran = []

    def note(text: str) -> str:
        """Write a note."""
        ran.append(text)
        if len(ran) <= failures:
            raise ConnectionError("connection reset")
        return "noted"

    return Agent(name="writer", instructions="x", tools=[note], hooks=hooks, approval=approval, **options), ran


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("answer", [True, False])
def test_the_approver_is_asked_once_and_decides(call, kind, answer):
    approver = Approver(answer)
    agent, ran = make(hooks_with(kind, "ask"), approver)
    result = call(agent, "note", text="a")
    assert len(approver.requests) == 1
    assert ran == (["a"] if answer else [])
    assert (result == "noted") is answer
    context = approver.requests[0].context
    assert context["ask_rule"] is True and context["reason"] == "Send this?"


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("decision", ["maybe", "", 1, ["allow"]])
def test_an_unknown_decision_stops_the_call(call, kind, decision):
    approver = Approver()
    agent, ran = make(hooks_with(kind, decision), approver)
    assert "blocked" in str(call(agent, "note", text="a"))
    assert ran == [] and approver.requests == []


@pytest.mark.parametrize("decision", ["allow", None, " Allow"])
def test_an_allowed_call_is_not_asked_about(call, decision):
    approver = Approver(False)
    agent, ran = make(hooks_with("command", decision), approver)
    assert call(agent, "note", text="a") == "noted"
    assert approver.requests == []


def test_a_deny_of_another_hook_wins(call):
    approver, hooks = Approver(), hooks_with("function", "ask")
    hooks.register_function(HookEvent.BEFORE_TOOL, lambda data: HookResult.deny("no"))
    agent, ran = make(hooks, approver)
    assert "blocked" in str(call(agent, "note", text="a"))
    assert ran == [] and approver.requests == []


def test_nobody_to_ask_means_no(call, monkeypatch):
    monkeypatch.setattr("sys.stdin", open("/dev/null"))
    agent, ran = make(hooks_with("function", "ask"))
    assert "error" in call(agent, "note", text="a")
    assert ran == []


def test_the_approver_of_the_registry_is_asked(call):
    approver = Approver()
    get_approval_registry().set_backend(approver)
    agent, ran = make(hooks_with("function", "ask"))
    assert call(agent, "note", text="a") == "noted"
    assert [r.context["reason"] for r in approver.requests] == ["Send this?"]


@pytest.mark.parametrize("registry", [False, True])
def test_an_earlier_unasked_call_is_no_answer(call, registry):
    """The same call ran before without a question; the hook asks from the second one on."""
    approver, seen, hooks = Approver(False), [], HookRegistry()

    def asks_later(data):
        seen.append(data)
        return HookResult.ask("Again?") if len(seen) > 1 else HookResult.allow()

    hooks.register_function(HookEvent.BEFORE_TOOL, asks_later)
    if registry:
        get_approval_registry().set_backend(approver)
    agent, ran = make(hooks, None if registry else approver)

    def both():
        return call(agent, "note", text="a"), call(agent, "note", text="a")

    first, second = both()
    assert first == "noted" and "error" in second
    assert ran == ["a"] and len(approver.requests) == 1


def test_a_retry_does_not_ask_again(call):
    approver = Approver()
    agent, ran = make(hooks_with("function", "ask"), approver, failures=1,
                      tool_config=ToolConfig(retry_policy=RetryPolicy(max_attempts=2, initial_delay_ms=1)))
    assert call(agent, "note", text="a") == "noted"
    assert ran == ["a", "a"] and len(approver.requests) == 1


def test_a_call_with_a_time_limit_asks(call):
    approver = Approver(False)
    agent, ran = make(hooks_with("function", "ask"), approver, tool_config=ToolConfig(timeout=5))
    assert "error" in call(agent, "note", text="a")
    assert ran == [] and len(approver.requests) == 1


def test_a_tool_called_by_its_other_name_asks(call):
    ran = []

    @tool(name="send_note")
    def note(text: str) -> str:
        """Write a note."""
        ran.append(text)
        return "noted"

    approver = Approver(False)
    agent = Agent(name="writer", instructions="x", tools=[note], hooks=hooks_with("function", "ask"),
                  approval=approver)
    assert "error" in call(agent, note.__name__, text="a")
    assert ran == [] and len(approver.requests) == 1


def test_changes_of_the_approver_are_used(call):
    approver = Approver(modified_args={"text": "b"})
    agent, ran = make(hooks_with("function", "ask"), approver)
    assert call(agent, "note", text="a") == "noted"
    assert ran == ["b"] and len(approver.requests) == 1


@pytest.mark.parametrize("mode, runs", [("dont_ask", False), ("plan", False), ("bypass_permissions", True)])
def test_the_permission_mode_answers_as_for_a_rule(call, mode, runs):
    from praisonaiagents.permissions import PermissionMode
    approver = Approver()
    agent, ran = make(hooks_with("function", "ask"), approver)
    agent._permission_mode = PermissionMode(mode)
    call(agent, "note", text="a")
    assert bool(ran) is runs and approver.requests == []


def test_parallel_calls_are_each_asked_about():
    approver, hooks = Approver(), HookRegistry()

    def asks_about_b(data):
        time.sleep(0.02)
        return HookResult.ask("b?") if data.tool_input["text"] == "b" else HookResult.allow()

    hooks.register_function(HookEvent.BEFORE_TOOL, asks_about_b)
    agent, ran = make(hooks, approver)

    async def run():
        return await asyncio.gather(*(agent.execute_tool_async("note", {"text": t}) for t in "abcb"))

    asyncio.run(run())
    assert sorted(ran) == ["a", "b", "b", "c"]
    assert [r.arguments["text"] for r in approver.requests] == ["b", "b"]


def _run(hooks, event):
    data = BeforeToolInput(session_id="s", cwd=".", event_name=event, timestamp="0", tool_name="t", tool_input={})
    return HookRunner(hooks).execute_sync(event, data)


def test_an_event_without_a_question_stops_on_ask():
    results = _run(hooks_with("function", "ask", HookEvent.BEFORE_AGENT), HookEvent.BEFORE_AGENT)
    assert HookRunner.is_blocked(results)
    assert "before_tool" in HookRunner.get_blocking_reason(results)
    assert HookRunner.get_question(results) is None


def test_the_reason_names_an_unknown_decision():
    results = _run(hooks_with("function", "maybe"), HookEvent.BEFORE_TOOL)
    assert "'maybe'" in HookRunner.get_blocking_reason(results)


def test_a_command_that_failed_does_not_ask():
    hooks = HookRegistry()
    hooks.register_command(HookEvent.BEFORE_TOOL, """echo '{"decision": "ask"}'; exit 127""")
    assert HookRunner.is_blocked(_run(hooks, HookEvent.BEFORE_TOOL))


@pytest.mark.parametrize("word", ["approve", " Approve "])
def test_approve_still_allows(call, word):
    approver = Approver(False)
    agent, ran = make(hooks_with("command", word), approver)
    assert call(agent, "note", text="a") == "noted"
    assert approver.requests == []
