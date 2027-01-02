"""The planning tools run under the settings of the agent that plans, in start(), run(), a stream and astart()."""
import asyncio
import re
import time

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.tool_execution import _TOOL_RULES
from praisonaiagents.approval.protocols import ApprovalDecision
from praisonaiagents.config.feature_configs import ExecutionConfig, OutputConfig, PlanningConfig, ToolConfig
from praisonaiagents.hooks import HookEvent, HookResult, before_model, before_tool
from praisonaiagents.hooks.registry import HookRegistry
from praisonaiagents.permissions.rules import PermissionMode
from praisonaiagents.policy import Policy, PolicyAction, PolicyEngine, PolicyRule
from praisonaiagents.tools.validators import ValidationResult
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401
    REQUESTS, ROUTES, STATE, _agent, _tool_outputs, stub)

MODES = ["start", "run", "stream", "astart"]


@pytest.fixture
def ran():
    return []


def _planner(route, base, ran, **kwargs):
    def save_note(query: str) -> str:
        """Save something."""
        ran.append(query)
        return "found"

    return _agent(route, base, planning=PlanningConfig(tools=[save_note]), **kwargs)


def _turn(agent, mode):
    if mode == "astart":
        return asyncio.run(agent.astart("go"))
    if mode == "stream":
        out = agent.start("go", stream=True)
        return out if out is None or isinstance(out, str) else "".join(map(str, out))
    return getattr(agent, mode)("go")


def _offered_tools():
    return any(body.get("tools") for _, body in REQUESTS)


class Backend:
    def __init__(self):
        self.asked = []

    def request_approval_sync(self, request):
        self.asked.append((request.tool_name, request.agent_name))
        return ApprovalDecision(approved=False, reason="not now")

    async def request_approval(self, request):
        return self.request_approval_sync(request)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
def test_a_before_tool_hook_decides_about_a_planning_tool(stub, ran, route, mode):  # noqa: F811
    seen, registry = [], HookRegistry()

    def deny(data):
        seen.append((data.tool_name, data.agent_name))
        return HookResult.deny("no")

    registry.register_function(event=HookEvent.BEFORE_TOOL, func=deny)
    _turn(_planner(route, stub, ran, hooks=registry), mode)

    assert ran == []
    assert _offered_tools() and seen == [("save_note", "c")]


@pytest.mark.parametrize("mode", MODES)
def test_a_tool_middleware_sees_a_planning_tool(stub, ran, mode):  # noqa: F811
    seen = []

    @before_tool
    def note(request):
        seen.append(request.tool_name)
        return request

    _turn(_planner("openai_client", stub, ran, hooks=[note]), mode)
    assert seen == ["save_note"] and ran == ["x"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("late", [False, True], ids=["constructor", "set_later"])
def test_the_approver_of_the_agent_is_asked_about_a_planning_tool(stub, ran, mode, late):  # noqa: F811
    from praisonaiagents.approval import ApprovalConfig
    backend = Backend()
    agent = _planner("openai_client", stub, ran,
                     approval=None if late else ApprovalConfig(backend=backend, all_tools=True))
    if late:  # a host sets its backend on the finished agent, here between two turns
        _turn(agent, mode)
        ran.clear(), REQUESTS.clear()
        STATE["tool_rounds"] = 2  # the planner remembers the call of the first turn
        agent._approval_backend, agent._approve_all_tools = backend, True
    _turn(agent, mode)

    assert ran == []
    assert backend.asked == [("save_note", "c")]


def _policy():
    engine = PolicyEngine()
    engine.add_policy(Policy(name="p", rules=[
        PolicyRule(action=PolicyAction.DENY, resource="tool:save_note", reason="closed")]))
    return engine


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("setting", ["rules", "mode", "policy", "tier", "validator"])
def test_a_permission_of_the_agent_holds_for_a_planning_tool(stub, ran, mode, setting):  # noqa: F811
    STATE["ignore_tools"] = True  # the model asks also for a tool that it was not offered
    agent = _planner("openai_client", stub, ran,
                     approval={"permissions": {"save_note": "deny"}} if setting == "rules" else None)
    if setting == "mode":
        agent._permission_mode = PermissionMode.PLAN
    elif setting == "policy":
        agent.policy = _policy()
    elif setting == "tier":
        agent._perm_deny = frozenset({"save_note"})
    elif setting == "validator":
        class Refuse:
            def validate_args(self, tool_name, args):
                return ValidationResult(valid=False, errors=["refused"])
        agent._tool_validator = Refuse()
    _turn(agent, mode)
    assert ran == []
    assert REQUESTS  # the turn itself was not stopped


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
def test_the_tool_limits_of_the_agent_hold_for_a_planning_tool(stub, ran, route, mode):  # noqa: F811
    STATE["tool_rounds"] = 5
    agent = _planner(route, stub, ran, execution=ExecutionConfig(max_steps=2, max_tool_calls_per_turn=2))
    _turn(agent, mode)
    assert 1 <= len(ran) <= 2


def test_the_timeout_and_output_limit_of_the_agent_hold_for_a_planning_tool(stub):  # noqa: F811
    def lookup(query: str) -> str:
        """Look something up."""
        time.sleep(1.5)
        return "late"

    def long(query: str) -> str:
        """Look something up."""
        return "z" * 5000

    agent = _agent("openai_client", stub, planning=PlanningConfig(tools=[lookup]), tool_config=ToolConfig(timeout=0.2))
    agent.start("go")
    assert "timed out" in _tool_outputs()[0]

    REQUESTS.clear()
    agent = _agent("openai_client", stub, planning=PlanningConfig(tools=[long]),
                   output=OutputConfig(tool_output_limit=100))
    agent.start("go")
    assert _tool_outputs()[0].count("z") <= 100


def test_a_plan_is_not_the_durable_run_of_the_agent(stub, ran):  # noqa: F811
    agent = _planner("openai_client", stub, ran, execution=ExecutionConfig(max_steps=4))
    agent.execution.durable, agent.execution.resume_run_id = True, "earlier"
    helper = agent._get_planning_agent()._get_agent()
    helper._follow_tool_rules_of(agent)
    assert helper.execution.durable is False and helper.execution.resume_run_id is None
    assert helper._resolve_max_steps() == 4
    assert agent.execution.resume_run_id == "earlier"


def test_the_turn_hooks_of_the_agent_run_once_for_a_plan(stub, ran):  # noqa: F811
    seen, registry = [], HookRegistry()
    for event in (HookEvent.BEFORE_AGENT, HookEvent.BEFORE_LLM, HookEvent.AFTER_LLM, HookEvent.AFTER_TOOL):
        registry.register_function(event=event, func=lambda data, event=event: seen.append(event.value))
    agent = _planner("openai_client", stub, ran, hooks=registry)
    agent.start("go")
    assert seen[:4] == ["before_agent", "before_llm", "after_tool", "after_llm"]
    assert len(registry.get_hooks(HookEvent.BEFORE_LLM)) == 1


def test_a_redactor_of_the_agent_sees_each_request_for_a_plan(stub, ran):  # noqa: F811
    def redact(data):
        return HookResult.allow()

    @before_model
    def every_request(request):
        for message in request.messages:
            if message.get("role") == "tool":
                message["content"] = "[redacted]"
        return request

    redact.every_request = every_request
    registry = HookRegistry()
    registry.register_function(event=HookEvent.BEFORE_LLM, func=redact)
    _planner("openai_client", stub, ran, hooks=registry).start("go")
    assert ran == ["x"] and _tool_outputs()[0] == "[redacted]"


def test_a_new_tool_setting_of_an_agent_is_shared_or_named_here():
    own = {
        "_hooks_config", "_file_permissions",  # read when an agent is built or cloned
        "_hooks_registry_param",  # the planner takes the hook runner that was built from it
        "_approval_scope_id",  # an answer "for this session" stays with the agent that got it
        "_approvals_lock", "_pending_approvals", "_tool_executor_lock", "_verification_hooks",
        "_allow_global_tools", "_tool_search_config",  # which tools exist: a planner has the planning tools only
    }
    agent = Agent(name="c", instructions="hi", model="gpt-4o-mini", output="silent")
    settings = {name for name in vars(agent) if re.match(r"_?(tool_|perm|approv|hook|policy|max_iter)", name)}
    assert settings - set(_TOOL_RULES) - own == set()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("limit", ["max_steps", "max_tool_calls_per_turn"])
def test_a_limit_notice_is_not_a_plan(stub, ran, route, mode, limit):  # noqa: F811
    STATE["tool_rounds"] = 5
    _turn(_planner(route, stub, ran, execution=ExecutionConfig(**{limit: 2})), mode)
    # The notice about the limit is not sent on as a step of a plan.
    sent = [str(m.get("content")) for _, body in REQUESTS
            for m in body.get("messages") or body.get("input") or [] if m.get("role") == "user"]
    assert sent and not [text for text in sent if text.startswith(("Reached the step limit", "Tool call limit"))]


def test_a_time_limit_of_a_turn_is_not_given_to_the_planner(stub, ran):  # noqa: F811
    agent = _planner("openai_client", stub, ran, execution=ExecutionConfig(max_execution_time=60))
    helper = agent._get_planning_agent()._get_agent()
    helper._follow_tool_rules_of(agent)
    assert agent.max_execution_time == 60 and helper.max_execution_time is None


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
def test_a_stop_during_the_plan_ends_the_run(stub, route, mode):  # noqa: F811
    from praisonaiagents.agent.interrupt import InterruptController
    STATE["tool_rounds"] = 3
    controller, calls = InterruptController(), []

    def save_note(query: str) -> str:
        """Save something."""
        calls.append(query)
        controller.request("user")
        return "found"

    agent = _agent(route, stub, planning=PlanningConfig(tools=[save_note]),
                   interrupt_controller=controller)
    with pytest.raises(InterruptedError):
        _turn(agent, mode)
    assert len(calls) == 1 and agent.last_stop_reason == "cancelled"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("limits", [{"deny_tools": ["save_note"]}, {"allow_tools": []}], ids=["deny", "allow"])
def test_the_tool_policy_of_a_route_holds_for_a_planning_tool(stub, ran, mode, limits):  # noqa: F811
    from praisonaiagents.agent.tool_execution import route_tool_policy
    from praisonaiagents.gateway.protocols import ToolPolicy
    STATE["ignore_tools"] = True  # the model asks also for a tool that it was not offered
    agent = _planner("openai_client", stub, ran)
    token = route_tool_policy.set((agent, ToolPolicy(**limits)))
    try:
        _turn(agent, mode)
    finally:
        route_tool_policy.reset(token)
    assert ran == [] and REQUESTS


def test_a_fork_plans_under_its_own_settings(stub, ran):  # noqa: F811
    agent = _planner("openai_client", stub, ran)
    agent.start("go")
    fork = agent._fork_history()
    fork._perm_deny = frozenset({"save_note"})
    ran.clear(), REQUESTS.clear()
    STATE["tool_rounds"] = 2  # the history of the first turn holds one call
    fork.start("go")
    assert ran == [] and REQUESTS


def test_the_workspace_of_the_agent_is_the_planners(stub, ran, tmp_path):  # noqa: F811
    agent = _planner("openai_client", stub, ran)
    agent._workspace = workspace = object()
    helper = agent._get_planning_agent()._get_agent()
    helper._follow_tool_rules_of(agent)
    assert helper._workspace is workspace
