"""start() and astart() return the same result and adopt a plan the same way."""

import asyncio

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.output.models import TaskOutput
from praisonaiagents.planning import Plan, PlanStep
from praisonaiagents.process.manager_schema import ManagerInstructions
from praisonaiagents.process.process import Process
from praisonaiagents.trace import protocol as trace_protocol


@pytest.fixture(autouse=True)
def fake_chat(monkeypatch, tmp_path):
    """Agents answer ``OUT-<name>``; one named ``dud`` fails."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-offline")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    def chat(self, prompt, *args, **kwargs):
        return None if self.name == "dud" else f"OUT-{self.name}"

    async def achat(self, prompt, *args, **kwargs):
        return chat(self, prompt, *args, **kwargs)

    monkeypatch.setattr(Agent, "chat", chat)
    monkeypatch.setattr(Agent, "achat", achat)


def _team(first="first", last="second", first_task=None, **team_kwargs):
    agents = [Agent(name=name, instructions="x", output="silent") for name in (first, last)]
    tasks = [
        Task(name="a", description="a", expected_output="x", agent=agents[0], **(first_task or {})),
        Task(name="b", description="b", expected_output="x", agent=agents[1]),
    ]
    return AgentTeam(agents=agents, tasks=tasks, output="silent", **team_kwargs)


class _Planner:
    """A planner whose methods take no ``verbose``."""

    def __init__(self):
        self.calls = []
        self.plan = Plan(name="p", steps=[PlanStep(id="step_0", description="only", agent="second")])

    def create_plan_sync(self, request, agents, tasks, context):
        self.calls.append((request, [a.name for a in agents], [t.name for t in tasks], context))
        return self.plan

    async def create_plan(self, request, agents, tasks, context):
        return self.create_plan_sync(request, agents, tasks, context)


def _planning_team():
    team = _team(planning=True)
    planner = _Planner()
    team._get_planning_agent = lambda: planner
    return team, planner


def _shape(result):
    if not isinstance(result, dict):
        return result
    return {
        "status": result["task_status"],
        "raw": {tid: getattr(r, "raw", None) for tid, r in result["task_results"].items()},
        "errors": result["task_errors"],
    }


def _both(build, return_dict):
    sync = _shape(build().start(return_dict=return_dict))
    assert _shape(asyncio.run(build().astart(return_dict=return_dict))) == sync
    return sync


def test_last_answer_or_full_results():
    assert _both(_team, False) == "OUT-second"
    full = _both(_team, True)
    assert full["raw"] == {0: "OUT-first", 1: "OUT-second"}


@pytest.mark.parametrize("return_dict", [False, True])
def test_last_task_failed(return_dict):
    result = _both(lambda: _team(last="dud"), return_dict)
    assert result["status"] == {0: "completed", 1: "failed"}


@pytest.mark.parametrize("return_dict", [False, True])
def test_last_task_without_a_result(return_dict):
    def build():
        team = _team()
        team.tasks[1].status = "completed"  # restored as done, so it does not run
        return team

    result = _both(build, return_dict)
    assert result["raw"] == {0: "OUT-first", 1: None}


@pytest.mark.parametrize("return_dict", [False, True])
def test_stopped_team(return_dict):
    def build():
        team = _team(first="dud", first_task={"on_error": "stop"})
        # The last task has an answer, which a stopped team must not return.
        team.tasks[1].status = "completed"
        team.tasks[1].result = TaskOutput(description="b", raw="EARLIER", agent="second")
        return team

    result = _both(build, return_dict)
    assert result["status"] == {0: "failed", 1: "completed"}
    assert result["raw"][1] == "EARLIER"


@pytest.mark.parametrize("return_dict", [False, True])
def test_hierarchical(monkeypatch, return_dict):
    def route(self, *args, **kwargs):
        for tid, task in self.tasks.items():
            if task.name != "manager_task" and task.status != "completed":
                return ManagerInstructions(task_id=tid, agent_name=task.agent.name, action="execute")
        return ManagerInstructions(task_id=0, agent_name="first", action="stop")

    async def aroute(self, *args, **kwargs):
        return route(self)

    monkeypatch.setattr(Process, "_get_manager_instructions_with_fallback", route)
    monkeypatch.setattr(Process, "_get_manager_instructions_with_fallback_async", aroute)

    result = _both(lambda: _team(process="hierarchical", manager_llm="gpt-4o-mini"), return_dict)
    if return_dict:
        assert result["raw"][1] == "OUT-second"
    else:
        assert result == "OUT-second"


@pytest.mark.parametrize("return_dict", [False, True])
def test_planning(monkeypatch, return_dict):
    events = []

    class _Emitter:
        """An observer with the ``enabled``/``emit`` pair the team looks for."""

        enabled = True
        emit = staticmethod(events.append)

    monkeypatch.setattr(trace_protocol, "_default_emitter", _Emitter())

    planners, teams = [], []

    def build():
        team, planner = _planning_team()
        teams.append(team)
        planners.append(planner)
        return team

    result = _both(build, return_dict)
    if return_dict:
        assert result["raw"] == {0: "OUT-second"}
    else:
        assert result == "OUT-second"

    assert planners[0].calls == planners[1].calls == [
        ("a AND b", ["first", "second"], ["a", "b"], None)
    ]
    for team, planner in zip(teams, planners):
        assert team._current_plan is planner.plan
    plans = [e for e in events if e.event_type == "plan_created"]
    assert [e.agent_name for e in plans] == ["PlanningAgent"] * 2
    assert plans[0].metadata == plans[1].metadata
    assert "only" in plans[0].metadata["plan"]


@pytest.mark.parametrize("is_async", [False, True])
def test_create_plan_stands_in_the_first_task_and_passes_verbose_only_if_taken(is_async):
    def create(team, **kwargs):
        if is_async:
            return asyncio.run(team._create_plan(**kwargs))
        return team._create_plan_sync(**kwargs)

    team, planner = _planning_team()
    assert create(team, context="ctx", verbose=True) is planner.plan
    assert planner.calls == [("a", ["first", "second"], ["a", "b"], "ctx")]
    assert team._current_plan is planner.plan
    assert team._todo_list.items[0].description == "only"

    seen = []

    class _VerbosePlanner(_Planner):
        def create_plan_sync(self, request, agents, tasks, context, verbose="absent"):
            seen.append(verbose)
            return self.plan

        async def create_plan(self, request, agents, tasks, context, verbose="absent"):
            return self.create_plan_sync(request, agents, tasks, context, verbose)

    verbose_planner = _VerbosePlanner()
    team._get_planning_agent = lambda: verbose_planner
    create(team, verbose=True)
    assert seen == [True]

    team._get_planning_agent = lambda: None
    assert create(team) is None
