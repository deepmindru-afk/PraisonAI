"""A tool call that a retried task repeats gets the idempotency key of the first attempt."""

import asyncio
import contextlib
import contextvars
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.agent.durable import DurableRunContext, RepeatKeys, repeat_key
from praisonaiagents.config import ExecutionConfig
from praisonaiagents.runtime.journal import RunJournal

MODES = ["start", "astart"]
TEN, TWENTY = {"invoice": 7, "amount": 10}, {"invoice": 7, "amount": 20}


@pytest.fixture
def paid():
    return []


@pytest.fixture
def pay(paid):
    def pay(invoice: int, amount: int, idempotency_key: str = "") -> str:
        """Pay an invoice."""
        paid.append((amount, idempotency_key))
        return "paid"
    return pay


def _run(agent, mode, attempts=2, runs=1):
    """Run a task whose guardrail accepts only the last of ``attempts`` answers."""
    seen = []

    def check(output):
        seen.append(output)
        return len(seen) % attempts == 0, "Write more"

    for _ in range(runs):
        team = AgentTeam(agents=[agent], output="silent",
                         tasks=[Task(description="Pay invoice 7", agent=agent, guardrail=check, max_retries=5)])
        team.start() if mode == "start" else asyncio.run(team.astart())
    assert len(seen) == attempts * runs


class Scripted(Agent):
    """Makes the tool calls of ``script[n]`` in its n-th turn, without a model."""

    def turn(self, script):
        self.script = iter(script)
        return self

    def chat(self, *args, **kwargs):
        for call in next(self.script):
            self.execute_tool("pay", dict(call))
        return "done"

    async def achat(self, *args, **kwargs):
        for call in next(self.script):
            await self.execute_tool_async("pay", dict(call))
        return "done"


def _scripted(pay, *script):
    return Scripted(name="payer", instructions="x", tools=[pay], output="silent").turn(script)


@pytest.mark.parametrize("mode", MODES)
def test_equal_calls_keep_their_keys_and_differ_from_each_other(pay, paid, mode):
    _run(_scripted(pay, [TEN, TEN], [TEN, TEN], [TEN, TEN]), mode, attempts=3)
    first, second = paid[0], paid[1]
    assert first[1] and second[1] and first != second
    assert paid == [first, second] * 3


@pytest.mark.parametrize("mode", MODES)
def test_a_call_with_other_arguments_is_a_new_call(pay, paid, mode):
    _run(_scripted(pay, [TEN], [TWENTY, TEN]), mode)
    (_, first), (_, other), (_, again) = paid
    assert again == first != other


@pytest.mark.parametrize("mode", MODES)
def test_a_further_equal_call_gets_a_new_key(pay, paid, mode):
    _run(_scripted(pay, [TEN], [TEN, TEN]), mode)
    assert paid[1] == paid[0] != paid[2]


@pytest.mark.parametrize("mode", MODES)
def test_the_next_run_has_its_own_keys(pay, paid, mode):
    _run(_scripted(pay, [TEN], [TEN], [TEN], [TEN]), mode, runs=2)
    assert paid[0] == paid[1] != paid[2] == paid[3]


@pytest.mark.parametrize("mode", MODES)
def test_a_key_from_the_model_wins(pay, paid, mode):
    call = {**TEN, "idempotency_key": "mine"}
    _run(_scripted(pay, [call, call], [call]), mode)
    assert [key for _, key in paid] == ["mine"] * 3


def test_an_attempt_that_still_runs_does_not_take_a_key_from_the_next_one():
    task, late = RepeatKeys(), contextvars.copy_context()
    new = lambda: uuid4().hex  # noqa: E731

    def call():
        return repeat_key("pay", TEN, new)

    first_attempt = task.attempt()
    late.run(first_attempt.__enter__)
    first = late.run(call)
    with task.attempt():
        second_of_late = late.run(call)
        assert call() == first
        assert call() == second_of_late
    late.run(first_attempt.__exit__, None, None, None)


def test_outside_a_task_every_call_has_its_own_key(pay, paid):
    agent = Agent(name="payer", instructions="x", tools=[pay], output="silent")
    agent.execute_tool("pay", dict(TEN))
    asyncio.run(agent.execute_tool_async("pay", dict(TEN)))
    assert paid[0][1] and paid[1][1] and paid[0] != paid[1]


@pytest.fixture
def model():
    """A model server that asks for two equal payments and answers once it has their results."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["content-length"])))
            message, end = {"role": "assistant", "content": "done"}, "stop"
            if req["messages"][-1]["role"] != "tool":
                calls = [{"id": f"call-{len(req['messages'])}-{i}", "type": "function",
                          "function": {"name": "pay", "arguments": json.dumps(TEN)}} for i in range(2)]
                message, end = {"role": "assistant", "content": None, "tool_calls": calls}, "tool_calls"
            body = json.dumps({
                "id": "x", "object": "chat.completion", "created": 1, "model": req["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": end}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ["openai", "litellm"])
@pytest.mark.parametrize("durable", [False, True], ids=["plain", "durable"])
def test_whole_turns_on_every_route(model, pay, paid, tmp_path, monkeypatch, mode, route, durable):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_BASE_URL", model)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    llm = "gpt-4o-mini"
    if route == "litellm":
        pytest.importorskip("litellm")
        llm = {"model": "openai/local", "base_url": model, "api_key": "sk-local-fake"}
    agent = Agent(name="payer", instructions="x", llm=llm, tools=[pay], output="silent",
                  execution=ExecutionConfig(durable=True) if durable else None)
    _run(agent, mode)
    assert len(paid) == 4
    assert paid[0][1] and paid[0] != paid[1]
    assert paid[2:] == paid[:2]


# A team with a session keeps the keys of an unfinished task over a crash.


class Crash(BaseException):
    """The process dies: nothing in the run handles it."""


@pytest.fixture
def sessions(tmp_path, monkeypatch):
    """A session store in ``tmp_path``, read anew from disk by each use, as by a new process."""
    from praisonaiagents.session import store

    monkeypatch.setattr(store, "get_default_session_store",
                        lambda: store.DefaultSessionStore(session_dir=str(tmp_path / "sessions")))
    return tmp_path / "sessions"


def _paying_team(agent, *descriptions, **options):
    return AgentTeam(agents=[agent], output="silent", **options,
                     tasks=[Task(description=d, agent=agent) for d in descriptions or ["Pay invoice 7"]])


def _go(team, mode):
    return team.start() if mode == "start" else asyncio.run(team.astart())


def _die(team, mode):
    with pytest.raises(Crash):
        _go(team, mode)


def _dying_pay(paid, calls_before_death, asynchronous=False):
    """A payment tool that takes the money and then dies on its ``calls_before_death``-th call."""
    left = [calls_before_death]

    def book(amount, key):
        paid.append((amount, key))
        left[0] -= 1
        if left[0] == 0:
            raise Crash()
        return "paid"

    if asynchronous:
        async def pay(invoice: int, amount: int, idempotency_key: str = "") -> str:
            """Pay an invoice."""
            return book(amount, idempotency_key)
    else:
        def pay(invoice: int, amount: int, idempotency_key: str = "") -> str:
            """Pay an invoice."""
            return book(amount, idempotency_key)
    return pay


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync-tool", "async-tool"])
@pytest.mark.parametrize("durable", [False, True], ids=["plain", "durable"])
def test_a_resumed_team_gives_the_unfinished_task_its_keys_again(
        model, paid, sessions, tmp_path, monkeypatch, mode, asynchronous, durable):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_BASE_URL", model)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")

    def team(calls_before_death):
        agent = Agent(name="payer", instructions="x", llm="gpt-4o-mini", output="silent",
                      tools=[_dying_pay(paid, calls_before_death, asynchronous)],
                      execution=ExecutionConfig(durable=True) if durable else None)
        team = _paying_team(agent)
        team.restore_session_state("s")
        return team

    _die(team(2), mode)
    _go(team(0), mode)
    assert len(paid) == 4
    assert paid[0][1] and paid[0] != paid[1]
    assert paid[2:] == paid[:2]


@pytest.mark.parametrize("mode", MODES)
def test_keys_saved_with_a_checkpoint_in_mid_run(paid, sessions, mode):
    """The checkpoint of the first task is the first time the team learns of its session."""
    first = _scripted(_dying_pay(paid, 2), [TEN], [TWENTY])
    team = _paying_team(first, "Pay invoice 7", "Pay it again")
    team.on_task_complete = lambda task, output: team.save_session_state("s")
    _die(team, mode)

    resumed = _paying_team(_scripted(_dying_pay(paid, 0), [TWENTY]), "Pay invoice 7", "Pay it again")
    assert resumed.restore_session_state("s")
    _go(resumed, mode)
    assert [amount for amount, _ in paid] == [10, 20, 20]
    assert paid[2] == paid[1]


@pytest.mark.parametrize("mode", MODES)
def test_a_changed_task_set_gets_new_keys(paid, sessions, mode):
    for calls_before_death, description in [(1, "Pay invoice 7"), (0, "Pay invoice 8")]:
        team = _paying_team(_scripted(_dying_pay(paid, calls_before_death), [TEN]), description)
        team.restore_session_state("s")
        _die(team, mode) if calls_before_death else _go(team, mode)
    assert paid[0] != paid[1]


@pytest.mark.parametrize("mode", MODES)
def test_a_run_that_restores_nothing_gets_new_keys(paid, sessions, mode):
    pay = _dying_pay(paid, 1)
    team = _paying_team(_scripted(pay, [TEN], [TEN], [TEN]))
    team.restore_session_state("s")
    _die(team, mode)
    _go(team, mode)  # the same object again, without a restore
    _go(_paying_team(_scripted(pay, [TEN])), mode)  # another team, without a session
    assert len({key for _, key in paid}) == 3


@pytest.mark.parametrize("mode", MODES)
def test_a_finished_run_leaves_no_keys_to_the_next_one(paid, sessions, mode):
    """Without a checkpoint the next run does the task again; that is not the same payment."""
    for _ in range(3):
        team = _paying_team(_scripted(_dying_pay(paid, 0), [TEN]))
        team.restore_session_state("s")
        _go(team, mode)
    assert len({key for _, key in paid}) == 3


@pytest.mark.parametrize("mode", MODES)
def test_a_failed_task_of_a_saved_run_keeps_its_keys(paid, sessions, mode):
    for _ in range(2):
        agent = _scripted(_dying_pay(paid, 0), [TEN])
        team = AgentTeam(agents=[agent], output="silent", tasks=[
            Task(description="Pay invoice 7", agent=agent, max_retries=0,
                 guardrail=lambda output: (False, "no"))])
        team.restore_session_state("s")
        with contextlib.suppress(Exception):
            _go(team, mode)
        assert team.save_session_state("s")
    assert len(paid) == 2 and paid[0] == paid[1]


def test_a_task_that_a_workflow_runs_again_gets_new_keys(paid, sessions):
    team = _paying_team(_scripted(_dying_pay(paid, 0), [TEN], [TEN]))
    team.restore_session_state("s")
    for _ in range(2):
        team.tasks[0].status = "not started"  # as a loop in a workflow does
        team.run_task(0)
    assert paid[0] != paid[1]


@pytest.mark.parametrize("mode", MODES)
def test_a_team_without_a_session_writes_nothing(paid, sessions, mode):
    _go(_paying_team(_scripted(_dying_pay(paid, 0), [TEN])), mode)
    assert paid[0][1] and not sessions.exists()


def test_a_checkpoint_without_keys_still_restores(paid, sessions):
    from praisonaiagents.session import store

    source = _paying_team(_scripted(_dying_pay(paid, 0)))
    source.set_state("k", "v")
    source.tasks[0].status = "completed"
    store.get_default_session_store().update_session_metadata(
        "old", team_session_state=source._team_state_payload("old"))
    team = _paying_team(_scripted(_dying_pay(paid, 0)))
    assert team.restore_session_state("old")
    assert team.get_state("k") == "v" and team.tasks[0].status == "completed"


def test_a_resumed_durable_run_does_not_give_a_journalled_key_to_a_new_call(tmp_path):
    """The resumed model has the first result, so a call equal to it is a second one."""
    journal, keys = RunJournal(str(tmp_path / "journal.db")), []

    def tool(name, arguments, tool_call_id=None, idempotency_key=None):
        keys.append(idempotency_key)
        return "paid"

    for replaying, call_id in [(False, "a"), (True, "b")]:
        run = DurableRunContext(journal, "run", replaying=replaying)
        with RepeatKeys(["base", "0", 0]).attempt():
            run.wrap_sync(tool)("pay", dict(TEN), call_id)
    journal.close()
    assert keys[0] and keys[0] != keys[1]
