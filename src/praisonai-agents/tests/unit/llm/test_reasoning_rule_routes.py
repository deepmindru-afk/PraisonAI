"""The LiteLLM route and the native OpenAI route apply one reasoning-model rule."""

import pytest

from praisonaiagents.llm.llm import LLM
from praisonaiagents.llm.openai_client import _normalize_chat_params

MESSAGES = [{"role": "user", "content": "hi"}]
TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}]
MODELS = ("gpt-4o", "o3-mini", "gpt-5-mini", "gpt-6-luna", "openai/gpt-6-luna")
OPTIONS = {
    "nothing": {},
    "temperature 0.3": {"temperature": 0.3},
    "temperature 1.0": {"temperature": 1.0},
    "top_p": {"top_p": 0.5},
    "logprobs": {"logprobs": True},
    "top_logprobs": {"top_logprobs": 2},
    "max_tokens": {"max_tokens": 10},
    "both limits": {"max_tokens": 10, "max_completion_tokens": 20},
    "effort": {"reasoning_effort": "high"},
    "effort in extra_body": {"extra_body": {"reasoning_effort": "high"}},
}
COMPARED = (
    "temperature", "top_p", "presence_penalty", "frequency_penalty", "logit_bias",
    "logprobs", "top_logprobs", "max_tokens", "max_completion_tokens",
    "reasoning_effort", "extra_body",
)


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """Keep the developer's files, key and server address out of the built requests."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def _rule(params):
    return {key: params[key] for key in COMPARED if key in params}


def _differs(model, name, tools):
    """Where the LiteLLM route differs from the shared rule."""
    # Not part of the rule: LiteLLM's route drops an effort the model has no control for.
    return model == "gpt-4o" and name == "effort"


@pytest.mark.parametrize("tools", [False, True], ids=["alone", "with tools"])
@pytest.mark.parametrize("name", OPTIONS)
@pytest.mark.parametrize("model", MODELS)
def test_routes_agree(model, name, tools):
    options = dict(OPTIONS[name], **({"tools": TOOLS} if tools else {}))
    litellm_route = _rule(LLM(model=model)._build_completion_params(messages=MESSAGES, **options))
    shared = _rule(_normalize_chat_params({"model": model, "messages": MESSAGES, **options}))
    if _differs(model, name, tools):
        assert litellm_route != shared
    else:
        assert litellm_route == shared


@pytest.mark.parametrize("model", MODELS)
def test_litellm_route_keeps_a_tool_choice_for_a_tool_added_later(model, monkeypatch):
    """The web fetch tool is added after the rule, so a caller's choice must survive it."""
    llm = LLM(model=model, web_fetch=True)
    monkeypatch.setattr(llm, "_supports_web_fetch", lambda: True)
    params = llm._build_completion_params(messages=MESSAGES, tool_choice="required")
    assert params["tool_choice"] == "required"


def _routes(model, **options):
    """The params both routes send."""
    return (
        LLM(model=model)._build_completion_params(messages=MESSAGES, **options),
        _normalize_chat_params({"model": model, "messages": MESSAGES, **options}),
    )


def test_luna_keeps_top_logprobs_with_reasoning_off():
    # Comparing the routes alone would not notice the shared rule dropping it.
    for params in _routes("gpt-6-luna", top_logprobs=2):
        assert (params["top_logprobs"], params["reasoning_effort"]) == (2, "none")


def test_luna_does_not_override_an_effort_set_in_extra_body():
    for params in _routes("gpt-6-luna", tools=TOOLS, extra_body={"reasoning_effort": "high"}):
        assert "reasoning_effort" not in params
        assert params["extra_body"] == {"reasoning_effort": "high"}
