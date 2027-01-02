"""The LiteLLM request of the callers that fit it to GPT-6 Luna and to reasoning models."""
import json
import sys
from types import SimpleNamespace as NS

import pytest

from praisonaiagents.memory.memory import Memory

LUNA = {"reasoning_effort": "none", "allowed_openai_params": ["reasoning_effort"], "drop_params": True}


# Provider-prefixed names: a bare OpenAI name goes to OpenAIClient, not LiteLLM.
@pytest.mark.parametrize("model, extra", [
    ("openai/gpt-4o-mini", {"temperature": 0.3}),
    ("openai/o3-mini", {}),
    ("openai/gpt-5-mini", {}),
    ("openai/gpt-6-luna", {"temperature": 0.3, **LUNA}),
    ("openai/gpt-6-luna-2026-11-01", {"temperature": 0.3, **LUNA}),
])
def test_memory_quality_request(monkeypatch, tmp_path, model, extra):
    sent = []

    def completion(**params):
        sent.append(params)
        content = json.dumps({"completeness": 1, "relevance": 1, "clarity": 1, "accuracy": 1})
        return NS(choices=[NS(message=NS(content=content))])

    from praisonaiagents.memory import memory as module
    monkeypatch.setattr(module, "default_auxiliary_model", lambda llm: llm)
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(sys.modules, "litellm", NS(completion=completion, __spec__=object()))
    memory = Memory({"provider": "none", "short_db": str(tmp_path / "s.db"), "long_db": str(tmp_path / "l.db")})
    memory.calculate_quality_metrics("out", "expected", llm=model, custom_prompt="p")
    assert sent == [{"model": model, "messages": [{"role": "user", "content": "p"}],
                     "response_format": {"type": "json_object"}, **extra}]
