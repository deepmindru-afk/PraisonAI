"""The request that writes a recipe, for each kind of model and at the default temperature of the API."""
from types import SimpleNamespace as NS

import pytest

from praisonai_code.cli.features.recipe_creator import RecipeCreator

LUNA = {"reasoning_effort": "none", "allowed_openai_params": ["reasoning_effort"], "drop_params": True}


@pytest.mark.parametrize("temperature", [0.7, 1.0])
@pytest.mark.parametrize("model, options", [
    ("gpt-4o", {"max_tokens": 2000}),
    ("o3-mini", {"max_completion_tokens": 2000}),
    ("gpt-6-luna", {"max_completion_tokens": 2000, **LUNA}),
])
def test_request(monkeypatch, model, options, temperature):
    sent = []

    def completion(**params):
        sent.append(params)
        return NS(choices=[NS(message=NS(content="agents: {}\n"))])

    creator = RecipeCreator(model=model, temperature=temperature)
    monkeypatch.setattr(creator, "_get_litellm", lambda: NS(completion=completion))
    creator.generate_agents_yaml("Build a news summarizer")
    del sent[0]["messages"]
    if model != "o3-mini":
        options = {**options, "temperature": temperature}
    assert sent == [{"model": model, **options}]
