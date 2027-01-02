"""The request of ``check_api_key_valid`` for each kind of model."""
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from praisonai_browser.diagnostics import check_api_key_valid


@pytest.mark.parametrize("model, options", [
    ("gpt-4o", {"max_tokens": 5}),
    ("o3-mini", {"max_completion_tokens": 16}),
    ("gpt-6-luna", {"max_completion_tokens": 16, "reasoning_effort": "none",
                    "allowed_openai_params": ["reasoning_effort"]}),
])
def test_request(model, options):
    sent = []

    def completion(**params):
        sent.append(params)
        return NS(choices=[NS(message=NS(content="ok"))])

    with patch.dict("sys.modules", {"litellm": NS(completion=completion)}):
        check_api_key_valid(model)
    assert sent == [{"model": model, "messages": [{"role": "user", "content": "Say 'ok'"}], **options}]
