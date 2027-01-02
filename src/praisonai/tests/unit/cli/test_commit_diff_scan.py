"""``praisonai commit`` scans every added line of the staged diff."""

from __future__ import annotations

import shutil
import subprocess
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import praisonaiagents
import pytest
from praisonai.cli.legacy import subcommand_handlers

FLAGGED_LINE = "api_key = '" + "a" * 30 + "'\n"
FILLER = "value = 1\n" * 10_000  # about 100,000 characters


@pytest.mark.parametrize("filler", ["", FILLER], ids=["small", "large"])
def test_added_line_is_reported_for_any_diff_size(filler):
    diff = "".join(f"+{line}\n" for line in (filler + FLAGGED_LINE).splitlines())

    issues = subcommand_handlers._check_sensitive_content(None, diff, [])

    assert [(where, kind) for where, kind, _ in issues] == [("diff", "API Key")]


@pytest.mark.parametrize(
    ("setting", "filler"),
    [
        (None, FILLER),
        (("color.ui", "always"), ""),
        (("diff.external", "true"), ""),
    ],
    ids=["large-diff", "color-always", "external-diff"],
)
def test_auto_commit_stops_on_a_reported_line(tmp_path, monkeypatch, setting, filler):
    if not shutil.which("git"):
        pytest.skip("git is not installed")

    repo = tmp_path / "repo"
    repo.mkdir()
    # The user's own git settings for this run
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=repo, check=True, capture_output=True, text=True
        ).stdout

    git("init")
    git("config", "user.name", "t")
    git("config", "user.email", "t@example.com")
    git("commit", "--allow-empty", "-m", "initial")
    if setting:
        git("config", "--global", *setting)
    (repo / "settings.py").write_text(filler + FLAGGED_LINE, encoding="utf-8")
    monkeypatch.chdir(repo)

    agent = Mock()
    agent.return_value.chat.return_value = "chore: add settings"
    monkeypatch.setitem(praisonaiagents.__dict__, "Agent", agent)
    context = SimpleNamespace(args=SimpleNamespace(llm=None))
    context._check_sensitive_content = partial(
        subcommand_handlers._check_sensitive_content, context
    )

    subcommand_handlers.handle_commit_command(context, ["-a"])

    agent.assert_not_called()
    assert git("rev-list", "--count", "HEAD").strip() == "1"
