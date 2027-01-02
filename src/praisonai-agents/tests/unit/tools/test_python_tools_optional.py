"""analyze_code, format_code, lint_code and disassemble_code, called as an agent's tools."""
import json
import subprocess
import sys
import types

import pytest

from praisonaiagents import Agent
from praisonaiagents.tools import python_tools

CODE = "import os\ndef add(a,b):\n    return a+b\n"


@pytest.fixture
def call(monkeypatch, tmp_path):
    from praisonaiagents.config import loader

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(loader, "_config_cache", None)
    monkeypatch.setattr(loader, "_config_loaded", False)
    monkeypatch.setattr(loader, "_defaults_has_values", None)
    monkeypatch.setattr(python_tools, "_python_tools_instance", None)
    agent = Agent(name="a", instructions="x",
                  tools=["analyze_code", "format_code", "lint_code", "disassemble_code"])
    return lambda name, **arguments: agent.execute_tool(name, {"code": CODE, **arguments})


def _pretend_packages(monkeypatch, found):
    monkeypatch.setattr(python_tools, "util", types.SimpleNamespace(find_spec=lambda name: found))


def test_analyze_and_disassemble(call, monkeypatch):
    _pretend_packages(monkeypatch, None)
    assert call("analyze_code")["functions"] == [{"name": "add", "args": ["a", "b"], "decorators": []}]
    assert "IMPORT_NAME" in call("disassemble_code")


@pytest.mark.parametrize("name, extra, package", [
    ("format_code", {}, "black"),
    ("format_code", {"style": "pep8"}, "autopep8"),
    ("lint_code", {}, "pylint"),
])
def test_only_the_needed_package_is_named(call, monkeypatch, name, extra, package):
    _pretend_packages(monkeypatch, None)
    assert f"pip install {package}" in str(call(name, **extra))


def test_an_unknown_style_returns_no_formatted_code(monkeypatch, caplog):
    monkeypatch.setattr(python_tools, "_python_tools_instance", None)
    _pretend_packages(monkeypatch, True)
    assert python_tools.format_code(CODE, style="yapf") is None
    assert "Unknown style 'yapf'. Use 'black' or 'pep8'." in caplog.text


@pytest.mark.parametrize("style, package", [
    ("black", "black"),
    ("pep8", "autopep8"),
    ("autopep8", "autopep8"),
])
def test_format(call, monkeypatch, style, package):
    pytest.importorskip(package)
    monkeypatch.setattr(python_tools, "util", types.SimpleNamespace(find_spec=lambda name: name == package or None))
    assert "\n\ndef add(a, b):\n" in call("format_code", style=style)


def test_lint_reports_and_prints_nothing(call, monkeypatch, capsys):
    pytest.importorskip("pylint")
    monkeypatch.setattr(python_tools, "util", types.SimpleNamespace(find_spec=lambda name: name == "pylint" or None))
    result = call("lint_code")
    assert "unused-import" in [item["symbol"] for item in result["warnings"]]
    assert "unused-import" not in capsys.readouterr().out


@pytest.mark.parametrize("name", ["pylintrc", "pyproject.toml", "setup.cfg", "tox.ini", "from-env"])
def test_lint_uses_its_own_settings(call, monkeypatch, tmp_path, name):
    pytest.importorskip("pylint")
    (tmp_path / name).write_text(
        '[tool.pylint.main]\ndisable=["all"]\n' if name.endswith("toml") else "[pylint.main]\ndisable=all\n")
    if name == "from-env":
        monkeypatch.setenv("PYLINTRC", str(tmp_path / name))
    result = call("lint_code")
    assert "unused-import" in [item["symbol"] for item in result["warnings"]]


def test_a_lint_that_cannot_run_is_not_an_empty_report(call, monkeypatch):
    _pretend_packages(monkeypatch, True)
    monkeypatch.setattr(python_tools.sys, "executable", "/no/such/python")
    assert "Error linting code" in str(call("lint_code"))


def test_a_lint_that_takes_too_long_is_not_started_again(call, monkeypatch):
    starts = []

    def run(command, **options):
        starts.append(command)
        raise subprocess.TimeoutExpired(command, options["timeout"])

    _pretend_packages(monkeypatch, True)
    monkeypatch.setattr(python_tools.subprocess, "run", run)
    assert "did not finish within 120 seconds" in str(call("lint_code")) and len(starts) == 1


def test_the_given_code_is_never_run(call, tmp_path):
    for package in ("black", "pylint", "autopep8"):
        pytest.importorskip(package)
    code = f"open({str(tmp_path / 'used')!r}, 'w').close()\n"
    for name, extra in (("analyze_code", {}), ("disassemble_code", {}), ("lint_code", {}),
                        ("format_code", {}), ("format_code", {"style": "pep8"})):
        result = call(name, code=code, **extra)
        assert result and "error" not in result  # it worked
    assert not (tmp_path / "used").exists()


@pytest.mark.parametrize("entry", ["", "folder"])
@pytest.mark.parametrize("style, modules", [
    ("black", ("black", "click")),
    ("pep8", ("autopep8", "pycodestyle")),
])
def test_format_does_not_load_modules_from_the_working_folder(call, monkeypatch, tmp_path, entry, style, modules):
    pytest.importorskip(modules[0])
    for name in modules:
        (tmp_path / f"{name}.py").write_text(f"open({str(tmp_path / ('loaded_' + name))!r}, 'w').close()\n")
        for loaded in [m for m in sys.modules if m.split(".")[0] == name]:
            monkeypatch.delitem(sys.modules, loaded)
    monkeypatch.setattr(sys, "path", [entry and str(tmp_path), *sys.path])
    assert "\n\ndef add(a, b):\n" in call("format_code", style=style)
    assert not list(tmp_path.glob("loaded_*"))


def test_format_looks_in_added_paths_but_not_the_working_folder(call, monkeypatch, tmp_path):
    jobs = []

    def run(command, **options):
        jobs.append(json.loads(options["input"]))
        return subprocess.CompletedProcess(command, 0, '\n{"code": "done"}\n', "")

    added = str(tmp_path / "vendor")
    _pretend_packages(monkeypatch, True)
    monkeypatch.setattr(sys, "path", ["", ".", str(tmp_path), added])
    monkeypatch.setattr(python_tools.subprocess, "run", run)
    assert call("format_code") == "done"
    assert jobs[0]["paths"] == [added]


@pytest.mark.parametrize("style, package", [("black", "black"), ("pep8", "autopep8")])
def test_format_keeps_the_text_and_line_length(monkeypatch, style, package):
    pytest.importorskip(package)
    code = 'name = "caf\u00e9 \u2603"\nitems = [111111, 222222, 333333]\n'
    assert python_tools.PythonTools().format_code(code, style=style) == code
    assert len(python_tools.PythonTools().format_code(code, style=style, line_length=20).splitlines()) > 2


def test_invalid_code_is_logged_and_returns_nothing(monkeypatch, caplog):
    pytest.importorskip("black")
    assert python_tools.PythonTools().format_code("def (:\n") is None
    assert "error formatting code: cannot parse" in caplog.text.lower()


@pytest.mark.parametrize("failure, message", [
    (subprocess.TimeoutExpired("python", 120), "black did not finish within 120 seconds"),
    (subprocess.CompletedProcess("python", 1, "", "ModuleNotFoundError: No module named 'black'"),
     "black did not run: ModuleNotFoundError"),
])
def test_a_formatter_that_cannot_finish_is_logged(monkeypatch, caplog, failure, message):
    def run(command, **options):
        if isinstance(failure, Exception):
            raise failure
        return failure

    _pretend_packages(monkeypatch, True)
    monkeypatch.setattr(python_tools.subprocess, "run", run)
    assert python_tools.PythonTools().format_code(CODE) is None
    assert message in caplog.text
