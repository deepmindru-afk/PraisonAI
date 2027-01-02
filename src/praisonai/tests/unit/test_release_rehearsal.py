"""What a run of pypi-release.yml does, with stand-ins for PyPI and every publishing tool."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from release_rehearsal import FILES, REPO, rehearse, source  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the stand-ins need a POSIX shell")

PACKAGES = (
    ("agents", "praisonaiagents", "src/praisonai-agents"),
    *((key, f"praisonai-{key}", f"src/praisonai-{key}")
      for key in ("code", "bot", "train", "browser", "mcp", "sandbox", "deploy")),
    ("wrapper", "praisonai", "src/praisonai"),
)


def calls(step):
    return step[3].splitlines() if len(step) > 2 else []


def published_folders(record):
    return [call.rsplit("@/", 1)[1] for step in record for call in calls(step) if call.startswith("uv publish")]


def by_name(record, name):
    return next(step for step in record if step[0] == name)


@pytest.fixture(scope="module")
def full_release():
    return rehearse(None, {})


def planned_versions(record):
    output = by_name(record, "Compute release versions")[2]
    return dict(line.split("=", 1) for line in output.splitlines())


def test_full_release_publishes_in_order_and_waits_for_each(full_release):
    assert [step for step in full_release if len(step) > 2 and step[1] != 0] == []
    assert published_folders(full_release) == [folder for _, _, folder in PACKAGES]
    for _, name, _ in PACKAGES:
        asked = [call for call in calls(by_name(full_release, f"Wait for {name} on PyPI")) if call.startswith("curl")]
        assert len(asked) == 2
        assert f"https://pypi.org/pypi/{name}/" in asked[0]
        assert f"https://pypi.org/simple/{name}/" in asked[1]


def test_dry_run_calls_nothing_and_changes_no_file():
    record = rehearse(None, {"dry_run": True})
    assert [step for step in record if len(step) > 2 and step[1] != 0] == []
    publishing = ("uv", "gh", "curl", "urllib", "bump_and_release.py")
    assert [call for step in record for call in calls(step) if call.split()[0] in publishing] == []
    before = {path: source(None, path) for path in FILES}
    assert [step[0] for step in record if len(step) > 2 and step[5] != before] == []


def test_index_that_never_catches_up_stops_the_release():
    record = rehearse(None, {}, index_lag=50)
    assert by_name(record, "Wait for praisonaiagents on PyPI")[1] == 1
    assert published_folders(record) == ["src/praisonai-agents"]


def test_versions_already_on_pypi_are_not_published_again(full_release):
    versions = planned_versions(full_release)
    record = rehearse(None, {}, published=[f"{name}/{versions[f'{key}_version']}" for key, name, _ in PACKAGES])
    detect = by_name(record, "Detect existing PyPI versions")
    assert detect[1] == 0
    assert [call.split("/")[-3] for call in calls(detect)] == [name for _, name, _ in PACKAGES]
    assert published_folders(record) == []


def test_pypi_outage_stops_the_release_before_anything_is_published():
    record = rehearse(None, {}, outage="praisonai-mcp")
    detect = by_name(record, "Detect existing PyPI versions")
    assert detect[1] == 2
    assert sum("/praisonai-mcp/" in call for call in calls(detect)) == 3
    assert published_folders(record) == []


def test_every_waiting_step_runs_the_one_script():
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load((REPO / ".github/workflows/pypi-release.yml").read_text())
    runs = {step["name"]: step["run"] for step in workflow["jobs"]["release"]["steps"] if "run" in step}
    for key, name, _ in PACKAGES:
        assert runs[f"Wait for {name} on PyPI"] == (
            f'bash .github/scripts/wait-for-pypi.sh {name} "${{{{ steps.versions.outputs.{key}_version }}}}"'
        )
