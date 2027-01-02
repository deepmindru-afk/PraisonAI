"""Rehearse pypi-release.yml on this machine. Nothing is published, pushed or fetched.

Every `run:` step runs in a temporary copy of the release files. uv, git, gh, curl, date
and sleep are stand-ins that only write down how they were called. So is urllib in the
Python of a step: _release_lib.py asks PyPI through it.

    python release_rehearsal.py --against origin/main
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
WORKFLOW = ".github/workflows/pypi-release.yml"
# Taken from the compared commit, so a change of them is rehearsed as well.
SCRIPTS = (
    ".github/scripts/wait-for-pypi.sh",
    ".github/scripts/release-package.sh",
    "src/praisonai/scripts/_release_lib.py",
)
SMALL = ("code", "bot", "train", "browser", "mcp", "sandbox", "deploy")
KEYS = ("agents", *SMALL, "wrapper")
FILES = (
    "src/praisonai/praisonai/version.py", "src/praisonai/pyproject.toml", "src/praisonai-agents/pyproject.toml",
    *(f"src/praisonai-{key}/{name}" for key in SMALL for name in (
        "pyproject.toml", "README.md", f"praisonai_{key}/" + ("__init__.py" if key == "code" else "_version.py"))),
)

STAND_IN = r'''#!/bin/sh
name=$(basename "$0")
case "$name" in
  sleep) echo $(( $(cat "$REHEARSAL/clock") + $1 )) > "$REHEARSAL/clock"; exit 0 ;;
  date) cat "$REHEARSAL/clock"; exit 0 ;;
esac
echo "$name $* @${PWD#"$GITHUB_WORKSPACE"}" >> "$REHEARSAL/calls"
case "$name $*" in
  "uv publish"*) python "$REHEARSAL/pypi.py" "$PWD" ;;
  curl*pypi.org*)
    for word in "$@"; do case "$word" in https://pypi.org/*) url=$word ;; esac; done
    [ "$(python "$REHEARSAL/pypi.py" "$url")" = 200 ] || exit 22
    cat "$REHEARSAL/body" ;;
  "git diff --cached --quiet"*|"git rev-parse"*) exit 1 ;;
esac
exit 0
'''

# A stand-in for PyPI: "uv publish" adds the version of a folder, curl and urllib ask for a URL.
PYPI = r'''import json, os, re, sys
from pathlib import Path
home = Path(os.environ["REHEARSAL"])
state = json.loads((home / "pypi.json").read_text())
what, body = sys.argv[1], "{}"
if not what.startswith("https:"):
    folder = Path(what)
    text = (folder / "pyproject.toml").read_text()
    name = re.search(r'^name = "(.+?)"', text, re.M)[1].lower()
    found = re.search(r'^version = "(.+?)"', text, re.M) or re.search(
        r'"(.+)"', (folder / "praisonai/version.py").read_text())
    state["published"].append(f"{name}/{found[1]}")
    state["behind"][name] = state["index_lag"]
else:
    exact = re.fullmatch(r"https://pypi.org/pypi/(.+)/(.+)/json", what)
    if exact:
        status = 200 if f"{exact[1]}/{exact[2]}" in state["published"] else 404
        status = 503 if exact[1] == state["outage"] else status
    else:
        name, status = what.rstrip("/").split("/")[-1], 200
        behind = state["behind"].get(name, 0)
        state["behind"][name] = behind - 1
        known = [entry.split("/")[1] for entry in state["published"] if entry.split("/")[0] == name]
        body = json.dumps({"versions": known if behind <= 0 else []})
    print(status)
(home / "body").write_text(body)
(home / "pypi.json").write_text(json.dumps(state))
'''

# Loaded by every Python of a step (sitecustomize): urllib asks the stand-in, and there is no network.
FETCH = r'''import io, os, socket, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path
home = Path(os.environ["REHEARSAL"])

def urlopen(request, *args, **kwargs):
    url = getattr(request, "full_url", request)
    with open(home / "calls", "a") as calls:
        print("urllib", url, file=calls)
    asked = subprocess.run([sys.executable, home / "pypi.py", url], capture_output=True, text=True, check=True)
    if int(asked.stdout) != 200:
        raise urllib.error.HTTPError(url, int(asked.stdout), "stand-in", {}, None)
    return io.BytesIO((home / "body").read_bytes())

def sleep(seconds):
    clock = home / "clock"
    clock.write_text(str(int(clock.read_text()) + int(seconds)))

def refuse(*args, **kwargs):
    raise OSError("the rehearsal has no network")

urllib.request.urlopen, time.sleep = urlopen, sleep
socket.getaddrinfo = socket.create_connection = socket.socket.connect = refuse
'''

# bump_and_release.py asks PyPI itself, so only its options and its version file are rehearsed.
WRAPPER = r'''import os, sys
from pathlib import Path
with open(os.environ["REHEARSAL"] + "/calls", "a") as calls:
    print("bump_and_release.py", *sys.argv[1:], file=calls)
Path("src/praisonai/praisonai/version.py").write_text(f'__version__ = "{sys.argv[1]}"\n')
'''


def source(ref, path):
    """Text of a file in the working tree (no ref) or in a commit; None if it is not there."""
    if ref is None:
        return (REPO / path).read_text() if (REPO / path).exists() else None
    shown = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=REPO, capture_output=True, text=True)
    return shown.stdout if shown.returncode == 0 else None


def rehearse(ref, inputs, published=(), index_lag=0, outage=""):
    """Return one entry per `run:` step: name, exit code, outputs, calls, printed text, files."""
    job = yaml.safe_load(source(ref, WORKFLOW))["jobs"]["release"]
    values = {"bump": "patch", "dry_run": False, "only": "all", "source": "manual", "trigger_sha": ""}
    values |= {f"skip_{key}": False for key in KEYS} | {f"{key}_version": "" for key in KEYS} | inputs
    steps, record, failed = {}, [], False

    def look(path):
        found = {"inputs": values, "steps": steps}
        for part in path.split("."):
            found = found.get(part, "") if isinstance(found, dict) else ""
        return found

    def fill(text):
        def one(match):
            expression = match[1].strip()
            if expression.startswith("toJSON("):
                return json.dumps(look(expression[7:-1]))
            if re.fullmatch(r"(inputs|steps)\.[\w.-]+", expression):
                value = look(expression)
                return str(value).lower() if isinstance(value, bool) else str(value)
            return "stand-in"
        return re.sub(r"\$\{\{(.*?)\}\}", one, str(text), flags=re.S)

    def wanted(condition):
        condition = re.sub(r"\$\{\{|\}\}", "", condition)
        if failed and "cancelled()" not in condition:
            return False
        condition = condition.replace("!cancelled()", "True").replace("&&", " and ").replace("||", " or ")
        condition = re.sub(r"\b(inputs|steps)\.[\w.-]+", lambda match: repr(look(match[0])), condition)
        return bool(eval(" ".join(re.sub(r"\btrue\b", "True", condition).split())))

    with tempfile.TemporaryDirectory() as folder:
        root, home, programs = (Path(folder) / name for name in ("repo", "home", "bin"))
        home.mkdir()
        programs.mkdir()
        texts = {path: source(None, path) for path in FILES} | {path: source(ref, path) for path in SCRIPTS}
        texts["src/praisonai/scripts/bump_and_release.py"] = WRAPPER
        texts[".github/scripts/smoke-pypi-wheel.sh"] = 'echo "smoke $* @$PWD" >> "$REHEARSAL/calls"\n'
        for path, text in texts.items():
            if text is not None:
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text(text)
        for name in ("curl", "uv", "git", "gh", "sleep", "date"):
            (programs / name).write_text(STAND_IN)
            (programs / name).chmod(0o755)
        for name in ("python", "python3"):
            (programs / name).symlink_to(sys.executable)
        (home / "sitecustomize.py").write_text(FETCH)
        (home / "clock").write_text("0")
        (home / "pypi.py").write_text(PYPI)
        (home / "pypi.json").write_text(json.dumps(
            {"published": list(published), "behind": {}, "index_lag": index_lag, "outage": outage}))

        for step in job["steps"]:
            name, key = step.get("name"), step.get("id")
            if "run" not in step or name == "Publish to MCP Registry":
                steps |= {key: {"outcome": "success", "outputs": {}}} if key else {}
                continue
            if not wanted(str(step.get("if", "True"))):
                record.append([name, "skipped"])
                continue
            for file in ("output", "env", "calls"):
                (home / file).write_text("")
            # No variable of the caller gets in: no token, no key.
            env = {
                "PATH": f"{programs}:/usr/bin:/bin", "HOME": str(home), "REHEARSAL": str(home), "PYTHONPATH": str(home),
                "GITHUB_WORKSPACE": str(root), "GITHUB_OUTPUT": str(home / "output"), "GITHUB_ENV": str(home / "env"),
                **{key: fill(value) for key, value in (job.get("env", {}) | step.get("env", {})).items()},
            }
            done = subprocess.run(["bash", "-e", "-c", fill(step["run"])], env=env, capture_output=True, text=True,
                                  cwd=root / step.get("working-directory", "."), timeout=120)
            output = (home / "output").read_text()
            failed = failed or done.returncode != 0
            if key:
                steps[key] = {"outcome": "failure" if done.returncode else "success",
                              "outputs": dict(line.split("=", 1) for line in output.splitlines())}
            record.append([name, done.returncode, output, (home / "calls").read_text().replace(folder, ""),
                           done.stdout.replace(folder, ""), {path: (root / path).read_text() for path in FILES}])
    return record


def cases():
    def pypi(key):
        return {"agents": "praisonaiagents", "wrapper": "praisonai"}.get(key, f"praisonai-{key}")

    plain = rehearse(None, {"dry_run": True})
    outputs = dict(line.split("=", 1) for line in next(s[2] for s in plain if "agents_version=" in str(s[2:3])).splitlines())
    released = {key: f"{pypi(key)}/{outputs[f'{key}_version']}" for key in KEYS}
    yield {}, {}
    for bump in ("patch", "minor", "major"):
        yield {"dry_run": True, "bump": bump}, {}
    yield {"code_version": "9.0.0", "wrapper_version": "9.0.0", "bump": "minor"}, {}
    yield {"agents_version": "1.x"}, {}
    yield {}, {"index_lag": 2}
    yield {}, {"index_lag": 50}
    yield {}, {"outage": "praisonai-mcp"}
    yield {}, {"published": list(released.values())}
    for key in KEYS:
        yield {"dry_run": True, "only": key}, {}
        yield {"only": key}, {}
        yield {f"skip_{key}": True}, {}
        yield {}, {"published": [released[key]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--against", required=True, metavar="REF", help="commit with the release workflow to compare")
    ref = parser.parse_args().against
    parts, different, total = ("exit code", "outputs", "commands", "printed text", "files"), 0, 0
    for total, (inputs, pypi) in enumerate(cases(), 1):
        old, new = rehearse(ref, inputs, **pypi), rehearse(None, inputs, **pypi)
        names = [step[0] for step in old], [step[0] for step in new]
        found = [] if names[0] == names[1] else [f"steps: {names}"]
        found += [f"{a[0]}: {part}\n  old: {x!r}\n  new: {y!r}" for a, b in zip(old, new)
                  for part, x, y in zip(parts, a[1:], b[1:]) if x != y]
        if found:
            different += 1
            print(f"DIFFERENT {inputs} {pypi}", *found, sep="\n")
    print(f"{total} cases, {different} different")
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main())
