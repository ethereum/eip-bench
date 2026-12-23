"""What a failed scoring step or agent run says about the MACHINE rather than the candidate (issue #27; stdlib only).

A host crash, a Docker VM restart or a killed process must never be scored as a model failure. Three rules:

* Docker daemon errors (`docker_error`): "No such exec instance", "Cannot connect to the Docker daemon", a container
  that is gone or no longer running, OCI runtime errors, a connection to the daemon cut (EOF). None of them can come
  from a candidate: the scoring containers have no Docker inside.
* A killed process (`killed`): `go test`'s "signal: killed" line (the test binary got SIGKILL: the OOM killer of a
  starved host, or the VM going down), cargo's "(signal: 9, SIGKILL", xargs' "terminated by signal 9", exit 137,
  OOMKilled.
* A failed test run with no failing test, no crash and no compile error in its output (`unexplained_failure`): the
  run was cut from outside (2026-11-19: `go test` killed after 18-25 min with only `ok` lines in its output). A panic,
  a crash or a compile error IS evidence against the candidate and keeps the failure.

Explicit evidence against the candidate (`explicit_failure`: a named failing test, a panic, a compile error) outweighs
the first two: a test that fails and logs its child's "exit status 137", or candidate output that prints a daemon
error, stays the candidate's. A test timeout is not explicit (a starved host times tests out).

`classify_failure(text, kind)` combines them: the infra reason of a failed run, or None when it is the candidate's.
`container_problem(name)` asks Docker whether a scoring container is still alive (after a failed `docker exec`).
Callers turn a reason into a HarnessError (`errors.py`: the component's `infra_error`, rescored, never a 0).
"""
from __future__ import annotations

import json
import re
import subprocess

DOCKER_ERROR = re.compile(
    r"Error response from daemon|No such exec instance|No such container|Cannot connect to the Docker daemon"
    r"|Is the docker daemon running|error during connect|OCI runtime \w+ failed|failed to create shim task"
    r"|[Cc]ontainer [0-9a-zA-Z_.-]+ is not running|docker\.sock: connect: |connection to the docker daemon",
    re.I)
KILLED = re.compile(
    r"^signal: killed\s*$|\(signal: 9, SIGKILL|terminated by signal (?:9|KILL)\b|\bOOMKilled\b"
    r"|\bexit (?:code|status) (?:137|-9)\b",
    re.M)
# Evidence that a failed test run failed because of the code under test (a failing test, a crash, a compile error).
FAILURE = {
    "go": re.compile(
        r"^\s*--- FAIL|^FAIL\b|^panic: |^fatal error: |\[(?:build|setup) failed\]|^# \S|\.go:\d+(?::\d+)?: "
        r"|^go: |can't load package|no required module|cannot find (?:package|module)|build constraints exclude"
        r"|is not in (?:GOROOT|std)|test timed out after|DATA RACE",
        re.M),
    "cargo": re.compile(
        r"^test .+ \.\.\. FAILED|test result: FAILED|^failures:|panicked at|^error(?:\[E\d+\])?: |could not compile"
        r"|^error: test failed|stack overflow|SIGSEGV|SIGABRT|SIGILL|SIGBUS|^thread '.*' has overflowed",
        re.M),
    "dotnet": re.compile(
        r"\berror (?:CS|MSB|NU|NETSDK)\d+|Build FAILED|^\s*failed \S|\[FAIL\]|^\s*Failed \S|Stack overflow"
        r"|Unhandled exception|test host process crashed|Test Run Aborted|test run was aborted",
        re.M | re.I),
}
# The part of that evidence that outweighs a Docker error or a killed process in the same output: a named failing test,
# a panic (not a test timeout) or a compile error with its source position.
EXPLICIT = {
    "go": re.compile(r"^\s*--- FAIL: \S|^panic: (?!test timed out)|\.go:\d+:\d+: ", re.M),
    "cargo": re.compile(r"^test \S.* \.\.\. FAILED|panicked at|^error\[E\d+\]: |^error: .+\n\s*--> \S", re.M),
    "dotnet": re.compile(r"\berror CS\d+|\[FAIL\]|^\s*[Ff]ailed (?!to\b|with\b)\S", re.M),
}


def docker_error(text: str) -> str | None:
    """The Docker daemon error line in `text`, else None."""
    m = DOCKER_ERROR.search(text or "")
    if not m:
        return None
    s = (text or "").rfind("\n", 0, m.start()) + 1
    e = (text or "").find("\n", m.end())
    return (text or "")[s:e if e >= 0 else None].strip()[:300]


def killed(text: str) -> str | None:
    """The killed-process line in `text` (SIGKILL, exit 137, OOMKilled), else None."""
    m = KILLED.search(text or "")
    return m.group(0).strip() if m else None


def infra_evidence(text: str) -> str | None:
    """A Docker error or a killed process in `text`: why a failure there is the machine's, else None."""
    if hit := docker_error(text):
        return f"docker error: {hit}"
    if hit := killed(text):
        return f"process killed: {hit}"
    return None


def unexplained_failure(text: str, kind: str) -> bool:
    """A failed `kind` test run (go | cargo | dotnet) whose output names no failing test, crash or compile error."""
    return not FAILURE[kind].search(text or "")


def explicit_failure(text: str, kind: str) -> bool:
    """`text` (a failed `kind` run) names a failing test, a panic or a compile error (EXPLICIT[kind])."""
    return bool(EXPLICIT[kind].search(text or ""))


def classify_failure(text: str, kind: str | None = None) -> str | None:
    """Why a FAILED run (`text` = its stdout + stderr) is an infra failure, else None (the candidate's failure).
    `kind` (go | cargo | dotnet): explicit evidence against the candidate (explicit_failure) outweighs a Docker
    error or a killed process, and a failure with no failing test / crash / compile error at all is infra. None: only
    Docker errors and killed processes."""
    if kind and explicit_failure(text, kind):
        return None
    if hit := infra_evidence(text):
        return hit
    if kind and unexplained_failure(text, kind):
        return f"{kind} build/test failed with no failing test, crash or compile error in its output (cut from outside)"
    return None


def container_problem(name: str, timeout: float = 60) -> str | None:
    """Why scoring container `name` cannot have run a command to the end: gone, stopped (OOM-killed or not), or
    Docker unreachable. None while it is running."""
    try:
        r = subprocess.run(["docker", "inspect", "-f", "{{json .State}}", name], capture_output=True, text=True,
                           timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"docker inspect of {name} failed: {e}"
    if r.returncode:
        return f"container {name} is gone: {(r.stderr or r.stdout).strip()[-200:]}"
    try:
        st = json.loads(r.stdout)
    except ValueError:
        return None
    if not st.get("Running", True):
        return (f"container {name} stopped (exit {st.get('ExitCode')}, {st.get('Status')}"
                + (", OOM-killed)" if st.get("OOMKilled") else ")"))
    return None


def check_exec(container: str, rc: int, output: str) -> None:
    """After a `docker exec` in scoring container `container`: a failure whose output is a Docker daemon error, or
    after which the container is gone or stopped, raises HarnessError (the command never ran to its end)."""
    if not rc:
        return
    if why := docker_error(output[-4000:]) or container_problem(container):
        from .errors import HarnessError
        raise HarnessError(f"scoring container {container}: docker exec failed (rc={rc}): {why}")
