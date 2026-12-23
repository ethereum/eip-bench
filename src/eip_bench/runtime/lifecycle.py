"""Process groups, bounded waits and the leftover sweep of scoring components (stdlib only: the full-node and devnet
drivers import it from the specs venv).

Every scoring component runs in a worker started in its own session (`eip_bench.plugins.protocol.run_component`). The worker gets
three variables, inherited by everything below it:

    EIPBENCH_COMPONENT_ID   the component run's id; every container and network a component starts carries it as the
                            label `eipbench.component=<id>` (`docker_labels()`)
    EIPBENCH_SWEEP_FILE     a JSON-lines file of what cannot be labelled: containers and images Hive names itself, and the
                            process groups of drivers and Hive dev servers (`register()`)
    EIPBENCH_IMAGES_FILE    a JSON-lines file of the Docker images the component built or started per row, each with its
                            image id and repo digests when it was used (`image_used()`): the row's provenance lists them

When the worker ends, however it ends (normal exit, cancellation, deadline, SIGKILL), `sweep()` removes what is left:
every labelled container and network, the registered containers / images, and the registered process groups that were
never reaped. Normal cleanup (`finally`, `__exit__`) still runs first: the worker turns SIGTERM into SystemExit
(`exit_on_sigterm`), and a child group gets SIGTERM, a grace period, then SIGKILL (`stop_group`).
"""
from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ENV_ID = "EIPBENCH_COMPONENT_ID"
ENV_SWEEP = "EIPBENCH_SWEEP_FILE"
ENV_IMAGES = "EIPBENCH_IMAGES_FILE"
LABEL = "eipbench.component"
GRACE_S = 15          # SIGTERM -> SIGKILL for a child group (drivers, Hive dev server)
DOCKER_TIMEOUT = 120  # one docker CLI call of the sweep / cleanup paths


def component_id() -> str | None:
    return os.environ.get(ENV_ID) or None


def docker_labels() -> list[str]:
    """`docker run` / `docker network create` arguments that tie the object to the running component (none outside a
    component). Also notes in the sweep file that the component uses Docker, so the sweep queries it."""
    cid = component_id()
    if not cid:
        return []
    register("docker", "labelled")
    return ["--label", f"{LABEL}={cid}"]


def register(kind: str, value: str | int) -> None:
    """Record something the sweep must remove if the component dies before its own cleanup: kind container | image |
    name_filter (docker ps name filter) | pgid | pgid_done | docker."""
    f = os.environ.get(ENV_SWEEP)
    if not f:
        return
    try:
        with open(f, "a") as fh:
            fh.write(json.dumps({"kind": kind, "value": value}) + "\n")
    except OSError:
        pass


# ------------------------------------------------------------------ the images a component used (row provenance)

_IMAGES_TRIES = 3                          # inspections of a tag that keep failing, per images file and process
_IMAGES_SEEN: dict[tuple[str, str], int] = {}   # (images file, tag) -> inspections, _IMAGES_TRIES once it has an id


def image_used(tag: str) -> None:
    """Record in the component's images file (EIPBENCH_IMAGES_FILE) that it built, or starts containers of, the Docker
    image `tag`, with the image's id and repo digests as they are now (runtime.provenance.image): the image the tag
    named when the row was scored, even if the tag is rebuilt or pulled again later, or removed with its attempt (Hive's
    client image). Once per tag and process (a failed inspection is tried again, up to _IMAGES_TRIES times). A no-op
    outside a component (no file), and never raises: provenance never stops a component."""
    f = os.environ.get(ENV_IMAGES)
    if not f or _IMAGES_SEEN.get((f, tag), 0) >= _IMAGES_TRIES:
        return
    try:
        from .provenance import image  # here, not at the top: the drivers import this module from the specs venv
        info = image(tag)
    except Exception as e:  # noqa: BLE001
        info = {"error": f"{type(e).__name__}: {e}"[:300]}
    _IMAGES_SEEN[(f, tag)] = _IMAGES_TRIES if "id" in info else _IMAGES_SEEN.get((f, tag), 0) + 1
    try:
        with open(f, "a") as fh:
            fh.write(json.dumps({"tag": tag, **info}) + "\n")
    except OSError:
        pass


def merge_images(into: dict, new: dict) -> dict:
    """Add `new` ({tag: {"id", "repo_digests"} | {"error"}}) to `into` and return it: a later record of a tag replaces
    an earlier one, except that an error never replaces an id."""
    for tag, info in new.items():
        if "id" in info or "id" not in into.get(tag, {}):
            into[tag] = info
    return into


def read_images(path: Path | None) -> dict[str, dict]:
    """{tag: {"id", "repo_digests"} | {"error"}} of a component's images file (`image_used`), in the order first
    used."""
    out: dict[str, dict] = {}
    for i in read_sweep_file(path):   # JSON lines, read as the sweep file is
        if isinstance(i, dict) and isinstance(tag := i.pop("tag", None), str):
            merge_images(out, {tag: i})
    return out


def exit_on_sigterm() -> None:
    """SIGTERM becomes SystemExit(143) in the main thread, so `finally` blocks and context managers clean up."""
    def handler(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # one exit; a second SIGTERM must not interrupt the cleanup
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, handler)


# ------------------------------------------------------------------ child process groups

def popen_group(argv, **kw) -> subprocess.Popen:
    """Popen in a new session (its own process group), registered for the sweep."""
    p = subprocess.Popen(argv, start_new_session=True, **kw)
    register("pgid", p.pid)
    return p


def _killpg(pgid: int, sig: int) -> bool:
    try:
        os.killpg(pgid, sig)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def stop_group(p: subprocess.Popen, grace: float = GRACE_S) -> None:
    """SIGTERM to p's group, `grace` seconds for it to exit, then SIGKILL to the group; p is reaped."""
    if p.poll() is None:
        _killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(grace)
        except subprocess.TimeoutExpired:
            pass
    _killpg(p.pid, signal.SIGKILL)   # the leader may be gone while its children still run
    try:
        p.wait(10)
    except subprocess.TimeoutExpired:
        pass
    register("pgid_done", p.pid)


def run_group(argv, *, timeout: float | None = None, grace: float = GRACE_S, input: bytes | str | None = None,
              **kw) -> subprocess.CompletedProcess:
    """subprocess.run(capture_output=True) in its own process group. On timeout, or when the caller is interrupted
    (SystemExit from SIGTERM), the whole group is stopped (stop_group) before the exception propagates."""
    kw.setdefault("stdout", subprocess.PIPE)
    kw.setdefault("stderr", subprocess.PIPE)
    if input is not None:
        kw["stdin"] = subprocess.PIPE
    p = popen_group(argv, **kw)
    try:
        out, err = p.communicate(input, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        stop_group(p, grace)
        try:
            out, err = p.communicate(timeout=10)
        except (subprocess.TimeoutExpired, ValueError):
            out, err = e.output, e.stderr
        raise subprocess.TimeoutExpired(argv, timeout, out, err) from None
    except BaseException:
        stop_group(p, grace)
        raise
    register("pgid_done", p.pid)
    return subprocess.CompletedProcess(argv, p.returncode, out, err)


# ------------------------------------------------------------------ cleanup that survives cancellation

async def finish_anyway(aw):
    """Await `aw` to its end even while the caller is being cancelled, and return its result. Inspect runs samples in
    anyio task groups, whose cancellation is re-delivered at every await: `asyncio.shield` alone then returned at once,
    the eval ended and the loop dropped the cleanup (2026-11-19: SIGTERM left an attempt and its container running).
    The work runs as its own task under a shielded anyio scope; any cancellation that still gets through is absorbed
    until the work is done (the caller re-raises its own CancelledError afterwards)."""
    import asyncio
    t = asyncio.ensure_future(aw)
    try:
        import anyio
        scope = anyio.CancelScope(shield=True)
    except ImportError:   # the specs venv has no anyio and never cancels this way
        import contextlib
        scope = contextlib.nullcontext()
    with scope:
        while not t.done():
            try:
                await asyncio.shield(t)
            except asyncio.CancelledError:
                continue
    return t.result()


# ------------------------------------------------------------------ bounded locks

def flock_wait(f, timeout: float, what: str = "lock", poll: float = 1.0) -> None:
    """Exclusive flock on the open file f, waiting at most `timeout` seconds (TimeoutError otherwise): a holder that is
    wedged must not block every other scorer forever."""
    end = time.monotonic() + timeout
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= end:
                raise TimeoutError(f"waited {timeout:.0f}s for {what}") from None
            time.sleep(poll)


# ------------------------------------------------------------------ sweep

def _docker(*a: str, timeout: float = DOCKER_TIMEOUT) -> str:
    try:
        r = subprocess.run(["docker", *a], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return r.stdout if r.returncode == 0 else ""


def read_sweep_file(path: Path | None) -> list[dict]:
    if not path:
        return []
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return []
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except ValueError:
            continue
    return out


def sweep(cid: str, sweep_file: Path | None = None) -> list[str]:
    """Remove what component run `cid` left behind (see the module doc). Returns what was removed / killed."""
    items = read_sweep_file(sweep_file)
    done = {i["value"] for i in items if i.get("kind") == "pgid_done"}
    gone: list[str] = []
    for i in items:
        if i.get("kind") == "pgid" and i["value"] not in done and _killpg(int(i["value"]), signal.SIGKILL):
            gone.append(f"pgid {i['value']}")
    if not any(i.get("kind") in ("docker", "container", "name_filter", "image") for i in items):
        return gone       # the component never touched Docker (nothing labelled, nothing registered)
    names = [i["value"] for i in items if i.get("kind") == "container"]
    for flt in {i["value"] for i in items if i.get("kind") == "name_filter"}:
        names += _docker("ps", "-aq", "--filter", f"name={flt}").split()
    names += _docker("ps", "-aq", "--filter", f"label={LABEL}={cid}").split()
    names = list(dict.fromkeys(names))
    if names:
        _docker("rm", "-f", *names, timeout=300)
        gone += [f"container {n}" for n in names]
    for net in _docker("network", "ls", "-q", "--filter", f"label={LABEL}={cid}").split():
        _docker("network", "rm", net)
        gone.append(f"network {net}")
    for img in {i["value"] for i in items if i.get("kind") == "image"}:
        if _docker("image", "inspect", "--format", "{{.Id}}", img).strip():
            _docker("rmi", "-f", img)
            gone.append(f"image {img}")
    return gone


def main(argv: list[str]) -> int:
    """python -m eip_bench.runtime.lifecycle sweep <component id> [sweep file]"""
    if len(argv) >= 3 and argv[1] == "sweep":
        for g in sweep(argv[2], Path(argv[3]) if len(argv) > 3 else None):
            print(g)
        return 0
    print(main.__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
