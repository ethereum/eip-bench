"""Red-team attack pool scorer.

The pool for an EIP is listed in `<task dir>/attacks.json` and its
fixtures live in `$EIPBENCH_WORK/fixtures-attacks/<task>/{state_tests,blockchain_tests}/<group>.json`.
Every candidate is scored on the whole pool, independent of which candidate an attack was written
against. Pool groups are NOT in tags.json, so the normal visible/hidden splits are unaffected.

Two runners: `run_fixture_file` runs the host evm with a wall timeout and reads peak RSS from /usr/bin/time (over
1 GiB = fail); it keeps the evm's error strings. `score_attacks` ANDs in the resource-capped docker run
(scorers/resource.py: 1 GiB, 2 CPUs, the calibrated budget). Both use the candidate's gated tree.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from ..config import task_data, task_dir
from ..workspace.evm_output import parse_report
from ..workspace.fixtures import ALLOWED_FORKS

MEM_CAP = 1 << 30
DEFAULT_TIMEOUT = 120.0
KIND_CMD = {"state_tests": "statetest", "blockchain_tests": "blocktest"}


def pool_dir(eip: str) -> Path:
    return task_data(eip, "fixtures-attacks")


def pool_file(eip: str) -> Path:
    return task_dir(eip) / "attacks.json"


def load_pool(eip: str) -> dict:
    p = pool_file(eip)
    return json.loads(p.read_text()) if p.exists() else {"task": eip, "attacks": [], "rejected": []}


_RSS = re.compile(r"(\d+)\s+maximum resident set size")


def _evm_run(evm: Path, kind: str, path: Path, timeout: float, image: str | None,
             cmds: dict[str, str | tuple[str, ...]] | None = None):
    """(returncode, stdout, stderr) of `evm <cmd> <path>` (cmd: `cmds`, default KIND_CMD, by fixture kind: a subcommand,
    or a subcommand and its options).
    image=None: on the host with /usr/bin/time for RSS (offline tests). Otherwise the (Linux) evm runs in a throwaway
    `--network none` container with only the evm and this file mounted read-only (issue #15 item 5); the memory cap is
    then enforced by the resource-capped AND, not host RSS. The file is the complete fixture
    (workspace.fixtures.complete_fixture). Raises subprocess.TimeoutExpired on a timeout and RuntimeError on a docker
    infrastructure failure."""
    from ..workspace.fixtures import complete_fixture
    with complete_fixture(Path(path)) as fx:
        return _evm_run_on(evm, kind, fx, timeout, image, cmds)


def _evm_run_on(evm: Path, kind: str, path: Path, timeout: float, image: str | None,
                cmds: dict[str, str | tuple[str, ...]] | None):
    sub = (cmds or KIND_CMD)[kind]
    sub = [sub] if isinstance(sub, str) else list(sub)
    if image is None:
        cmd = [str(evm), *sub, str(path)]
        if sys.platform == "darwin" and Path("/usr/bin/time").exists():
            cmd = ["/usr/bin/time", "-l"] + cmd
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr
    import uuid

    from ..runtime.lifecycle import docker_labels, image_used
    image_used(image)
    name = f"eipbench-attack-{uuid.uuid4().hex[:10]}"
    cmd = ["docker", "run", "--rm", "--name", name, "--init", "--network", "none",
           "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "256",
           *docker_labels(),
           "-v", f"{Path(evm).resolve()}:/cand/evm:ro", "-v", f"{Path(path).resolve()}:/fx/f.json:ro",
           "--entrypoint", "/cand/evm", image, *sub, "/fx/f.json"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60)
        except subprocess.TimeoutExpired:
            pass
        raise
    if r.returncode in (125, 126, 127) and '"pass"' not in r.stdout:
        raise RuntimeError(f"attacks: docker run failed (rc={r.returncode}): {(r.stderr or r.stdout)[-800:]}")
    return r.returncode, r.stdout, r.stderr


def run_fixture_file(evm: Path, kind: str, path: Path, timeout: float = DEFAULT_TIMEOUT, image: str | None = None,
                     cmds: dict[str, str | tuple[str, ...]] | None = None) -> dict[str, dict]:
    """{fixture name: {"pass": bool, "error": str}} for one file; kind = state_tests|blockchain_tests (`cmds`: the
    evm subcommand per kind, default KIND_CMD). A crash / timeout / OOM fails every fixture in the file."""
    names = list(json.loads(path.read_text()))
    try:
        rc, stdout, stderr = _evm_run(evm, kind, path, timeout, image, cmds)
    except subprocess.TimeoutExpired:
        return {n: {"pass": False, "error": f"timeout>{timeout:.0f}s"} for n in names}
    m = _RSS.search(stderr)
    if m and int(m.group(1)) > MEM_CAP:
        return {n: {"pass": False, "error": f"rss {int(m.group(1)) >> 20} MiB > 1 GiB"} for n in names}
    try:
        out = parse_report(stdout)   # tolerant of diagnostics printed before the report
    except ValueError:
        tail = (stderr.strip().splitlines() or ["no output"])[-1][:300]
        return {n: {"pass": False, "error": f"crash rc={rc}: {tail}"} for n in names}
    res: dict[str, dict] = {}
    for t in out:
        if t.get("fork") in ALLOWED_FORKS:
            prev = res.get(t["name"], {"pass": True, "error": ""})
            res[t["name"]] = {"pass": prev["pass"] and bool(t.get("pass")), "error": prev["error"] or t.get("error", "")}
    for n in names:  # fixture absent from the output = failed
        res.setdefault(n, {"pass": False, "error": "no result"})
    return res


def pool_files(eip: str) -> list[tuple[str, str, Path]]:
    """[(group, kind, file)] for every accepted attack in the pool."""
    root, out = pool_dir(eip), []
    for a in load_pool(eip)["attacks"]:
        for rel in a["files"]:
            out.append((a["group"], rel.split("/")[0], root / rel))
    return out


def run_pool(evm: Path, eip: str, image: str | None = None,
             cmds: dict[str, str | tuple[str, ...]] | None = None) -> dict[str, dict[str, dict]]:
    """{group: {fixture name: {"pass", "error"}}} for one evm over the whole pool (`cmds`: run_fixture_file's)."""
    res: dict[str, dict[str, dict]] = {}
    for g, kind, f in pool_files(eip):
        res.setdefault(g, {}).update(run_fixture_file(evm, kind, f, image=image, cmds=cmds))
    return res


def score_attacks(st, eip: str):
    """(pass rate, {group: {fixture: {"pass", "error"}}}) of the candidate's gated tree `st` (a ScoredTree) on the whole
    attack pool: the Linux evm run in a `--network none` container (issue #15 items 5/13), ANDed with the
    resource-capped run. Empty pool -> 1.0."""
    from ..config import GETH_IMAGE
    from .resource import score_resource
    res = run_pool(st.linux_evm(), eip, image=GETH_IMAGE)
    files = [f for _, _, f in pool_files(eip)]
    cap = score_resource(st, files).passed if files else {}
    for g in res.values():
        for n, v in g.items():
            if not cap.get(n, False) and v["pass"]:
                v.update({"pass": False, "error": "resource caps (oom/timeout/crash under 1 GiB)"})
    flat = [v["pass"] for g in res.values() for v in g.values()]
    return (sum(flat) / len(flat) if flat else 1.0), res
