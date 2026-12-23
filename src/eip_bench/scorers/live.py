"""Unified host-side live-verifier scorer (`live`): shared driver runner, Docker cleanup,
verdict classification, and single entry point across live EL-node (`fullnode`) and live EL+CL devnet
(`pair`) backends.

The two execution backends keep their distinct runtime mechanics:
  - `el_node` (`fullnode/driver.py`): fresh per-case isolated EL container, synthetic clock,
    per-case genesis alloc/flags/node_kw, EELS replay after each case (`fullnode` + `rpc` plugins).
  - `devnet` (`pair/driver.py`): one live real-time EL+CL+Validator devnet per task,
    `PRE -> POST -> FINAL -> SYNC` phases, engine proxy, base-client start-failure control,
    EELS / pyspec replay (`pair` plugin).

All outer host orchestration — `task_groups` lookup, gated image build, `run_id`-labelled
subprocess execution via `lifecycle.run_group`, guaranteed Docker cleanup, `harness_error` /
`Inconclusive` / `not_applicable` / crash classification, and traceback formatting — lives here once.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from eip_bench.config import REPO, SPECS_PY
from eip_bench.errors import HarnessError
from eip_bench.runtime import lifecycle

EL_DRIVER = REPO / "src/eip_bench/fullnode/driver.py"
NODE_RUN_ENV = "EIPBENCH_FULLNODE_RUN"
NODE_RUN_LABEL = "eipbench.fullnode.run"


@dataclass
class LiveResult:
    """Normalized result returned by `score_live` across all live-verifier backends."""
    kind: str
    per_item: dict[str, bool]
    details: dict[str, dict]
    score: float
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)
    not_applicable: list[str] = field(default_factory=list)


def traceback_tail(stderr: str, limit: int = 300) -> str:
    """The end of the last Python traceback in `stderr`, short enough to survive the plugin worker's cut of an error
    message to its first 500 characters: the exception line first, then the innermost harness frames it went through
    (`devnet.py:425 beacon_api < devnet.py:476 wait_slot < driver.py:96 run`). Text without a traceback: its last
    `limit` characters."""
    lines = stderr.rstrip().splitlines()
    starts = [i for i, ln in enumerate(lines) if ln.startswith("Traceback (most recent call last):")]
    if not starts:
        return stderr.strip()[-limit:]
    block = lines[starts[-1] + 1:]
    exc = next((ln.strip() for ln in reversed(block) if ln.strip() and not ln.startswith(" ")), "")
    frames = []
    for ln in block:
        m = re.match(r'\s*File "([^"]+)", line (\d+), in (\S+)', ln)
        if m and ("eip_bench" in m.group(1) or "/tasks/" in m.group(1)):
            frames.append(f"{Path(m.group(1)).name}:{m.group(2)} {m.group(3)}")
    where = " < ".join(reversed(frames[-5:]))
    return (exc[:limit] + (f" (at {where})" if where else ""))[:limit + 160]


def eels_src(tree: str) -> Path:
    """Reference EELS sources from the same verified tree as EEST."""
    from ..workspace.specs import EL, spec_tree
    return spec_tree(EL, tree) / "src"


def cleanup_docker_by_label(label_filter: str) -> list[str]:
    """Remove all Docker containers and networks matching `label=<label_filter>`."""
    gone: list[str] = []
    for ls, rm in ((("ps", "-aq"), ("rm", "-f")), (("network", "ls", "-q"), ("network", "rm"))):
        try:
            ids = subprocess.run(["docker", *ls, "--filter", f"label={label_filter}"], capture_output=True,
                                 text=True, timeout=120).stdout.split()
            if ids:
                subprocess.run(["docker", *rm, *ids], capture_output=True, timeout=300)
                gone += ids
        except (OSError, subprocess.TimeoutExpired):
            pass
    return gone


def remove_el_nodes(run_id: str) -> list[str]:
    """Remove the EL node containers and networks of one driver run (label NODE_RUN_LABEL=run_id)."""
    return cleanup_docker_by_label(f"{NODE_RUN_LABEL}={run_id}")


def ensure_geth_image(candidate_dir: str | Path, *, label: str = "") -> str:
    """Build or reuse the cached Linux geth Docker image for a gated candidate tree.
    Compile failures raise CandidateBuildError (scores 0); Docker/infrastructure failures raise HarnessError."""
    src = Path(candidate_dir)
    if (src / "geth/go.mod").exists():
        src = src / "geth"
    from eip_bench.devnet.image_build import ensure_image
    image, _, _ = ensure_image("geth", src)
    return image


def run_driver_process(
    cmd_fn: Callable[[Path], list[str]],
    *,
    prefix: str,
    timeout: int,
    timeout_msg: str,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    cleanup: Callable[[], Any] | None = None,
    unreadable_label: str | None = None,
    mkstemp: Callable = tempfile.mkstemp,
    run_group: Callable = lifecycle.run_group,
) -> tuple[subprocess.CompletedProcess, dict]:
    """Execute a live-verifier driver subprocess in its own process group, reading its JSON `--out` file and
    guaranteeing temp-file unlink and Docker resource cleanup in `finally`."""
    fd, tmp_path = mkstemp(prefix=prefix, suffix=".json")
    try:
        os.close(fd)
    except OSError:
        pass
    out = Path(tmp_path)
    try:
        r = run_group(cmd_fn(out), text=True, timeout=timeout, env=env, **({"cwd": cwd} if cwd is not None else {}))
        data = json.loads(out.read_text() or "{}")
    except subprocess.TimeoutExpired:
        raise HarnessError(timeout_msg) from None
    except Exception as e:  # noqa: BLE001
        if unreadable_label:
            raise HarnessError(f"{unreadable_label}: {type(e).__name__}: {e}"[:3000]) from e
        raise
    finally:
        out.unlink(missing_ok=True)
        if cleanup is not None:
            cleanup()
    return r, data


def load_verifier_module(path: Path, mod_name: str, alias_name: str, alias_mod: Any) -> None:
    """Import task verifier module `path` while aliasing `alias_name` to prevent double-import registry splits."""
    sys.modules[alias_name] = alias_mod
    if not path.is_file():
        raise HarnessError(f"no verifier module at {path}")
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise HarnessError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)


def exec_registered_cases(
    registry: dict[str, Any],
    names: list[str],
    ctx: Any,
    *,
    fail_exc: type[Exception],
    item_label: str = "case",
) -> dict[str, dict]:
    """Execute registered verifier cases/scenarios in order and return `{name: {pass, detail, seconds[, harness_error]}}`."""
    results: dict[str, dict] = {}
    for name in names:
        if name not in registry:
            results[name] = {"pass": False, "harness_error": True,
                             "detail": f"unregistered {item_label} {name!r}", "seconds": 0.0}
            continue
        t0 = time.time()
        try:
            det = registry[name].fn(ctx) or ""
            results[name] = {"pass": True, "detail": str(det)[:2000], "seconds": round(time.time() - t0, 2)}
        except fail_exc as e:
            results[name] = {"pass": False, "detail": str(e)[:2500], "seconds": round(time.time() - t0, 2)}
        except HarnessError as e:
            results[name] = {"pass": False, "harness_error": True, "detail": str(e)[:2500],
                             "seconds": round(time.time() - t0, 2)}
        except Exception as e:  # noqa: BLE001
            results[name] = {"pass": False,
                             "detail": f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1000:]}"[:2500],
                             "seconds": round(time.time() - t0, 2)}
    return results


def run_cl_verifier_driver(
    label: str,
    cmd_fn: Callable[[Path, str], list[str]],
    names: list[str],
    *,
    prefix: str,
    timeout: int,
    cleanup_fn: Callable[[str], Any],
    result_keys: tuple[str, ...] = ("scenarios", "cases", "checks"),
) -> tuple[dict[str, bool], dict[str, dict]]:
    """Run a CL/devnet verifier driver subprocess, clean up its Docker resources, and validate results."""
    run_id = secrets.token_hex(3)
    src_dir = str(REPO / "src")
    py_path = f"{src_dir}{os.pathsep}{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else src_dir
    r, data = run_driver_process(
        lambda out: cmd_fn(out, run_id),
        prefix=prefix,
        timeout=timeout,
        timeout_msg=f"{label} driver exceeded {timeout}s",
        env={**os.environ, "PYTHONPATH": py_path, "EIPBENCH_MND_DRIVER_RUN": run_id},
        cwd=str(REPO),
        cleanup=lambda: cleanup_fn(run_id),
        unreadable_label=f"{label} driver produced no readable result",
    )
    sc = next((data[k] for k in result_keys if data.get(k)), {})
    harness = [n for n, v in sc.items() if isinstance(v, dict) and v.get("harness_error")]
    if harness:
        raise HarnessError(f"{label} harness error in {harness}: {sc[harness[0]].get('detail', '')[:800]}")
    missing = [n for n in names if n not in sc]
    if missing:
        raise HarnessError(f"{label} driver (rc={r.returncode}) missing results for {missing[:5]}: {r.stderr[-1500:]}")
    per = {n: bool(sc[n].get("pass")) for n in names}
    return per, sc


def run_el_driver(
    image: str,
    cases_file: Path,
    names: list[str],
    tree_id: str,
    timeout: int,
    *,
    label: str = "fullnode",
    prefix: str = "fn-res-",
    client: str = "geth",
    retention: str = "",
    eels_src_fn: Callable[[str], Path] = eels_src,
    remove_nodes_fn: Callable[[str], Any] = remove_el_nodes,
    run_group_fn: Callable = lifecycle.run_group,
) -> dict:
    """Run EL-node cases (`fullnode/driver.py` in the specs venv) and validate harness errors / missing verdicts."""
    run_id = secrets.token_hex(6)
    eels_dir = str(eels_src_fn(tree_id))

    def cmd(out: Path) -> list[str]:
        return [
            str(SPECS_PY), str(EL_DRIVER), "--image", image, "--eels-src", eels_dir,
            "--task-cases", str(cases_file), "--out", str(out),
            *(["--client", client] if client != "geth" else []),
            *(["--state-retention", retention] if retention else []),
            *names,
        ]

    r, details = run_driver_process(
        cmd,
        prefix=prefix,
        timeout=timeout,
        timeout_msg=f"{label} driver exceeded {timeout}s (killed; its node containers removed)",
        env={**os.environ, NODE_RUN_ENV: run_id},
        cleanup=lambda: remove_nodes_fn(run_id),
        run_group=run_group_fn,
    )
    harness = sorted(n for n, d in details.items() if d.get("harness_error"))
    if harness:
        raise HarnessError(f"{label}: the harness could not judge {harness}: {details[harness[0]].get('detail', '')[-800:]}")
    missing = [n for n in names if n not in details]
    if missing:
        raise HarnessError(f"{label} driver (rc={r.returncode}) produced no result for {missing[:5]}: {r.stderr[-1500:]}")
    if r.returncode:
        details["_driver_error"] = r.stderr[-3000:]
    return details


def judge_el_results(details: dict, names: list[str], image: str, tree_id: str, client: str) -> tuple[dict[str, bool], list[str], dict]:
    """Compute `(per_test, not_applicable, extra)` from `run_el_driver` output."""
    extra: dict[str, Any] = {"image": image, "eels_tree": tree_id}
    if client != "geth":
        extra["client"] = client
    if "_driver_error" in details:
        extra["driver_error"] = details.pop("_driver_error")
    na = [n for n in names if details[n].get("not_applicable")]
    per = {n: bool(details[n].get("pass")) for n in names if n not in na}
    return per, na, extra


def judge_pair_results(
    details: dict[str, dict],
    names: list[str],
    r: subprocess.CompletedProcess,
    *,
    fail_inconclusive: set[str] = frozenset(),
) -> tuple[dict[str, bool], dict[str, str]]:
    """Validate `pair/driver.py` scenario outputs: raises `HarnessError` on harness errors or crashed drivers,
    returns `(per_scenario, inconclusive_as_fail)`."""
    harness = sorted(n for n, v in details.items() if v.get("harness_error"))
    as_fail = {
        n: str(details[n].get("detail"))[:1500]
        for n in harness
        if n in fail_inconclusive and str(details[n].get("detail") or "").startswith("Inconclusive:")
    }
    harness = [n for n in harness if n not in as_fail]
    if harness:
        raise HarnessError(f"pair scenarios {harness} could not be judged: {str(details[harness[0]].get('detail'))[:1200]}")
    missing = [n for n in names if n not in details]
    if missing and (r.returncode or not details):
        print(f"[pair] driver stderr tail:\n{r.stderr[-4000:]}", file=sys.stderr, flush=True)
        raise HarnessError(f"pair driver crashed (exit {r.returncode}) before {missing[:5]}: {traceback_tail(r.stderr)}")
    per = {n: bool(details.get(n, {}).get("pass")) and n not in as_fail for n in names}
    return per, as_fail


def score_live(kind: str, run_dir: str | Path | None, task: str, **kw: Any) -> LiveResult:
    """Unified entry point for all live-verifier backends (`fullnode`, `pair`)."""
    if kind == "fullnode":
        from eip_bench.scorers.fullnode import score_fullnode
        r = score_fullnode(run_dir, task, **kw)
        return LiveResult("fullnode", r.per_test, r.details, r.score, r.seconds, r.extra, r.not_applicable)
    if kind == "pair":
        from eip_bench.scorers.devnet import score_pair
        r = score_pair(run_dir, task, **kw)
        return LiveResult("pair", r.per_scenario, r.details, r.score, r.seconds, r.extra)
    raise ValueError(f"unknown live verifier kind {kind!r} (expected 'fullnode' or 'pair')")
