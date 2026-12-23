"""Run one scoring component in its own process and write its result as JSON.

    python -m eip_bench.plugins.worker <component> <run dir> <task> <out.json> [json kwargs]

Components block and keep process-global state (Hive's EEST choice, the pinned Go toolchain), so the Inspect process
runs each one here (eip_bench.plugins.protocol.run_component). A CandidateError (invalid patch or compile failure)
becomes a 0-score result with the task's fixed denominator; a HarnessError, or any other exception, becomes the
component's `infra_error` (no score, rescore), never a candidate failure. No out file at all means the worker died:
also infra.

SIGTERM (cancellation, the component's deadline: run_component) becomes SystemExit, so every `finally` / `__exit__`
below runs its cleanup (containers, Hive, drivers) and no result is written.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

from ..errors import CandidateError, HarnessError, infra_result


def run(name: str, run_dir: Path, task: str, kw: dict):
    from . import components as C
    return getattr(C, name)(run_dir, task, **kw)


def candidate_fail_result(name: str, task: str, msg: str) -> dict:
    """A component's 0-score result when the candidate's patch or code fails to apply/build (CandidateError).
    Uses the task's fixed denominator from tests.json so summary/infra_components counts it as a candidate 0."""
    from ..config import task_tests
    try:
        totals = task_tests(task)
    except Exception:  # noqa: BLE001
        totals = {}
    if name == "direct":
        n = totals.get("direct", 0)
        return {"score": 0.0, "passed": 0, "total": n, "failed": ["build_failed"], "by_kind": {}, "build_error": msg}
    if name == "hive":
        n = totals.get("hive", 0)
        return {"score": 0.0, "passed": 0, "total": n, "failed_groups": ["build_failed"], "build_error": msg}
    if name == "fullnode":
        out: dict[str, dict | None] = {}
        for part in ("fullnode", "rpc"):
            n = totals.get(part)
            out[part] = ({"score": 0.0, "n": n, "passed": 0, "failed": ["build_failed"], "build_error": msg}
                         if n is not None else None)
        return out
    return {"score": 0.0, "n": totals.get(name, 0), "passed": 0, "failed": ["build_failed"], "build_error": msg}


def clip(msg: str, n: int = 500) -> str:
    """At most n chars of an infra error: its head (what failed) and its tail. A driver's error ends with its stderr,
    whose last line is the exception, so the head alone (the first frames of the traceback) never says what broke."""
    if len(msg) <= n:
        return msg
    head = n * 2 // 5
    return msg[:head] + " … " + msg[-(n - head - 3):]


def main() -> None:
    name, run_dir, task, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    kw = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
    from ..runtime.lifecycle import exit_on_sigterm
    from ..runtime.preflight import pin_docker_host, pin_go
    exit_on_sigterm()
    pin_go()
    pin_docker_host()
    try:
        res = run(name, run_dir, task, kw)
    except CandidateError as e:
        traceback.print_exc()
        # the END of a build log names its error (cargo's "error[E..]" / "could not compile" come last): keep the tail
        res = candidate_fail_result(name, task, str(e)[-1500:])
    except Exception as e:  # noqa: BLE001  HarnessError or a crash: the harness failed, never the candidate
        traceback.print_exc()
        msg = clip(str(e) if isinstance(e, HarnessError) else f"{type(e).__name__}: {e}")
        res = infra_result(name, msg)
        from ..clients import ClientNotSupported
        if isinstance(e, ClientNotSupported):   # no adapter hook for the run's client yet: infra, never a 0
            res["not_supported"] = e.client
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.replace(out)


if __name__ == "__main__":
    main()
