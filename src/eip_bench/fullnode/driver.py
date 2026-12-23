"""Run full-node cases against one candidate image. Runs in the specs venv (needs EEST for txs).

    python driver.py --image IMG --eels-src DIR --task-cases <task dir>/verifiers/fullnode.py
                     [--client geth|nethermind] [--state-retention recent] --out out.json CASE [CASE ...]

Only the given task's cases are loaded (cases.load_task, by file path); this directory (the shared testkit: cases,
node, headctl, ...) is on sys.path for them.

Per case: fresh node -> case body (explicit expectations) -> EELS replay of every block the node built or imported,
a tree when the case forked (oracle.py with PYTHONPATH=DIR) -> receipts cross-check of the canonical ones (eels.check).
Writes {case: {"pass", "detail", "blocks", "seconds", ...}}. A case the harness could not judge (its setup data, docker,
the EELS oracle failed) has "harness_error": true; the scorer then reports no score for the run. A case that needs a
client-specific API the node's client does not have (node.NotApplicable: a geth RPC extension, a geth flag with no
equivalent) has "not_applicable": true and "pass": null; the scorer leaves it out of the score.
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import eels  # noqa: E402
import node  # noqa: E402
from cases import Fail, HarnessFail, load_task, resolve  # noqa: E402
from node import BuildError, DockerError, Node, NotApplicable  # noqa: E402

CASE_TIMEOUT = 300
# The EELS replay after the case is the harness's own oracle work (pure-Python EVM): blocks full of gas-burning loops
# (windowed-basefee builds four ~10.5M-gas burners per block to move the fee) take minutes to replay on a fast core and
# several times that on a loaded scoring host. It has its own budget, not the case's CASE_TIMEOUT: a replay over the
# case budget said nothing about the candidate, yet made every such case "could not judge" (no score for the run).
REPLAY_TIMEOUT = 1800


class CaseTimeout(Exception):
    pass


def _alarm(*_):
    raise CaseTimeout(f"case exceeded {CASE_TIMEOUT}s")


def oracle_of(n: Node, extra: dict, eels_src: str):
    """() -> EELS replay of n.blocks (with the case's extra oracle inputs), cached until n.blocks changes. The oracle
    process is bounded by REPLAY_TIMEOUT (eels.OracleError past it)."""
    cache: dict = {}

    def run() -> dict:
        key = tuple(b["hash"] for b in n.blocks)
        if cache.get("key") != key:
            cache["res"] = eels.replay({**n.eels_input(), **extra}, eels_src, timeout=REPLAY_TIMEOUT)
            cache["key"] = key
        return cache["res"]
    return run


def run_case(name: str, image: str, eels_src: str) -> dict:
    c = resolve(name)
    out: dict = {"pass": False, "detail": "", "blocks": 0, "seconds": 0.0}

    def harness(what: str, e: BaseException) -> dict:
        out.update(harness_error=True, detail=f"{what}: {type(e).__name__}: {str(e)[-800:]}")
        return out

    def not_applicable(e: BaseException) -> dict:
        out.update(**{"pass": None, "not_applicable": True, "detail": f"not applicable on {node.CLIENT}: {e}"})
        return out
    try:
        alloc = c.alloc_fn() if c.alloc_fn else c.alloc
    except Exception as e:  # noqa: BLE001   (the case's own data is missing / corrupt)
        return harness("case setup", e)
    n = Node(image, alloc, extra_flags=c.flags, **c.node_kw)
    n.oracle = oracle_of(n, c.eels, eels_src)
    n.eels_src = eels_src
    t0 = time.time()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(CASE_TIMEOUT)
    try:
        try:
            n.start()
        except NotApplicable as e:
            return not_applicable(e)
        except DockerError as e:
            return harness("node did not start", e)
        except Exception as e:  # noqa: BLE001
            out["detail"] = f"node did not start: {str(e)[-800:]}"
            return out
        try:
            out["detail"] = c.body(n) or ""
            out["pass"] = True
        except NotApplicable as e:
            return not_applicable(e)
        except Fail as e:
            out["detail"] = f"expectation: {e}"
        except BuildError as e:
            out["detail"] = f"block building: {e}"
        except CaseTimeout as e:
            out["detail"] = str(e)
        except (DockerError, HarnessFail, eels.OracleError) as e:     # harness / 2nd node / case's own EELS replay
            return harness("case", e)
        except Exception as e:  # noqa: BLE001
            out["detail"] = f"{type(e).__name__}: {str(e)[:800]}"
            out["trace"] = traceback.format_exc()[-1500:]
        if not n.running():
            out["pass"] = False
            out["detail"] = ("OOM-killed; " if n.oom_killed() else "node died; ") + out["detail"]
            out["log_tail"] = n.logs()[-2000:]
            return out
        out["blocks"] = len(n.blocks)
        if not n.blocks:
            return out
        signal.alarm(0)               # the replay is bounded by REPLAY_TIMEOUT (oracle_of), not by the case's alarm
        try:
            res = n.oracle()
        except eels.OracleError as e:
            return harness("EELS replay", e)
        signal.alarm(CASE_TIMEOUT)    # the receipts cross-check queries the node
        try:
            bad = eels.check(res, n.blocks, n.rpc)
        except Exception as e:  # noqa: BLE001   (the node's RPC failed or timed out)
            bad = f"receipt check error: {type(e).__name__}: {str(e)[:500]}"
        if bad:
            out["pass"] = False
            out["detail"] = f"{bad}; case: {out['detail']}"
        return out
    finally:
        signal.alarm(0)
        out["seconds"] = round(time.time() - t0, 1)
        n.stop()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--eels-src", required=True)
    ap.add_argument("--task-cases", required=True, help="the task's verifiers/fullnode.py (or the task dir)")
    ap.add_argument("--client", default="geth", help="the node's client role (fullnode/node_role.py)")
    ap.add_argument("--state-retention", default="", help="every node's state retention (noderole RETENTION; the "
                    "task's fullnode.json state_retention)")
    ap.add_argument("--out", required=True)
    ap.add_argument("cases", nargs="+")
    a = ap.parse_args()

    def on_term(signum, frame):   # a killed scorer (cancellation, deadline): run_case's finally stops the node
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, on_term)
    node.CLIENT = a.client
    node.STATE_RETENTION = a.state_retention
    load_task(a.task_cases)
    res = {}
    for name in a.cases:
        res[name] = run_case(name, a.image, a.eels_src)
        v = res[name]["pass"]
        print(f"{name}: {'N/A' if v is None else 'PASS' if v else 'FAIL'} {res[name]['detail'][:300]}", flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
