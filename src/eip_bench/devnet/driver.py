"""Run the pair scenarios of one task on one devnet. Specs-venv python, PYTHONPATH=<repo>/src.

    python -m eip_bench.devnet.driver --eip x7 (--el-role JSON | --geth-image G) (--cl-role JSON | --prysm-image P)
        [--genesis-prysm-image S] [--eels-src DIR] [--out out.json] [--scenarios name ...] [--run-id ID] [--timeout 900]
--el-role / --cl-role: a role spec (pair/roles.py `role.spec()`, {"ref": "module:Class", "image", "options"});
--geth-image / --prysm-image are shorthands for the geth / Prysm roles.
--scenarios defaults to the groups of <task dir>/pair.json (the one selector), run in that order within each phase.
out.json: {"scenarios": {name: {"pass", "detail", "seconds"[, "harness_error"]}}, "meta": {timings, schedule, ...}}
A scenario with "harness_error" (Inconclusive, or a HarnessError such as a missing pyspec reference) and meta.infra_error
(the devnet could not be set up) are the harness's failures: the host side (scorers/pair.py) raises HarnessError on them.
Two outcomes of the candidate are not: an Inconclusive raised while the beacon chain is stalled (`stalled`: the head a
whole epoch behind the wall clock and not advancing) is a failed scenario, and a candidate container that exits during
a phase wait halts the chain (ctx.halted, meta.halt_error) while every scenario still runs and records its verdict.
meta.start_failed (no devnet, or no EL block 1 by the first PRE slot) is attributed by scorers/pair.py (control devnet).
--probe: start the devnet, check block 1, stop; meta.started.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback

from ..errors import HarnessError
from . import scenarios as S
from .cluster import Devnet, DevnetError, DevnetInfraError, NoReceipt
from .config import ForkParams
from .roles import CLRole, ELRole, GethEL, PrysmCL, role_from_spec


def roles_for(el: ELRole | str, cl: CLRole | str, scs: list[S.Scenario]) -> tuple[ELRole, CLRole]:
    """The two roles with the options the scenarios ask for: the validators' gas limit (S.merged_gas_limit) and the
    client-specific raw flags (geth_flags, validator_flags: requires el:geth / cl:prysm)."""
    el = el if isinstance(el, ELRole) else GethEL(el)
    cl = cl if isinstance(cl, CLRole) else PrysmCL(cl)
    el = type(el)(el.image, **el.options)
    cl = type(cl)(cl.image, **cl.options)
    flags = [f for s in scs for f in s.geth_flags]
    vflags = list(dict.fromkeys(f for s in scs for f in s.validator_flags))
    if flags:
        el.options["flags"] = [*(el.options.get("flags") or ()), *flags]
    if vflags:
        cl.options["validator_flags"] = [*(cl.options.get("validator_flags") or ()), *vflags]
    gl = S.merged_gas_limit(scs)
    if gl is not None:
        cl.options["gas_limit"] = gl
    return el, cl


def run(eip: str, el: ELRole | str, cl: CLRole | str, *, genesis_prysm_image: str | None = None, eels_src: str | None = None,
        names: list[str] | None = None, timeout: int = 900, params: ForkParams | None = None, keep: bool = False,
        run_id: str | None = None, scenario_list: list[S.Scenario] | None = None, probe: bool = False) -> dict:
    """`el` / `cl`: the roles (an image string: geth / Prysm). Genesis: `genesis_prysm_image`'s prysmctl (default: the CL
    image, which must then be Prysm).

    A devnet that does not start, or has no EL block 1 by the first PRE slot (a whole pre-Gloas epoch: no fork code of
    the task is active yet), is a start failure: every scenario fails and meta has `start_failed` (+ `infra_error` when
    the cause is the machine's: DevnetInfraError). scorers/pair.py decides whose failure it is with a control devnet of
    the base clients. `probe`: start, check block 1 and stop (meta.started), no scenarios."""
    t_all = time.time()
    scs = scenario_list if scenario_list is not None else S.select(eip, S.pair_groups(eip) if names is None else names)
    el, cl = roles_for(el, cl, scs)
    cl_config = S.merged_cl_config(scs)
    if params is None:
        from ..config import task_groups
        try:
            pg = task_groups(eip, "pair") or {}
        except ValueError:
            pg = {}
        if pg.get("benchfork2_epoch") is not None:
            params = ForkParams(benchfork2_epoch=int(pg["benchfork2_epoch"]))
    results: dict[str, dict] = {}
    meta: dict = {"cl_config": cl_config} if cl_config else {}
    d = Devnet(el, cl, genesis_image=genesis_prysm_image, params=params, keep=keep,
               engine_proxy=any(s.engine_proxy for s in scs), cl_config=cl_config, run_id=run_id)
    def start_failed(e: Exception) -> dict:
        for s in scs:
            results[s.name] = {"pass": False, "detail": f"devnet failed to start: {str(e)[-1500:]}", "seconds": 0}
        return {"scenarios": results, "meta": {"error": str(e)[-1500:], "infra_error": isinstance(e, DevnetInfraError),
                                               "start_failed": True}}

    try:
        try:
            d.start()
            sched = d.sched
            # the first PRE slot: every client pair has produced blocks long before (pre-Gloas, no task fork code yet)
            first = sched.gloas_epoch * sched.slots_per_epoch + 1
            d.wait_slot(first)
            if _el_head(d) < 1:
                raise DevnetError(f"no EL block 1 by slot {first} (beacon head slot {_quiet(d.head_slot)})")
        except Exception as e:  # noqa: BLE001
            return start_failed(e)
        if probe:
            return {"scenarios": {}, "meta": {"started": True, "timings": d.timings}}
        ctx = S.Ctx(d, eip, eels_src)
        deadline = t_all + timeout
        for phase in S.PHASES:
            batch = [s for s in scs if s.phase == phase]
            if phase == S.PRE:
                pass   # waited for (and checked block 1) above
            elif phase == S.POST:
                try:
                    d.wait_slot(sched.benchfork_slot + 1)
                except DevnetInfraError:
                    raise
                except DevnetError as e:
                    # a candidate container exited (a panic in the candidate's client, an OOM of its own limit) or a
                    # candidate node stopped answering (NodeUnresponsive: its container runs, its API times out, e.g. a
                    # client spinning in a loop): the chain is down, which the scenarios judge (they fail on the dead
                    # node), not a driver crash (rescore)
                    ctx.halted = True
                    meta["halt_error"] = str(e)[-1500:]
            elif phase == S.FINAL:
                try:
                    meta["finalized_at_s"] = d.wait_finalized(sched.benchfork_epoch + 1, timeout=max(30, deadline - time.time()))
                except DevnetInfraError:
                    raise
                except DevnetError as e:
                    ctx.halted = True
                    meta["finality_error"] = str(e)
            if phase == S.FINAL:
                meta["final_phase_start_s"] = time.time() - sched.genesis_time
            for s in batch:
                t0 = time.time()
                try:
                    detail = s.fn(ctx) or ""
                    results[s.name] = {"pass": True, "detail": str(detail)[:1500], "seconds": time.time() - t0}
                except (S.Fail, NoReceipt) as e:   # NoReceipt: the chain never included a transaction (a verdict)
                    results[s.name] = {"pass": False, "detail": str(e)[:2500], "seconds": time.time() - t0}
                except HarnessError as e:   # Inconclusive (nothing to judge on this chain) or the harness broke: neither pass nor fail
                    stall = stalled(d) if isinstance(e, S.Inconclusive) else None
                    if stall:   # nothing to judge because the candidate's chain stopped: that is the verdict
                        results[s.name] = {"pass": False, "detail": f"the chain stalled ({stall}): {e}"[:2500],
                                           "seconds": time.time() - t0}
                    else:
                        results[s.name] = {"pass": False, "harness_error": True, "detail": f"{type(e).__name__}: {e}"[:2500],
                                           "seconds": time.time() - t0}
                except Exception as e:  # noqa: BLE001
                    results[s.name] = {"pass": False, "detail": f"error: {type(e).__name__}: {e}\n{traceback.format_exc()[-1200:]}"[:2500],
                                       "seconds": time.time() - t0}
        meta.update(schedule=sched.__dict__, timings=d.timings, head_slot=_quiet(d.head_slot) if not ctx.halted else None,
                    finality=_quiet(d.finality) if not ctx.halted else None, seconds_since_genesis=time.time() - sched.genesis_time)
        if getattr(d, "el_peering", None):
            meta["el_peering"] = d.el_peering
        if ctx.halted or any(not r["pass"] for r in results.values()):
            meta["logs"] = {r: d.logs(r, 15)[-1500:] for r in (d.el.names[0], d.cl.beacon_names[0])}
        return {"scenarios": results, "meta": meta}
    finally:
        if not keep:
            d.stop()


STALL_SLOTS = 8   # one epoch (minimal preset) of no head block: the chain stopped, not a loaded host's scattered misses


def stalled(d: Devnet, observe: float | None = None) -> str | None:
    """Why the beacon chain counts as stalled, or None: its head is more than STALL_SLOTS behind the wall-clock slot and
    does not advance over two more slots. Scenarios raise Inconclusive when the chain never showed what they check
    (no post-fork committee yet, the pool refusing an exit for an epoch the head never left, ...); when the reason is
    that the chain itself stopped (a candidate client broke block production or import), that is the candidate's
    failure, as a systematic run of missed slots is for pair_no_missed_slots_post_fork. Scenarios that pause the
    validators resume them before they raise. A node that does not answer is not judged here (None)."""
    try:
        head, now = d.head_slot(), d.current_slot()
        if now - head <= STALL_SLOTS:
            return None
        time.sleep(2 * d.sched.seconds_per_slot + 1 if observe is None else observe)
        head2, now2 = d.head_slot(), d.current_slot()
    except Exception:  # noqa: BLE001
        return None
    if head2 > head or now2 - head2 <= STALL_SLOTS:
        return None
    return f"head slot {head2} at wall-clock slot {now2}, no new head block since slot {now}"


def _quiet(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001  (a dead or busy node: the scenarios already judged it)
        return f"unavailable: {type(e).__name__}"


def _el_head(d: Devnet) -> int:
    try:
        return d.el_head()
    except Exception:  # noqa: BLE001  an EL that does not answer has no block 1 either
        return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eip", required=True)
    el = ap.add_mutually_exclusive_group(required=True)
    el.add_argument("--el-role", help="EL role spec (JSON)")
    el.add_argument("--geth-image")
    cl = ap.add_mutually_exclusive_group(required=True)
    cl.add_argument("--cl-role", help="CL role spec (JSON)")
    cl.add_argument("--prysm-image")
    ap.add_argument("--genesis-prysm-image")
    ap.add_argument("--eels-src")
    ap.add_argument("--out")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--run-id")
    ap.add_argument("--scenarios", nargs="*")
    ap.add_argument("--probe", action="store_true", help="start the devnet, check EL block 1, stop (no scenarios)")
    a = ap.parse_args()
    from ..runtime.lifecycle import exit_on_sigterm
    exit_on_sigterm()    # a killed scorer (cancellation, deadline): the devnet is stopped by run()'s finally
    el_role = role_from_spec(json.loads(a.el_role)) if a.el_role else GethEL(a.geth_image)
    cl_role = role_from_spec(json.loads(a.cl_role)) if a.cl_role else PrysmCL(a.prysm_image)
    res = run(a.eip, el_role, cl_role, genesis_prysm_image=a.genesis_prysm_image, eels_src=a.eels_src, names=a.scenarios,
              timeout=a.timeout, keep=a.keep, run_id=a.run_id, probe=a.probe)
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=1))
    for k, v in res["scenarios"].items():
        print(("PASS " if v["pass"] else "FAIL ") + k + ": " + v["detail"][:1500].replace("\n", " | "))
    print("meta:", json.dumps({k: v for k, v in res["meta"].items() if k != "logs"})[:800])


if __name__ == "__main__":
    main()
