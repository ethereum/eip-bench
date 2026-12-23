"""Pair-devnet scenarios (tag `pair`): registry + generic scenarios + the loader of the task-specific ones.

    @scenario("x7_all_types_in_rank_order", phase=POST)
    def _(ctx): ...                      # raise Fail("why") / use expect()

Task-specific scenarios live with their task, in <task dir>/verifiers/pair.py (one module per task, optional): it imports
the testkit absolutely (`from eip_bench.devnet.scenarios import FINAL, Ctx, expect, scenario`; helpers several tasks share
are modules of this package, e.g. pair/cl_ssz.py, pair/chain.py, pair/withdrawals.py, pair/validator_requests.py) and never
another task's module. `select(task, names)` loads only that task's module (by file path, `load_task`); `load_all_tasks()`
loads every one (tests). Adding a task's scenarios never touches src/.

<task dir>/pair.json is the ONE scenario selector: {task, eels_tree, groups: [{group, tags, description}]} (the shape of
fullnode.json); the driver runs exactly its groups, on ONE devnet, phase by phase along the chain's timeline and, within a
phase, in pair.json order:
  PRE   Gloas is live, BenchFork not yet (slots gloas_slot+1 .. benchfork_slot-2)   [may block across the fork]
  POST  BenchFork has been active for >= 1 slot
  FINAL finalized epoch >= benchfork_epoch + 1 (or the wait timed out: `ctx.halted`)
  SYNC  after FINAL: a second EL + beacon pair may be started
Scenario code is deterministic; expectations are explicit. Scenarios reach the clients only through the Devnet `d`
(its role-independent endpoints and the role methods, pair/roles.py); what a scenario needs beyond that is in its
`requires` (role capabilities, roles.unsupported_scenarios).
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..config import all_tasks, task_dir, task_groups
from ..errors import HarnessError
from .cluster import ACCOUNT_ADDRESSES, ACCOUNT_KEYS, Devnet

PRE, POST, FINAL, SYNC = "pre", "post", "final", "sync"
PHASES = [PRE, POST, FINAL, SYNC]
GWEI = 10**9
HERE = Path(__file__).resolve().parent


class Fail(Exception):
    pass


class Inconclusive(HarnessError):
    """The chain never showed what the scenario checks (e.g. a sweep window the cursor phase of this run never produces):
    an outcome of the devnet's history, not of the candidate. The pair component reports it as a harness error (rescore),
    never as a failed scenario."""


def expect(cond: bool, msg: str) -> None:
    if not cond:
        raise Fail(msg)


@dataclass
class Scenario:
    name: str
    fn: Callable[["Ctx"], str | None]
    phase: str = POST
    tags: tuple = ("pair",)
    description: str = ""
    geth_flags: tuple = ()        # raw geth flags (client-specific: requires el:geth)
    validator_flags: tuple = ()   # raw Prysm validator flags (client-specific: requires cl:prysm)
    engine_proxy: bool = False   # needs the recording Engine API proxy between the beacon node and the EL (Devnet.proxy_calls)
    cl_config: dict = field(default_factory=dict)   # CL chain-config values this scenario needs on the devnet (merged_cl_config)
    validator_gas_limit: int | None = None   # the validators' suggested gas limit (CL role option gas_limit; merged_gas_limit)
    requires: tuple = ()          # role capabilities beyond the role interface (pair/roles.py CAP_*, "el:<client>", "cl:<client>")


SCENARIOS: dict[str, Scenario] = {}


def scenario(name: str, *, phase: str = POST, tags=("pair",), description: str = "", geth_flags=(), validator_flags=(),
             engine_proxy: bool = False, cl_config: dict | None = None, validator_gas_limit: int | None = None,
             requires=()):
    """Register a scenario. `cl_config` = CL chain-config values (YAML key -> value) the devnet must use for it, e.g.
    {"CONSOLIDATION_CHURN_LIMIT_QUOTIENT": 16}: keys the devnet's base config (pair/config.cl_config) does not set.
    `validator_gas_limit`: the validators' suggested gas limit. `requires`: role capabilities (pair/roles.py CAP_*) the
    scenario uses beyond the role interface; raw `geth_flags` / `validator_flags` add el:geth / cl:prysm."""
    from .roles import CAP_VALIDATOR_GAS_LIMIT
    req = tuple(requires) + (("el:geth",) if geth_flags else ()) + (("cl:prysm",) if validator_flags else ()) \
        + ((CAP_VALIDATOR_GAS_LIMIT,) if validator_gas_limit is not None else ())

    def deco(fn):
        SCENARIOS[name] = Scenario(name, fn, phase, tuple(tags), description or (fn.__doc__ or "").strip(), tuple(geth_flags),
                                   tuple(validator_flags), engine_proxy, dict(cl_config or {}), validator_gas_limit,
                                   tuple(dict.fromkeys(req)))
        return fn
    return deco


def merged_gas_limit(scs: list[Scenario]) -> int | None:
    """The validators' suggested gas limit of one devnet: the scenarios that set one must agree (else HarnessError)."""
    vals = {s.validator_gas_limit for s in scs if s.validator_gas_limit is not None}
    if len(vals) > 1:
        raise HarnessError(f"scenarios need different validator gas limits {sorted(vals)}")
    return vals.pop() if vals else None


def merged_cl_config(scs: list[Scenario]) -> dict:
    """The CL config overrides of the scenarios of one devnet (Devnet(cl_config=...)). Two scenarios asking for different
    values of one key, or a key the base config sets (fork schedule, timing, deposit contract, ...), are harness errors."""
    from .config import VALIDATORS, ForkParams, cl_config
    base = cl_config(ForkParams(), VALIDATORS)
    out: dict = {}
    who: dict = {}
    for s in scs:
        for k, v in s.cl_config.items():
            if k in base:
                raise HarnessError(f"scenario {s.name}: CL config key {k} is set by the devnet's base config")
            if k in out and out[k] != v:
                raise HarnessError(f"CL config {k}: scenario {who[k]} needs {out[k]}, scenario {s.name} needs {v}")
            out[k], who[k] = v, who.get(k, s.name)
    return out


@dataclass
class Ctx:
    d: Devnet
    eip: str
    eels_src: str | None = None
    halted: bool = False
    state: dict = field(default_factory=dict)
    exempt_slots: set = field(default_factory=set)   # slots a scenario forced empty on purpose: pair_no_missed_slots_post_fork skips them

    @property
    def sched(self):
        return self.d.sched


# ------------------------------------------------------------------ tx helpers (EEST for signing; specs venv)
def _eoa(i: int):
    from execution_testing import EOA
    return EOA(key=ACCOUNT_KEYS[i])


def addr(i: int) -> str:
    return ACCOUNT_ADDRESSES[i]


def signed_tx(i: int, nonce: int, **kw) -> str:
    from execution_testing import Address, Transaction

    from .config import CHAIN_ID
    base = dict(ty=2, chain_id=CHAIN_ID, nonce=nonce, max_fee_per_gas=100 * GWEI, max_priority_fee_per_gas=GWEI,
                gas_limit=300_000, to=Address(0xAA), value=1)
    base.update(kw)
    t = Transaction(sender=_eoa(i), **base).with_signature_and_sender()
    return "0x" + bytes(t.rlp()).hex()


def next_nonce(d: Devnet, i: int) -> int:
    return int(d.el_rpc("eth_getTransactionCount", addr(i), "pending"), 16)


def send_transfer(d: Devnet, i: int, value: int = 1) -> str:
    """Transfer to a pre-existing funded account (a new-account recipient costs extra state gas from Amsterdam)."""
    from execution_testing import Address
    return d.send_tx(signed_tx(i, next_nonce(d, i), value=value, to=Address(addr(6 if i != 6 else 7))))


# The devnet's geth has the Prague blob schedule (target 6, max 9) in every fork (its genesis has no BPO entries); EELS
# Amsterdam and BenchFork have the BPO2 one (14/21). Osaka already has the Prague values.
DEVNET_BLOB_SCHEDULE = {"forks": ["amsterdam", "benchfork"], "target": 6, "max": 9, "update_fraction": 5007716}


def run_oracle(ctx: Ctx) -> dict:
    """EELS replay (fullnode/oracle.py) of the chain the pair built, Osaka -> Amsterdam -> BenchFork, cached in ctx.state.
    Inputs of block execution that are not in the block come from the task's scenario module: `eels_block_args(ctx)` ->
    {EL block number: [[type, value], ...]} (X3: the CL's finalized root, X4: its pending partial withdrawals)."""
    from eip_bench.fullnode import eels
    if "oracle" in ctx.state:
        return ctx.state["oracle"]
    d = ctx.d
    g = json.loads((d.w / "el-genesis.json").read_text())
    blocks = d.el_blocks()
    hook = getattr(load_task(ctx.eip), "eels_block_args", None)
    args = hook(ctx) if hook else {}
    c = g["config"]
    inp = {"alloc": g["alloc"], "chain_id": c["chainId"], "genesis_raw": d.el.raw_block(d, 0),
           "forks": [["osaka", 0], ["amsterdam", c["amsterdamTime"]], ["benchfork", c["benchForkTime"]]],
           "blob_schedule": DEVNET_BLOB_SCHEDULE,
           "blocks": [{"raw": b["raw"], "hash": b["hash"], "args": args.get(b["number"])} for b in blocks]}
    try:
        res = eels.replay(inp, ctx.eels_src)
    except eels.OracleError as e:      # the oracle process failed: the harness, not the candidate
        raise Inconclusive(str(e)) from e
    res["blocks_in"] = blocks
    ctx.state["oracle"] = res
    return res


# ================================================================== generic scenarios (every EIP)
@scenario("pair_transfers_across_fork", phase=PRE,
          description="Plain transfers sent before the fork and after it are included by Prysm-driven blocks with success receipts")
def _transfers(ctx: Ctx) -> str:
    from .chain import canonical_receipt  # the block its receipt names, once canonical (never a null lookup)
    d, s = ctx.d, ctx.sched
    h_pre = send_transfer(d, 0)
    r_pre, pre_blk = canonical_receipt(d, h_pre, 30)
    expect(int(r_pre["status"], 16) == 1, f"pre-fork transfer failed: {r_pre}")
    expect(int(pre_blk["timestamp"], 16) < s.benchfork_time, f"pre-fork tx landed at/after the fork (ts {int(pre_blk['timestamp'], 16)})")
    d.wait_slot(s.benchfork_slot + 1)
    bal = int(d.el_rpc("eth_getBalance", addr(5), "latest"), 16)
    h_post = send_transfer(d, 0)
    r_post, post_blk = canonical_receipt(d, h_post, 30)
    expect(int(r_post["status"], 16) == 1, f"post-fork transfer failed: {r_post}")
    expect(int(post_blk["timestamp"], 16) >= s.benchfork_time, "post-fork tx landed before the fork?")
    expect(bal >= 0, "balance")
    return f"pre block {int(r_pre['blockNumber'], 16)}, post block {int(r_post['blockNumber'], 16)}"


@scenario("pair_finalizes_across_fork", phase=FINAL,
          description="The chain keeps finalizing across the fork: finalized epoch >= benchfork_epoch + 1, EL head past the fork time and within 4 slots of the beacon head")
def _finalizes(ctx: Ctx) -> str:
    d, s = ctx.d, ctx.sched
    expect(not ctx.halted, f"no finality across the fork (finality {d.finality()}, head slot {d.head_slot()})")
    fin = d.finality()
    expect(fin["finalized"] >= s.benchfork_epoch + 1, f"finalized {fin}")
    head = d.el_rpc("eth_getBlockByNumber", "latest", False)
    expect(int(head["timestamp"], 16) > s.benchfork_time, "EL head not past fork time")
    lag = d.head_slot() - s.slot_of(int(head["timestamp"], 16))
    expect(lag <= 4, f"EL head is {lag} slots behind the beacon head (execution stalled at block {int(head['number'], 16)})")
    return f"finalized epoch {fin['finalized']} at head slot {d.head_slot()}, EL block {int(head['number'], 16)}"


@scenario("pair_no_missed_slots_post_fork", phase=FINAL,
          description="Every slot after the fork has a beacon block and a geth-built execution payload (at most 2 bad slots; on a host loaded over its CPUs, scattered bad slots are tolerated, never an epoch-long gap or most of the slots)")
def _no_missed(ctx: Ctx) -> str:
    d, s = ctx.d, ctx.sched
    last = d.head_slot() - 2
    first = s.benchfork_slot
    expect(last > first + 3, f"chain too short after fork (head {d.head_slot()})")
    missed = d.missed_slots(first, last)
    no_payload = [sl for sl in range(first, last + 1) if sl not in missed and d.get_payload(sl) is None]
    # at most 2 isolated bad slots are tolerated: the machine may run other jobs and a loaded CPU costs the odd proposal or
    # envelope; a stalled or slow EL (builder bug) loses every slot after the fork
    # slots a task scenario forced empty on purpose (L2: a rewritten payload the CL must reject) do not count
    exempt = ctx.exempt_slots
    bad = sorted((set(missed) | set(no_payload)) - exempt)
    what = f"missed beacon slots {missed}, slots without an execution payload {no_payload} (slots {first}..{last}, exempt {sorted(exempt)})"
    tolerated = ""
    if len(bad) > 2:
        # More than 2 bad slots. A candidate that stalls (a builder bug, a slow EL) loses the slots after the fork in a
        # row: an epoch or more without a block or a payload, or most of them. Scattered losses with no such gap are what
        # an overloaded host does to any client pair with 3 s slots (v2 rows whose task scenarios all pass: 0 of 108 failed
        # here on the Mac, 75 of 717 on the two shared scoring hosts, the Medium ones all scattered, longest run 6): they
        # are a verdict only on a host that was not overloaded meanwhile.
        n, run = last - first + 1, _longest_run(bad)
        load = host_load()
        systematic = run >= ctx.sched.slots_per_epoch or len(bad) * 2 > n
        expect(not systematic and load >= 1.0,
               f"{what}; longest run of bad slots {run}, {len(bad)}/{n} bad, host load {load:.2f} per CPU")
        tolerated = f" (tolerated on a host loaded {load:.2f} per CPU: {len(bad)}/{n} scattered bad slots, longest run {run}: {bad})"
    elif bad:
        tolerated = f" (tolerated: {bad})"
    return f"slots {first}..{last}: all proposed with payloads" + tolerated + (f" (exempt: {sorted(exempt)})" if exempt else "")


def _longest_run(slots: list[int]) -> int:
    best = cur = 0
    prev = None
    for s in sorted(slots):
        cur = cur + 1 if prev is not None and s == prev + 1 else 1
        best, prev = max(best, cur), s
    return best


def host_load() -> float:
    """The load average per CPU of the machine the devnet runs on (the larger of the 1- and 5-minute averages: the
    5-minute one spans a devnet's post-fork window). >= 1 means more runnable threads than CPUs: slot timing on the
    devnet is then not the clients'.

    The devnet's containers run on the Docker daemon's host. On Linux that is this machine. Under Colima / Docker
    Desktop it is their VM, whose load this process's os.getloadavg() does not see: on 2026-11-30 studio's VM ran at
    ~1.1 per CPU while the Mac read 0.67-0.96, so the scattered slots an overloaded VM missed counted against the
    candidates. The larger of the two loads is used."""
    import os
    try:
        l1, l5, _ = os.getloadavg()
        local = max(l1, l5) / max(os.cpu_count() or 1, 1)
    except OSError:
        local = 0.0
    return max(local, docker_host_load())


def docker_host_load() -> float:
    """Load per CPU of the Docker daemon's host: /proc/loadavg read inside a running container (the kernel's, not
    namespaced) over `docker info`'s NCPU. 0.0 when it cannot be read (no container with `cat`, no daemon)."""
    import subprocess

    def run(*argv: str) -> str:
        return subprocess.run(["docker", *argv], capture_output=True, text=True, timeout=30).stdout.strip()
    try:
        ncpu = int(run("info", "--format", "{{.NCPU}}") or 0)
        if ncpu <= 0:
            return 0.0
        for cid in run("ps", "-q").split()[:5]:
            la = run("exec", cid, "cat", "/proc/loadavg").split()
            if len(la) >= 2:
                return max(float(la[0]), float(la[1])) / ncpu
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return 0.0


@scenario("pair_blocks_valid_per_eels", phase=FINAL,
          description="Every block the pair built (Prysm proposing through geth), Osaka to BenchFork, replays valid under EELS with equal receipts")
def _eels(ctx: Ctx) -> str:
    from eip_bench.fullnode import eels
    expect(ctx.eels_src is not None, "no EELS reference configured")
    res = run_oracle(ctx)
    blocks = res["blocks_in"]
    bad = eels.check(res, blocks, ctx.d.el_rpc)
    expect(bad is None, str(bad))
    post = sum(1 for b in blocks if b["timestamp"] >= ctx.sched.benchfork_time)
    expect(post >= 3, f"only {post} post-fork blocks")
    return f"{len(blocks)} blocks valid ({post} post-fork)"


@scenario("pair_sync_across_fork", phase=SYNC,
          description="A second EL + beacon node pair syncs the chain across the fork and ends on the same head")
def _sync(ctx: Ctx) -> str:
    d = ctx.d
    expect(not ctx.halted, "chain halted, nothing to sync")
    # Prysm's initial sync follows only peers whose finalized checkpoint is ahead of its own: if beacon1 has not
    # finalized past the forks yet (finality lags on a loaded host), beacon2 stops at the Gloas boundary (slot 8)
    # with "suitable=0" however often it is restarted (c2, Haiku Small run 5). Wait (bounded) for beacon1 to finalize
    # past BenchFork first; a candidate that really breaks finality still fails below, just later.
    fin_target, t_fin, fin = ctx.sched.benchfork_epoch + 1, time.time() + 240, {}
    while time.time() < t_fin:
        try:
            fin = d.finality()
            if fin["finalized"] >= fin_target:
                break
        except Exception:  # noqa: BLE001
            pass
        time.sleep(6)
    d.start_sync_pair()
    target = d.head_slot()
    # Prysm range sync is slow to start and recovers from a skipped batch on its own: ~60 s waiting for a "suitable"
    # peer (status handshake), one "doesn't have a parent in db" batch skip at the Gloas boundary, then a retry ~105 s
    # later and a full sync (~2m45s end to end, idle host, Haiku Small run 7 c7). Restarting it after a 45 s stall
    # (bugs 15/17) only restarted that slow start again and again. Give it 8 min; recreate once after 4 min of no progress.
    t_end = time.time() + 480
    last, best, best_t, restarts, peak = "", -1, time.time(), 0, -1
    gloas_only = ctx.sched.benchfork_slot   # a beacon2 head below it has synced nothing of BenchFork yet
    while time.time() < t_end:
        d._check_alive()
        try:
            s2 = d.head_slot("beacon2")
            n2 = d.el_head("el2")
        except Exception as e:  # noqa: BLE001
            last = repr(e)[:100]
            time.sleep(2)
            continue
        last = f"beacon2 head {s2}, geth2 block {n2}, target slot {target}"
        peak = max(peak, s2)
        if s2 > best:
            best, best_t = s2, time.time()
        elif restarts < 1 and time.time() - best_t > 240:
            # stall: Prysm range sync at the Gloas boundary, or beacon2 lost beacon1 as a peer on a loaded host and never
            # found it again. Recreate beacon2 with a NEW identity (a `docker restart` kept the old, possibly down-scored
            # one: c6, Haiku Small run 3) and give it the remaining time; once.
            restarts += 1
            d.start_sync_beacon(fresh=True)
            best, best_t = -1, time.time()
            t_end = max(t_end, time.time() + 300)
        if s2 >= target:
            b1, b2 = _same_block(d, n2)
            expect(b2 is not None and b1 is not None and b1["hash"] == b2["hash"],
                   f"geth2 block {n2} differs from geth1 ({b2 and b2['hash'][:18]} vs {b1 and b1['hash'][:18]}, after 3 slots)")
            expect(int(b2["timestamp"], 16) > ctx.sched.benchfork_time,
                   f"synced node did not pass the fork: {last}; {_el2_peering(d)}")
            return last
        time.sleep(2)
    try:
        peers = d.beacon_api("/eth/v1/node/peer_count", port_key="beacon2").get("data")
    except Exception as e:  # noqa: BLE001
        peers = f"unavailable ({type(e).__name__})"
    try:
        fin = d.finality()
    except Exception:  # noqa: BLE001
        pass
    if 0 <= peak < gloas_only:
        # beacon2's head never left the Gloas slots. Range sync imports a whole batch of blocks or none, so a head at the
        # Gloas boundary (slot 8) does not mean the pair never reached BenchFork: Prysm hands the batch's payloads to its
        # EL one by one and drops the batch at the first error. When the second EL holds every payload up to the fork but
        # not the first BenchFork payload, the pair stopped exactly at the fork (el-bid-payment, 2026-11-22: the
        # candidate's range-sync path sent the BenchFork payload with engine_newPayloadV5, its EL answered "Unsupported
        # fork", on every attempt): that is the candidate failing to sync across the fork.
        edge = _fork_edge(ctx)
        if edge is not None:
            last_pre, first_fork = edge
            if _el2_has(d, last_pre) and not _el2_has(d, first_fork):
                raise Fail(f"the second pair imported every payload up to the fork (block {int(last_pre['number'], 16)}) "
                           f"but not the first BenchFork payload (block {int(first_fork['number'], 16)}), through "
                           f"{restarts} fresh restarts: {last}; beacon2 peers {peers}\n{d.sync_logs(12)[-1200:]}")
        # Otherwise beacon2 never handed its EL the pre-fork payloads either: Prysm's range sync stalled at the Gloas
        # boundary before any BenchFork block, whatever the EIP: nothing this scenario judges was reached: rescore.
        # (The known cause, 64-block windows cut at the Gloas fork slot, is gone: beacon2 syncs in one-epoch windows,
        # PrysmCL.sync_batch_flags. With them a candidate that breaks the BenchFork blocks stops at head 15 with every
        # pre-fork payload in its EL: the Fail above.)
        raise Inconclusive(f"second pair never synced past the Gloas slots ({restarts} fresh restarts, highest head {peak} < "
                           f"BenchFork slot {gloas_only}): {last}; beacon2 peers {peers}; second EL holds the last "
                           f"pre-fork payload: {_el2_has(d, edge[0]) if edge else 'unknown'}; last sync error: "
                           f"{_last_error_line(d.sync_logs(200))}")
    raise Fail(f"second pair did not sync ({restarts} fresh restarts): {last}; beacon2 peers {peers}; "
               f"beacon1 finality {fin} (waited for finalized >= {fin_target}); {_el2_peering(d)}\n"
               f"{d.sync_logs(12)[-1200:]}")


def _same_block(d, n: int) -> tuple[dict | None, dict | None]:
    """The two ELs' canonical blocks at height `n`, asked again for up to 3 slots until both answer the same block: a
    reorg on the first node or the second one still importing it is not a sync failure (null, or two hashes a moment
    apart)."""
    t_end = time.time() + 3 * d.sched.seconds_per_slot
    while True:
        b1 = d.el_rpc("eth_getBlockByNumber", hex(n), False)
        b2 = d.el_rpc("eth_getBlockByNumber", hex(n), False, port_key="el2")
        if (b1 is not None and b2 is not None and b1["hash"] == b2["hash"]) or time.time() >= t_end:
            return b1, b2
        time.sleep(1)


def _el2_peering(d) -> str:
    """Diagnostics for a failed sync: the second EL's peer count now and how the CL role's EL peering went (the
    Lighthouse devnet peers the ELs, LighthouseCL._peer_els; Prysm feeds every payload and peers nothing). A second EL
    left without its peer looked like the candidate's failure for every candidate (Nethermind + Lighthouse, 2026-11-24)."""
    try:
        n = d.el_rpc("net_peerCount", port_key="el2")
        n = int(n, 16) if isinstance(n, str) else int(n)
    except Exception as e:  # noqa: BLE001
        n = f"unavailable ({type(e).__name__})"
    note = getattr(d, "el_peering", None)
    return f"second EL peers {n}" + (f" ({note})" if note else "")



def _fork_edge(ctx: Ctx) -> tuple[dict, dict] | None:
    """(last pre-BenchFork block, first BenchFork block) of EL node 0, or None when the chain has no fork block."""
    d = ctx.d
    try:
        fork = ctx.sched.benchfork_time
        n = int(d.el_rpc("eth_blockNumber"), 16)
        lo, hi = 0, n   # binary search: the first block with timestamp >= fork
        if int(d.el_rpc("eth_getBlockByNumber", hex(n), False)["timestamp"], 16) < fork:
            return None
        while lo < hi:
            mid = (lo + hi) // 2
            if int(d.el_rpc("eth_getBlockByNumber", hex(mid), False)["timestamp"], 16) >= fork:
                hi = mid
            else:
                lo = mid + 1
        if lo == 0:
            return None
        return d.el_rpc("eth_getBlockByNumber", hex(lo - 1), False), d.el_rpc("eth_getBlockByNumber", hex(lo), False)
    except Exception:  # noqa: BLE001
        return None


def _last_error_line(logs: str) -> str:
    """The last log line that mentions an error (diagnostics for a rescore, not a verdict)."""
    import re
    lines = [ln for ln in re.sub(r"\x1b\[[0-9;]*m", "", logs).splitlines() if "error" in ln.lower()]
    return lines[-1][-400:] if lines else "none"


def _el2_has(d, block: dict) -> bool:
    """Whether EL node 1 holds `block` (by hash: a payload it validated, canonical or not)."""
    try:
        b = d.el_rpc("eth_getBlockByHash", block["hash"], False, port_key="el2")
    except Exception:  # noqa: BLE001
        return False
    return bool(b) and b.get("hash", "").lower() == block["hash"].lower()


from . import cl_replay  # noqa: E402,F401  (registers pair_cl_states_valid_per_pyspec)

# ------------------------------------------------------------------ task scenarios: <task dir>/verifiers/pair.py
TASK_MODULE = Path("verifiers") / "pair.py"
_TASK_MODULES: dict[Path, types.ModuleType] = {}


def load_task_module(path: Path) -> types.ModuleType:
    """Import one task's scenario module by file path, once: its @scenario definitions register in SCENARIOS. The module
    gets a unique top-level name (eip_bench_task_pair_<task dir>), outside any package: it imports the testkit absolutely
    and cannot import another task's module."""
    path = Path(path).resolve()
    if path in _TASK_MODULES:
        return _TASK_MODULES[path]
    name = base = "eip_bench_task_pair_" + re.sub(r"\W", "_", path.parent.parent.name)
    k = 1
    while name in sys.modules:   # the same task directory name elsewhere (a copy of tasks/): a fresh name
        k += 1
        name = f"{base}_{k}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    before = set(SCENARIOS)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        for n in set(SCENARIOS) - before:   # a half-loaded module registers nothing
            del SCENARIOS[n]
        raise
    _TASK_MODULES[path] = mod
    return mod


def load_task(task: str) -> types.ModuleType | None:
    """The loaded scenario module of `task` ('x7' or 'x7-request-commit-order'); None if the task has none (generic
    scenarios only). Also loads `<task dir>/verifiers/cross_interop.py` if present."""
    d = task_dir(task)
    ci = d / "verifiers" / "cross_interop.py"
    if ci.is_file():
        load_task_module(ci)
    p = d / TASK_MODULE
    return load_task_module(p) if p.is_file() else None


def load_all_tasks() -> list[types.ModuleType]:
    """Load the scenario module of every task (sorted by task directory), e.g. before checking every pair.json group
    against the registry. `select` loads only the task it is asked for."""
    return [load_task_module(task_dir(t) / TASK_MODULE) for t in all_tasks() if (task_dir(t) / TASK_MODULE).is_file()]


# ------------------------------------------------------------------ selection: <task dir>/pair.json
def pair_groups(task: str) -> list[str]:
    """The scenario names of <task dir>/pair.json, in run order ([] when the task has no pair.json)."""
    return [g["group"] for g in (task_groups(task, "pair") or {}).get("groups", [])]


def select(task: str, names: list[str]) -> list[Scenario]:
    """The registered scenarios `names` (pair.json groups) of `task`, in that order; its task module is loaded first."""
    load_task(task)
    unknown = [n for n in names if n not in SCENARIOS]
    if unknown:
        raise HarnessError(f"pair.json of {task} names unregistered scenarios {unknown}")
    return [SCENARIOS[n] for n in names]
