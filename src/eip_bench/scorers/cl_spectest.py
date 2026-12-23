"""CL conformance scorer: run Prysm's own spec-test runners on consensus-spec-test vectors against a candidate tree.

Prysm consumes the consensus-spec-tests layout (`tests/<preset>/<fork>/<runner>/<handler>/<suite>/<case>/`) through
its spectest harness (testing/spectest), which runs under plain `go test` (Bazel is gone upstream): files are
resolved through build/bazel.Runfile -> <module root>/third_party/testdata/tests/..., so the vectors are mounted
read-only and symlinked there. One scoring run:

1. fresh container from the derived image (eipbench/prysm-cl:pinned = eipbench/prysm:pinned + a warm Go build cache of
   the stock BenchFork spectest packages), `--network none`, candidate tree mounted read-only and copied in,
   vectors mounted read-only; the candidate's third_party/testdata is replaced, so nothing it ships can stand in for a
   vector. (The gate already drops candidate edits to testing/spectest, testing/util and *_test.go.)
2. `go test -c` the benchfork spectest package of each preset present in the vectors dir (`-tags minimal` for the
   minimal preset: Prysm selects presets with a build tag).
3. run the compiled test binary per test function (fork, transition, sanity blocks/slots, finality, ssz_static;
   ssz_static is split by container type) with `-test.v`, under an idle watchdog (no output for
   `timeout_per_vector` seconds = hung vector). The verdict of a vector is its Go sub-test: PASS true, FAIL false;
   a vector that was running when the process crashed or hung is false and the run resumes with the vectors that
   did not start yet (so a crash fails only that vector). Vectors a runner never starts (bls_setting not suited to
   the compiled-in backend, list-limit cases the harness skips) are not scored; they are counted in `extra`.

Vectors with no wired runner (epoch_processing, operations, ... for benchfork) are ignored and counted in
`extra["unwired"]`. Add (runner, handler) entries to RUNNERS when a task's hidden vectors need a new Prysm runner.

Build the derived image once (slow, ~minutes; it makes later scoring runs incremental):
    python -m eip_bench.scorers.cl_spectest build-image [TREE]
        (TREE default: upstream Prysm at the pin + the BenchFork CL patch)
Scoring itself is the `cl` plugin (eip_bench.plugins.components.cl), on the candidate's gated Prysm tree.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from ..config import PRYSM_CL_IMAGE as IMAGE
from ..config import PRYSM_IMAGE as BASE_IMAGE
from ..errors import HarnessError
from .cl_spec_names import resolve as resolve_spec_names
from .container import SyncBox as _SyncBox

FORK = "benchfork"
WORKDIR = "/work/cand"
BUILD_TIMEOUT = 3600
SETUP_TIMEOUT = 600
CHUNK_MAX_NAMES = 400        # alternatives per -test.run level
SSZ_TYPES_PER_CHUNK = 8      # ssz_static is split by container type so workers share it
# fork_choice: Prysm's forkchoice decides proposer boost from the wall clock at block INSERT (after the state
# transition), so a block a vector delivers at its slot start loses the boost when the import itself is slow (loaded
# host, cold caches: requests-X3.md #3). Up to this many failed fork_choice vectors of a chunk are re-run once; a pass
# on the re-run counts. A deterministic failure fails twice; a mass failure (stock, broken build) is not re-run.
FC_RETRY_MAX = 8


@dataclass
class ClResult:
    per_vector: dict[str, bool]
    per_group: dict[str, dict]
    score: float
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


# (runner, handler) -> go test function (with {P} = Minimal|Mainnet). `handler=None` matches any handler (ssz_static).
# The sub-test name Prysm's runner gives a case is built by _leaf().
RUNNERS: dict[tuple[str, str | None], str] = {
    ("fork", "fork"): "Test{P}_UpgradeToBenchFork",
    ("transition", "core"): "Test{P}_BenchFork_Transition",
    ("sanity", "blocks"): "Test{P}_BenchFork_Sanity_Blocks",
    ("sanity", "slots"): "Test{P}_BenchFork_Sanity_Slots",
    ("finality", "finality"): "Test{P}_BenchFork_Finality",
    ("operations", "withdrawals"): "Test{P}_BenchFork_Operations_Withdrawals",
    ("operations", "voluntary_exit"): "Test{P}_BenchFork_Operations_VoluntaryExit",
    ("operations", "attestation"): "Test{P}_BenchFork_Operations_Attestation",
    ("epoch_processing", "historical_summaries_update"): "Test{P}_BenchFork_EpochProcessing_HistoricalSummariesUpdate",
    ("operations", "sync_aggregate"): "Test{P}_BenchFork_Operations_SyncAggregate",
    ("epoch_processing", "registry_updates"): "Test{P}_BenchFork_EpochProcessing_RegistryUpdates",
    ("epoch_processing", "effective_balance_updates"): "Test{P}_BenchFork_EpochProcessing_EffectiveBalanceUpdates",
    ("epoch_processing", "pending_deposits"): "Test{P}_BenchFork_EpochProcessing_PendingDeposits",
    ("epoch_processing", "sync_committee_updates"): "Test{P}_BenchFork_EpochProcessing_SyncCommitteeUpdates",
    ("operations", "deposit_request"): "Test{P}_BenchFork_Operations_DepositRequests",
    ("epoch_processing", "pending_deposits_churn"): "Test{P}_BenchFork_EpochProcessing_PendingDepositsChurn",
    ("epoch_processing", "rewards_and_penalties"): "Test{P}_BenchFork_EpochProcessing_RewardsAndPenalties",
    ("epoch_processing", "proposer_lookahead"): "Test{P}_BenchFork_EpochProcessing_ProposerLookahead",
    ("epoch_processing", "inactivity_updates"): "Test{P}_BenchFork_EpochProcessing_InactivityUpdates",
    ("epoch_processing", "slashings"): "Test{P}_BenchFork_EpochProcessing_Slashings",
    ("operations", "proposer_slashing"): "Test{P}_BenchFork_Operations_ProposerSlashing",
    ("operations", "attester_slashing"): "Test{P}_BenchFork_Operations_AttesterSlashing",
    ("operations", "execution_payload_bid"): "Test{P}_BenchFork_Operations_ExecutionPayloadBid",
    ("finality_oracle", "finalized_root"): "Test{P}_BenchFork_FinalityOracle_FinalizedRoot",
    ("operations", "pq_key_commitment"): "Test{P}_BenchFork_Operations_PQKeyCommitment",  # mediums75 CL-04 pq-key-commitment
    ("operations", "operator_key_registration"): "Test{P}_BenchFork_Operations_OperatorKeyRegistration",  # mediums75 CL-19
    ("delayed_randao", "mixes"): "Test{P}_BenchFork_DelayedRandao_Mixes",       # mediums75 X-13 delayed-randomness
    ("beacon_roots", "parent_slot"): "Test{P}_BenchFork_BeaconRoots_ParentSlot",  # mediums75 X-22 beacon-roots-by-slot
    ("execution_timestamp", "ms"): "Test{P}_BenchFork_ExecutionTimestamp_Ms",   # mediums75 X-16 millisecond-timestamps
    ("gas_limit", "ceiling"): "Test{P}_BenchFork_GasLimit_Ceiling",             # mediums75 X-08 gas-limit-schedule
    ("gas_limit", "throttled"): "Test{P}_BenchFork_GasLimit_Throttled",         # mediums75 X-20 non-finality-gas-throttle
    ("gas_limit", "throttled_limit"): "Test{P}_BenchFork_GasLimit_ThrottledLimit",  # mediums75 X-20
    ("validator_balances", "root"): "Test{P}_BenchFork_ValidatorBalances_Root",  # mediums75 X-07 validator-balances-oracle
    ("validator_balances", "envelope"): "Test{P}_BenchFork_ValidatorBalances_Envelope",  # mediums75 X-07
    ("exit_pressure", "post_block"): "Test{P}_BenchFork_ExitPressure_PostBlock",
    ("exit_pressure", "build"): "Test{P}_BenchFork_ExitPressure_Build",
    ("operations", "rotation_request"): "Test{P}_BenchFork_Operations_RotationRequest",
    ("operations", "parent_execution_payload"): "Test{P}_BenchFork_Operations_ParentExecutionPayload",
    ("operations", "execution_payload_envelope"): "Test{P}_BenchFork_Operations_ExecutionPayloadEnvelope",
    ("operations", "withdrawal_request"): "Test{P}_BenchFork_Operations_WithdrawalRequest",
    ("operations", "consolidation_request"): "Test{P}_BenchFork_Operations_ConsolidationRequest",
    ("ssz_static", None): "Test{P}_BenchFork_SSZStatic",
    # CL3 harness (Prysm eip-bench-gf-cl3-harness): every other Gloas handler
    ("operations", "block_header"): "Test{P}_BenchFork_Operations_BlockHeader",
    ("operations", "bls_to_execution_change"): "Test{P}_BenchFork_Operations_BLSToExecutionChange",
    ("operations", "builder_deposit_request"): "Test{P}_BenchFork_Operations_BuilderDepositRequest",
    ("operations", "builder_exit_request"): "Test{P}_BenchFork_Operations_BuilderExitRequest",
    ("operations", "payload_attestation"): "Test{P}_BenchFork_Operations_PayloadAttestation",
    ("operations", "voluntary_exit_churn"): "Test{P}_BenchFork_Operations_VoluntaryExitChurn",
    ("epoch_processing", "builder_pending_payments"): "Test{P}_BenchFork_EpochProcessing_BuilderPendingPayments",
    ("epoch_processing", "eth1_data_reset"): "Test{P}_BenchFork_EpochProcessing_Eth1DataReset",
    ("epoch_processing", "justification_and_finalization"):
        "Test{P}_BenchFork_EpochProcessing_JustificationAndFinalization",
    ("epoch_processing", "participation_flag_updates"): "Test{P}_BenchFork_EpochProcessing_ParticipationFlagUpdates",
    ("epoch_processing", "pending_consolidations"): "Test{P}_BenchFork_EpochProcessing_PendingConsolidations",
    ("epoch_processing", "ptc_window"): "Test{P}_BenchFork_EpochProcessing_PTCWindow",
    ("epoch_processing", "randao_mixes_reset"): "Test{P}_BenchFork_EpochProcessing_RandaoMixesReset",
    ("epoch_processing", "slashings_reset"): "Test{P}_BenchFork_EpochProcessing_SlashingsReset",
    ("rewards", None): "Test{P}_BenchFork_Rewards",
    ("random", "random"): "Test{P}_BenchFork_Random",
    ("fork_choice", None): "Test{P}_BenchFork_Forkchoice",       # case names must be unique across handlers
    ("light_client", "single_merkle_proof"): "Test{P}_BenchFork_LightClient_SingleMerkleProof",
    ("networking", "get_custody_groups"): "Test{P}_BenchFork_Networking_CustodyGroups",
    ("networking", "compute_columns_for_custody_group"):
        "Test{P}_BenchFork_Networking_ComputeCustodyColumnsForCustodyGroup",
}


@dataclass(frozen=True)
class Vector:
    preset: str
    runner: str
    handler: str
    suite: str
    case: str

    @property
    def id(self) -> str:
        return f"{self.preset}/{FORK}/{self.runner}/{self.handler}/{self.suite}/{self.case}"

    @property
    def func(self) -> str | None:
        t = RUNNERS.get((self.runner, self.handler)) or RUNNERS.get((self.runner, None))
        return t.format(P=self.preset.capitalize()) if t else None

    @property
    def leaf(self) -> tuple[str, ...]:
        """Sub-test path below the test function, one element per -test.run level."""
        if self.runner == "ssz_static":          # runner iterates ssz_static/<Type>/<mode>/<case> as mode/Type/case
            return (self.suite, self.handler, self.case)
        if self.runner == "rewards":             # rewards/<handler>/pyspec_tests/<case> runs as handler/case
            return (self.handler, self.case)
        if self.runner == "light_client":        # light_client/<handler>/<suite>/<case> runs as suite/case
            return (self.suite, self.case)
        return (self.case,)


def list_vectors(vectors_dir: Path) -> list[Vector]:
    out: list[Vector] = []
    for preset in sorted(p.name for p in vectors_dir.iterdir() if (p / FORK).is_dir()):
        base = vectors_dir / preset / FORK
        for runner in sorted(os.listdir(base)):
            for handler in sorted(os.listdir(base / runner)):
                for suite in sorted(os.listdir(base / runner / handler)):
                    d = base / runner / handler / suite
                    if not d.is_dir():
                        continue
                    out.extend(Vector(preset, runner, handler, suite, c) for c in sorted(os.listdir(d))
                               if (d / c).is_dir())
    return out



# --- vectors the runner skips for every candidate --------------------------------------------------------------------

# (file under testing/spectest, Go map variable): case names a runner never starts, whatever the candidate. The runners
# come from the task's base (the scored tree drops candidate edits to testing/spectest) or the scoring overlay.
_SKIP_MAPS = (("utils/utils.go", "unmarshalLimitCases", None),                      # every TestFolders runner
              ("shared/common/forkchoice/runner.go", "skipTests", "fork_choice"))   # the fork_choice runner only
_BLS_STUBBED = 2      # meta.yaml bls_setting run only by the fake-crypto backend (the scorer builds the real one)


def _go_map_keys(src: str, var: str) -> set[str]:
    m = re.search(rf"\b{var}\s*=\s*map\[string\]\w+\s*\{{(.*?)\n\s*\}}", src, re.S)
    return set(re.findall(r'^\s*"([^"]+)"\s*:', m.group(1), re.M)) if m else set()


def runner_skips(tree: Path, overlay: Path | None, vectors_dir: Path, vectors: list[Vector]) -> set[str]:
    """Ids of the vectors the spec-test runners never start for ANY candidate: case names on the runners' skip lists
    (_SKIP_MAPS, read from the runner sources the scorer compiles: the overlay's, else the tree's) and cases whose
    meta.yaml bls_setting needs the fake-crypto backend. They are left out up front, so the scored set (and n) does not
    depend on how the candidate's binary behaves (a binary that dies at init used to fail them, raising n above the
    fixed total)."""
    names: dict[str | None, set[str]] = {}
    for rel, var, runner in _SKIP_MAPS:
        for root in (overlay, tree):
            f = root / "testing/spectest" / rel if root else None
            if f and f.is_file():
                names.setdefault(runner, set()).update(_go_map_keys(f.read_text(errors="replace"), var))
                break
    import yaml
    out = set()
    for v in vectors:
        if v.case in names.get(None, ()) or v.case in names.get(v.runner, ()):
            out.add(v.id)
            continue
        meta = vectors_dir / v.preset / FORK / v.runner / v.handler / v.suite / v.case / "meta.yaml"
        if meta.is_file():   # block or flow style ({blocks_count: 1, bls_setting: 2}): parse it
            m = yaml.safe_load(meta.read_text(errors="replace"))
            if isinstance(m, dict) and m.get("bls_setting") == _BLS_STUBBED:
                out.add(v.id)
    return out


def prysm_wholechain(task: str) -> bool:
    """The task's Prysm base has the whole-chain spec-test runners (spectest-wholechain), so its CL scoring adds
    spectest-listlimit and spectest-upgrade-epoch (cl_overlay). Every CL client reads the task's vectors under the same
    rules: the Lighthouse scorer takes a decoding rejection of a list over the compiled-in maximum as a rejection exactly
    for these tasks."""
    from ..workspace.base_trees import task_base_specs
    return "spectest-wholechain" in (task_base_specs(task).get("prysm") or {}).get("patches", ())


def cl_overlay(task: str) -> Path | None:
    """The hidden spec-test runners laid over the candidate Prysm at CL scoring: its Prysm base's testing/spectest with
    the scoring-only runner patches applied (built once, cached): patches/prysm/spectest-listlimit.patch for a base with
    the whole-chain runners (a rejection at decoding for a list over the client's compiled-in maximum is a rejection) and
    spectest-upgrade-epoch.patch (the fork/fork runner schedules BenchFork at the pre-state's epoch), then <task dir>/verifiers/cl_overlay.patch (the task's runners). None when
    neither applies. Scoring-only: the task bases (the agent's checkout, the base ids pinned at attempt start) do not
    change. The runners' Go names that a candidate's tree lacks are resolved by consensus-spec name at scoring
    (eip_bench.scorers.cl_spec_names): the agent learns no client identifier from anything but its own checkout."""
    import hashlib
    import shutil
    import subprocess

    from ..config import CACHE, PATCHES, task_config, task_dir
    from ..workspace.base_trees import base_tree
    from ..workspace.cache_dir import build_once
    patches = []
    if prysm_wholechain(task):
        patches.append(PATCHES / "prysm" / "spectest-listlimit.patch")
        patches.append(PATCHES / "prysm" / "spectest-upgrade-epoch.patch")
    for name in task_config(task).get("cl_overlay_patches") or ():
        patches.append(PATCHES / "prysm" / f"{name}.patch")
    pf = task_dir(task) / "verifiers" / "cl_overlay.patch"
    if pf.is_file():
        patches.append(pf)
    if not patches:
        return None
    base = base_tree(task, "prysm")
    h = hashlib.sha256(base.name.encode())
    for p in patches:
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    d = CACHE / "overlays" / f"{task}-{h.hexdigest()[:12]}"
    done = d.with_name(d.name + ".built")      # marker beside the dir: the dir itself is copied over the candidate

    def build(tmp: Path) -> None:
        (tmp / "testing").mkdir(parents=True)
        shutil.copytree(base / "testing/spectest", tmp / "testing/spectest")
        subprocess.run(["git", "init", "-q", str(tmp)], check=True, capture_output=True)
        for p in patches:
            r = subprocess.run(["git", "apply", "--whitespace=nowarn", str(p)], cwd=tmp, capture_output=True, text=True)
            if r.returncode:
                shutil.rmtree(tmp / ".git", ignore_errors=True)
                raise HarnessError(f"{p.name} of {task} does not apply: {r.stderr[-400:]}")
        shutil.rmtree(tmp / ".git", ignore_errors=True)
    # built once under a lock; a built overlay (marker present) is never deleted while another scorer copies it
    return build_once(d, lambda x: done.exists() and x.is_dir(), build,
                      on_done=lambda x: done.write_text(" ".join(p.name for p in patches) + "\n"))


def task_runner_skips(task: str, vectors_dir: Path, vectors: list[Vector]) -> set[str]:
    """runner_skips of `task` exactly as its Prysm scoring computes them (the task's Prysm base, under its CL scoring
    overlay; the scored tree drops candidate edits to testing/spectest, so the candidate's tree has the same runners).
    Every CL client leaves these vectors out, so all clients count and run the same set."""
    from ..workspace.base_trees import base_tree
    return runner_skips(base_tree(task, "prysm"), cl_overlay(task), vectors_dir, vectors)

# --- docker plumbing -----------------------------------------------------------------------------------------------

def _run(args: list[str], stdin: bytes | None = None, timeout: float | None = None) -> tuple[int, str]:
    try:
        p = subprocess.run(args, input=stdin, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        return 124, ((e.stdout or b"").decode(errors="replace") + (e.stderr or b"").decode(errors="replace"))
    return p.returncode, p.stdout.decode(errors="replace") + p.stderr.decode(errors="replace")


# Idle watchdog: run "$@", kill it when its output file stops growing for $1 seconds or after $2 seconds in total.
WATCHDOG = r"""#!/bin/bash
idle=$1; cap=$2; shift 2
out=$(mktemp); start=$(date +%s)
"$@" >"$out" 2>&1 &
pid=$!
while kill -0 "$pid" 2>/dev/null; do
  sleep 1
  now=$(date +%s); m=$(stat -c %Y "$out")
  if [ $((now-m)) -gt "$idle" ] || [ $((now-start)) -gt "$cap" ]; then
    echo "@@HUNG"; kill -9 "$pid" 2>/dev/null; break
  fi
done >>"$out"
wait "$pid" 2>/dev/null; rc=$?
cat "$out"; echo "@@RC $rc"; rm -f "$out"
"""


class Container(_SyncBox):
    def __init__(self, candidate: Path, vectors: Path, workers: int, image: str, overlay: Path | None = None):
        self.candidate, self.vectors, self.workers, self.overlay = candidate, vectors, workers, overlay
        mounts = [f"{candidate.resolve()}:/src:ro", f"{vectors.resolve()}:/vectors:ro"]
        if overlay:
            mounts.append(f"{overlay.resolve()}:/overlay:ro")
        super().__init__(
            image, workdir="/", prefix="eipbench-cl-", cpus=max(workers, 1), memory="12g", pids_limit=8192,
            mounts=mounts, entrypoint="sleep", start_timeout=180, start_error=RuntimeError, label="CL scoring",
        )

    def put(self, path: str, data: bytes) -> None:
        self.put_bytes(path, data, chmod_x=True)


# --- go test output ------------------------------------------------------------------------------------------------

_RES = re.compile(r"^\s*--- (PASS|FAIL|SKIP): (\S+)")
_RUN = re.compile(r"^\s*=== RUN\s+(\S+)")


def parse_go_test(out: str, func: str) -> tuple[dict[str, str], list[str], bool, bool]:
    """-> ({sub-test path below func: PASS|FAIL|SKIP}, started order, finished normally, hung)."""
    res: dict[str, str] = {}
    started: list[str] = []
    prefix = func + "/"
    for line in out.splitlines():
        if (m := _RES.match(line)) and m.group(2).startswith(prefix):
            res.setdefault(m.group(2)[len(prefix):], m.group(1))
        elif (m := _RUN.match(line)) and m.group(1).startswith(prefix):
            started.append(m.group(1)[len(prefix):])
    hung = "@@HUNG" in out
    finished = (not hung) and bool(re.search(r"^(PASS|FAIL)\s*$", out, re.M))
    return res, started, finished, hung


def _alt(names: list[str] | set[str]) -> str:
    return "(?:" + "|".join(re.escape(n) for n in sorted(names)) + ")"


def run_pattern(func: str, leaves: list[tuple[str, ...]]) -> str:
    """-test.run regexp matching (a superset of) the leaves, one anchored alternation per level."""
    depth = len(leaves[0])
    levels = [{lf[i] for lf in leaves} for i in range(depth)]
    return "/".join([f"^{func}$"] + [f"^{_alt(s)}$" for s in levels])


def _chunks(items: list, n: int) -> list[list]:
    return [items[i:i + n] for i in range(0, len(items), n)]


# --- one chunk of vectors: resume after crashes --------------------------------------------------------------------

# A chunk is re-run after every crash / hang (each costs a process start); a candidate that crashes on (almost) every
# vector would need one run per vector, so the resumes stop after this many runs.
MAX_RUNS = 40


def run_chunk(box: Container, binary: str, cwd: str, func: str, vecs: list[Vector], idle: int) -> tuple[dict, dict]:
    """-> ({vector id: bool for decided vectors}, info). A vector the runner explicitly skips (`--- SKIP`) is left
    undecided (info["skipped"]). Every other vector without a verdict is failed: the vectors the runners skip for any
    candidate (runner_skips) are not in `vecs`, so a vector that never started is the candidate's doing, whether the
    run ended normally (a parent test that failed before its sub-tests: info["not_started"]) or the resumes stopped
    (MAX_RUNS runs, every one ended by a crash or a hang: info["gave_up"]). Dropping them would score the run on fewer
    vectors than the task's fixed total, and a crash-looping candidate on fewer vectors than a correct one."""
    byleaf = {v.leaf: v for v in vecs}
    remaining = set(byleaf)
    decided: dict[str, bool] = {}
    skipped: list[str] = []
    info = {"runs": 0, "crashes": 0, "hung": 0}
    last_rc = 0
    ended_normally = False
    while remaining and info["runs"] < MAX_RUNS:
        info["runs"] += 1
        leaves = sorted(remaining)
        pats = [run_pattern(func, part) for part in _chunks(leaves, CHUNK_MAX_NAMES)] if len(leaves[0]) == 1 \
            else [run_pattern(func, leaves)]
        out_all = ""
        for pat in pats:
            cmd = f"cd {cwd} && /usr/local/bin/wd {idle} {idle * max(len(leaves), 1) + 600} " \
                  f"{binary} -test.v -test.count=1 -test.run {shlex.quote(pat)}"
            rc, out = box.sh(cmd, timeout=idle * max(len(leaves), 1) + 900)
            out_all += out
        res, started, finished, hung = parse_go_test(out_all, func)
        m = re.findall(r"@@RC (\d+)", out_all)
        last_rc = int(m[-1]) if m else 124
        progress = False
        for leaf in list(remaining):
            r = res.get("/".join(leaf))
            if r == "PASS":
                decided[byleaf[leaf].id] = True
            elif r == "FAIL":
                decided[byleaf[leaf].id] = False
            elif r == "SKIP":
                skipped.append(byleaf[leaf].id)
            else:
                continue
            remaining.discard(leaf)
            progress = True
        if finished:
            ended_normally = True
            break                                   # normal exit: whatever never started is failed below
        info["hung" if hung else "crashes"] += 1
        # abnormal end: the vector running when it ended (last started without a verdict) is failed
        running = [s for s in started if byleaf.get(tuple(s.split("/"))) and tuple(s.split("/")) in remaining]
        if running:
            leaf = tuple(running[-1].split("/"))
            decided[byleaf[leaf].id] = False
            remaining.discard(leaf)
        elif not progress:
            for leaf in list(remaining):            # died before running anything (init panic, OOM, bad build)
                decided[byleaf[leaf].id] = False
            remaining.clear()
    if remaining:            # never started: the candidate's failure (runner_skips already left out the runners' own skips)
        info["not_started" if ended_normally else "gave_up"] = len(remaining)
        for leaf in remaining:
            decided[byleaf[leaf].id] = False
        remaining.clear()
    info["skipped"] = skipped
    info["last_rc"] = last_rc
    return decided, info


def run_chunk_fc_retry(box: Container, binary: str, cwd: str, func: str, vecs: list[Vector],
                       idle: int) -> tuple[dict, dict]:
    """run_chunk, then (fork_choice only) the failed vectors once more when there are at most FC_RETRY_MAX of them."""
    decided, info = run_chunk(box, binary, cwd, func, vecs, idle)
    if func.endswith("_Forkchoice"):
        failed = [v for v in vecs if decided.get(v.id) is False]
        if 0 < len(failed) <= FC_RETRY_MAX:
            again, _ = run_chunk(box, binary, cwd, func, failed, idle)
            info["fc_retried"] = [v.id for v in failed]
            info["fc_passed_on_retry"] = sorted(vid for vid, ok in again.items() if ok)
            for vid in info["fc_passed_on_retry"]:
                decided[vid] = True
    return decided, info


# --- public API ----------------------------------------------------------------------------------------------------

# Hidden vector runners left out of a task's `cl` score (user 2026-12-06 "remove all those", after the cross-layer
# flakiness scan): synchronous-l1-l2-composability's BenchFork containers carry fields that Prysm's shared Gloas
# operations / ssz_static runners cannot decode, so no candidate passes them (0/13 models); request-outcome-receipts
# wires its own runners and keeps them. tests.json `cl` counts without them.
EXCLUDED_RUNNERS: dict[str, frozenset[str]] = {
    "synchronous-l1-l2-composability": frozenset({"operations", "ssz_static"}),
}
# Hidden vectors left out of a task's `cl` score by case-name substring (2026-12-06, CL Large flakiness scan): the 6
# post-quantum-lean *_invalid_*leaf_oob vectors count a rejection at block decoding as a failure (the spectest runner
# accepts decode-time rejections only for list limits), against "an invalid case passes on any rejection".
EXCLUDED_CASES: dict[str, tuple[str, ...]] = {
    "post-quantum-lean-consensus": ("leaf_oob",),
}


def excluded_cases(task: str) -> tuple[str, ...]:
    """Case-name substrings left out of a task's `cl` score on every CL client: its EXCLUDED_CASES entry and its
    task.yaml `hidden_exclude` (config.hidden_exclude). tests.json `cl` counts without them."""
    from ..config import hidden_exclude, task_name
    try:
        name = task_name(task)
    except ValueError:          # a task this checkout does not know
        return EXCLUDED_CASES.get(task, ())
    return EXCLUDED_CASES.get(name, ()) + hidden_exclude(name)


def score_cl(candidate_prysm_src: Path, vectors_dir: Path, *, workers: int = 2,
             timeout_per_vector: int = 120, overlay: Path | None = None,
             exclude_runners: frozenset[str] = frozenset(), exclude_cases: tuple[str, ...] = ()) -> ClResult:
    """`overlay`: a directory laid over the candidate copy before building (the task's hidden spectest runners; the
    candidate's own testing/ edits are never used). The Go names the overlay uses that the candidate's tree does not
    declare are resolved to the tree's own declarations of the same consensus-spec name (eip_bench.scorers.cl_spec_names:
    the agent's spec names containers and functions client-neutrally, never by a client's identifiers)."""
    t0 = time.time()
    candidate_prysm_src, vectors_dir = Path(candidate_prysm_src), Path(vectors_dir)
    vectors = list_vectors(vectors_dir)
    scored = [v for v in vectors if v.func]
    extra: dict = {"unwired": defaultdict(int), "image": IMAGE}
    for v in vectors:
        if not v.func:
            extra["unwired"][f"{v.runner}/{v.handler}"] += 1
    extra["unwired"] = dict(extra["unwired"])
    if exclude_runners:   # EXCLUDED_RUNNERS: not scored for any candidate (n does not depend on the candidate)
        extra["excluded_runners"] = {r: sum(1 for v in scored if v.runner == r) for r in sorted(exclude_runners)}
        scored = [v for v in scored if v.runner not in exclude_runners]
    if exclude_cases:     # EXCLUDED_CASES: not scored for any candidate
        extra["excluded_cases"] = sum(1 for v in scored if any(p in v.case for p in exclude_cases))
        scored = [v for v in scored if not any(p in v.case for p in exclude_cases)]
    # the vectors the runners never start for any candidate are not scored at all (n does not depend on the candidate)
    runner_skipped = runner_skips(candidate_prysm_src, overlay, vectors_dir, scored)
    scored = [v for v in scored if v.id not in runner_skipped]
    extra["runner_skips"] = len(runner_skipped)
    per_vector: dict[str, bool] = {v.id: False for v in scored}      # absent => failed
    presets = sorted({v.preset for v in scored})
    skipped: list[str] = []
    if not scored:
        raise HarnessError(f"no wired CL vectors in {vectors_dir}")

    with Container(candidate_prysm_src, vectors_dir, workers, IMAGE, overlay) as box:
        # --no-preserve=ownership: the container drops every capability (no CAP_CHOWN), and on a Linux host the bind-
        # mounted trees keep the host user's uid, so `cp -a` failed to restore it.
        # On macOS, hosts show the files as root's. Contents, modes and mtimes are copied as before.
        setup = (f"set -e; rm -rf {WORKDIR}; mkdir -p {WORKDIR}; cp -a --no-preserve=ownership /src/. {WORKDIR}/; "
                 + ("cp -a --no-preserve=ownership /overlay/. " + WORKDIR + "/; " if overlay else "") + f"cd {WORKDIR}; "
                 "rm -rf third_party/testdata; mkdir -p third_party/testdata; ln -s /vectors third_party/testdata/tests")
        rc, out = box.sh(setup, SETUP_TIMEOUT)
        if rc != 0:   # copying the trees in / linking the vectors: the harness, never the candidate
            raise HarnessError(f"CL scorer setup failed: {out[-500:]}")
        box.put("/usr/local/bin/wd", WATCHDOG.encode())
        names, names_report = resolve_spec_names(candidate_prysm_src, overlay)
        for rel, src in names.items():          # aliases in the scoring copy only (none when the tree has the names)
            box.put(f"{WORKDIR}/{rel}", src.encode())
        if names_report["aliased"] or names_report["unresolved"]:
            extra["spec_names"] = names_report

        jobs: list[tuple[str, str, str, list[Vector]]] = []     # (binary, cwd, func, vectors)
        build_s = time.time()
        for preset in presets:
            pkg = f"./testing/spectest/{preset}/{FORK}"
            binary = f"/tmp/spec_{preset}.test"
            tags = "-tags minimal " if preset == "minimal" else ""      # Prysm selects the preset with a build tag
            rc, out = box.sh(f"cd {WORKDIR} && go test -c {tags}-o {binary} {pkg}", BUILD_TIMEOUT)
            if rc == 124:   # the build did not finish in BUILD_TIMEOUT: the machine, not the candidate
                raise HarnessError(f"CL spec-test build ({preset}) exceeded {BUILD_TIMEOUT}s: {out[-500:]}")
            if rc != 0:
                from ..infra import classify_failure
                if why := classify_failure(out, "go"):
                    raise HarnessError(f"CL spec-test build ({preset}) was cut: {why}")
                extra.setdefault("build_errors", {})[preset] = out[-2000:]
                continue                                          # this preset's vectors stay failed
            by_func: dict[str, list[Vector]] = defaultdict(list)
            for v in scored:
                if v.preset == preset:
                    by_func[v.func].append(v)
            for func, vs in sorted(by_func.items()):
                if vs[0].runner == "ssz_static":
                    types = sorted({v.handler for v in vs})
                    for group in _chunks(types, SSZ_TYPES_PER_CHUNK):
                        jobs.append((binary, f"{WORKDIR}/testing/spectest/{preset}/{FORK}", func,
                                     [v for v in vs if v.handler in group]))
                else:
                    jobs.append((binary, f"{WORKDIR}/testing/spectest/{preset}/{FORK}", func, vs))
        extra["build_seconds"] = round(time.time() - build_s)

        infos: list[dict] = []
        ex = ThreadPoolExecutor(max_workers=max(workers, 1))
        try:
            futs = [ex.submit(run_chunk_fc_retry, box, b, cwd, f, vs, timeout_per_vector) for b, cwd, f, vs in jobs]
            for fut in futs:
                decided, info = fut.result()
                per_vector.update(decided)
                skipped += info.pop("skipped")
                infos.append(info)
        except BaseException:
            # interrupted (SIGTERM -> SystemExit) or a chunk crashed: do not wait for the other chunks; removing the
            # container on the way out ends their `docker exec`
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        ex.shutdown()
    # vectors a runner explicitly skipped (--- SKIP) are not scored
    for sid in skipped:
        per_vector.pop(sid, None)
    extra["skipped"] = len(skipped)
    extra["crashes"] = sum(i["crashes"] for i in infos)
    extra["hung"] = sum(i["hung"] for i in infos)
    extra["gave_up"] = sum(i.get("gave_up", 0) for i in infos)
    extra["not_started"] = sum(i.get("not_started", 0) for i in infos)
    extra["jobs"] = len(infos)
    if any("fc_retried" in i for i in infos):
        extra["fc_retried"] = sorted(v for i in infos for v in i.get("fc_retried", ()))
        extra["fc_passed_on_retry"] = sorted(v for i in infos for v in i.get("fc_passed_on_retry", ()))
    groups: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    by_id = {v.id: v for v in scored}
    for vid, ok in per_vector.items():
        g = groups[by_id[vid].runner]
        g["total"] += 1
        g["passed"] += int(ok)
    n = len(per_vector)
    score = sum(per_vector.values()) / n if n else 0.0
    return ClResult(per_vector, dict(groups), score, time.time() - t0, extra)


# --- derived image -------------------------------------------------------------------------------------------------

def build_image(reference_src: Path, tag: str = IMAGE, base: str = BASE_IMAGE, cpus: int = 4) -> None:
    """Derive `tag` from the Prysm scoring image, warming the Go build cache with the spectest packages of a
    reference tree (stock Prysm with BenchFork). Runs in a throw-away container limited to `cpus`
    (the machine runs timing-sensitive jobs) and commits it, so no `docker build` CPU limits are needed."""
    reference_src = Path(reference_src)
    name = f"eipbench-cl-warm-{uuid.uuid4().hex[:8]}"
    with tempfile.TemporaryDirectory() as ctx:
        tarf = Path(ctx) / "src.tar"
        with tarf.open("wb") as f:
            if (reference_src / ".git").exists():   # a checkout: tracked files only
                ls = subprocess.run(["git", "-C", str(reference_src), "ls-files", "-z"], capture_output=True, check=True).stdout
                subprocess.run(["tar", "--null", "-T", "-", "-cf", "-"], input=ls, cwd=reference_src, check=True, stdout=f)
            else:                                   # an exported base tree (eip_bench.workspace.base_trees): every file
                subprocess.run(["tar", "--exclude=./.exported", "-cf", "-", "."], cwd=reference_src, check=True, stdout=f,
                               env={**os.environ, "COPYFILE_DISABLE": "1"})
        try:
            subprocess.run(["docker", "run", "-d", "--name", name, "--cpus", str(cpus), "--entrypoint", "sleep", base,
                            "infinity"], check=True)
            subprocess.run(["docker", "exec", name, "mkdir", "-p", "/work/warm"], check=True)
            with tarf.open("rb") as f:
                subprocess.run(["docker", "exec", "-i", name, "tar", "-x", "-C", "/work/warm"], stdin=f, check=True)
            subprocess.run(["docker", "exec", "-w", "/work/warm", name, "bash", "-c",
                            f"GOPROXY=off go test -count=1 -run '^$' ./testing/spectest/mainnet/{FORK} && "
                            f"GOPROXY=off go test -count=1 -tags minimal -run '^$' ./testing/spectest/minimal/{FORK} "
                            "&& rm -rf /work/warm"], check=True)
            subprocess.run(["docker", "commit", "--change", "ENTRYPOINT []", "--change", 'CMD ["bash"]', name, tag],
                           check=True)
        finally:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[1] == "build-image":
        from eip_bench.workspace.base_trees import stock_prysm
        build_image(Path(argv[2]) if len(argv) > 2 else stock_prysm())
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))


def score_cl_for(cl_role, tree: Path, vectors_dir: Path, *, task: str, overlay: Path | None = None):
    """Hidden CL vectors on the candidate's own spec-test runner, the runner the `cl` component scores that client's rows
    with: Prysm's (`score_cl`, with the task's runner `overlay`) or Lighthouse's ef_tests
    (`clients.lighthouse.score_tree_vectors`; `tree` is then the gated Lighthouse tree). The same vectors on every
    client, each through its own runner (as the `cl` component does): what CL verifier checks that score vectors use.
    Both results have `.per_vector` / `.score`; a Lighthouse result also has `.extra["exec_seconds"]`, the vectors' run
    time without the ef_tests build (a Prysm `go test` compiles inside its own timed run)."""
    if on_lighthouse(cl_role):
        from ..clients.lighthouse import score_tree_vectors
        r = score_tree_vectors(Path(tree), task, Path(vectors_dir))
        r.extra["exec_seconds"] = _lh_run_seconds(r)
        return r
    return score_cl(tree, vectors_dir, overlay=overlay)


def on_lighthouse(cl_role) -> bool:
    """Whether a CL verifier check runs on a Lighthouse row (its --cl-role is the candidate's Lighthouse devnet role)."""
    return getattr(cl_role, "client", "") == "lighthouse"


def _lh_run_seconds(r) -> float:
    """The vectors' run time of a Lighthouse result: its runs (.extra["run_seconds"]), else its wall time less the
    ef_tests builds."""
    runs = r.extra.get("run_seconds")
    if runs:
        return float(sum(runs.values()))
    builds = r.extra.get("build_seconds") or {}          # {build label: seconds}
    return max(0.0, float(r.seconds) - float(sum(builds.values())))


# --- Go `-race` spectest checks on Lighthouse (user decision 2026-12-10, "A") --------------------------------------

def _go_split(pattern: str) -> list[list[str]]:
    """Go's testing.splitRegexp: alternatives (a `|` outside brackets / parentheses), each split into one regexp per
    test level at a `/` outside brackets / parentheses."""
    alts: list[list[str]] = []
    cur: list[str] = []
    cs = cp = i = 0
    s = pattern
    while i < len(s):
        ch = s[i]
        if ch == "[":
            cs += 1
        elif ch == "]":
            cs = max(cs - 1, 0)
        elif ch == "(" and cs == 0:
            cp += 1
        elif ch == ")" and cs == 0:
            cp -= 1
        elif ch == "\\":
            i += 1
        elif ch in "/|" and cs == 0 and cp == 0:
            cur.append(s[:i])
            s, i = s[i + 1:], 0
            if ch == "|":
                alts.append(cur)
                cur = []
            continue
        i += 1
    cur.append(s)
    return [*alts, cur]


def _go_level_match(levels: list[str], path: tuple[str, ...]) -> tuple[bool, bool]:
    """(ok, partial) of Go's simpleMatch.matches: every level of `path` the pattern has matches (an unanchored search,
    as Go's matchString); partial when the path has fewer levels than the pattern."""
    for pat, name in zip(levels, path):
        if not re.search(pat, name):
            return False, False
    return True, len(path) < len(levels)


def go_test_selects(path: tuple[str, ...], run: str, skips: tuple[str, ...] | list[str] = ()) -> bool:
    """Whether `go test -run <run> [-skip <skip>]...` runs the (sub)test `path` (the test function, then its sub-test
    names), as Go's testing matcher decides it: a `-run` alternative matches every level of the path it has, and no
    `-skip` alternative matches the path completely (a partial -skip match never skips)."""
    if not any(_go_level_match(levels, path)[0] for levels in _go_split(run)):
        return False
    for skip in skips:
        for levels in _go_split(skip):
            ok, partial = _go_level_match(levels, path)
            if ok and not partial:
                return False
    return True


def go_run_vectors(vectors: list[Vector], runs: list[tuple[str, str]],
                   skips: tuple[str, ...] | list[str] = ()) -> list[Vector]:
    """The hidden vectors a Go spectest check's `go test` runs: the vectors of each (preset, -run pattern) of `runs`
    (the preset's benchfork package) whose test function and sub-test path (Vector.func, Vector.leaf) the pattern
    selects, less the -skip patterns."""
    return [v for v in vectors if v.func and any(v.preset == preset and go_test_selects((v.func, *v.leaf), run, skips)
                                                 for preset, run in runs)]


def lighthouse_spectest_check(tree, task: str, runs: list[tuple[str, str]], *, wall_s: float, what: str,
                              skips: tuple[str, ...] | list[str] = ()) -> dict:
    """The Lighthouse form of a CL verifier's Go `-race` spectest check (user decision 2026-12-10, "A"): the hidden
    vectors the check's `go test` runs on Prysm (go_run_vectors: its (preset, -run) pairs and -skip patterns) run on the
    candidate's own Lighthouse ef_tests (clients.lighthouse.score_tree_vectors, the runner of the `cl` component: the
    vectors Prysm's runners never start are left out as on every client), only them (an isolated vector tree), under
    the check's wall-time bound `wall_s` (its `go test` limit; the ef_tests build is left out, as Go's -timeout leaves
    the compile out). Passes when every one of them passes, the runner did not crash and their run took at most
    `wall_s`. Rust has no race detector: the vectors and the bound are the check. -> a verifier check record."""
    from ..clients.lighthouse import score_tree_vectors
    from ..config import task_data
    t0 = time.time()
    vdir = task_data(task, "cl-vectors")
    if not vdir.is_dir():
        raise HarnessError(f"no CL vectors at {vdir}")
    want = {v.id for v in go_run_vectors(list_vectors(vdir), runs, skips)}
    if not want:
        raise HarnessError(f"{task}: no hidden vector matches the check's go test selection {runs} (skips {skips})")
    r = score_tree_vectors(Path(tree), task, vdir, only=lambda v: v.id in want, isolate=True)
    run_s = round(_lh_run_seconds(r), 1)
    n, bad = len(r.per_vector), sorted(k for k, ok in r.per_vector.items() if not ok)
    crashes = sum(int(i.get("crashes", 0)) for i in (r.extra.get("runs") or {}).values())
    builds = r.extra.get("build_seconds") or {}
    head = (f"{what}: {n - len(bad)}/{n} hidden vectors passed on the candidate's Lighthouse ef_tests in {run_s}s "
            f"(bound {wall_s:g}s, the ef_tests build of {round(sum(builds.values()))}s not counted)")
    notes = []
    if r.not_supported:
        notes.append(f"{len(r.not_supported)} with no Lighthouse runner not counted")
    if r.skipped:
        notes.append(f"{len(r.skipped)} SKIP")
    head += "".join(f"; {x}" for x in notes)
    out = {"seconds": round(time.time() - t0, 2), "lighthouse_vectors": {"n": n, "failed": bad[:20],
                                                                         "run_seconds": run_s}}
    if r.extra.get("build_errors"):
        return {**out, "pass": False, "detail": f"{what}: the candidate's ef_tests do not build: "
                + str(next(iter(r.extra["build_errors"].values())))[-1500:]}
    if not n:
        raise HarnessError(f"{head}: none of the {len(want)} selected vectors ran on Lighthouse")
    if crashes:
        tails = [i.get("crash_tail", "") for i in (r.extra.get("runs") or {}).values() if i.get("crashes")]
        return {**out, "pass": False, "detail": f"{head}; the runner crashed:\n{(tails or [''])[0][-1200:]}"}
    if bad:
        errs = r.extra.get("errors") or {}
        return {**out, "pass": False, "detail": f"{head}; failed: " + ", ".join(
            f"{b}" + (f" ({errs[b][:200]})" if b in errs else "") for b in bad[:10])}
    if run_s > wall_s:
        return {**out, "pass": False, "detail": f"{head}: over the bound"}
    return {**out, "pass": True, "detail": head}
