"""The `cl` component on Lighthouse: the task's hidden consensus-spec vectors run by Lighthouse's own ef_tests.

Lighthouse's ef_tests read `testing/ef_tests/consensus-spec-tests/tests/<preset>/<fork>/<runner>/<handler>/<suite>/
<case>`, exactly the layout of the task's vectors (BenchFork is `ForkName::BenchFork`, directory `benchfork`). The
BenchFork scaffold (patches/lighthouse/benchfork.patch) adds opt-in switches to the runner, all used here:

    EF_TESTS_FORKS=benchfork     only the benchfork directories run (a missing handler directory is skipped)
    EF_TESTS_REPORT_CASES=1      one `EF-CASE PASS|FAIL|SKIP <path>` line per vector; a panic in a case, or a vector
                                 the candidate cannot decode, fails that vector alone
    EF_TESTS_SKIP_FULL_EPOCH=1   epoch_processing vectors score the sub-transition only, like Prysm's runner

plus the scorer's own runner overlay (lighthouse_ef_runners.patch): with EF_TESTS_REPORT_CASES a failed case no longer
panics its handler (the EF-CASE lines are the verdicts; upstream's panic would skip every later handler of the same
test fn, e.g. rewards leak/random after basic), task-named fork_choice / rewards handler dirs run, the fork choice
runner's mock EL accepts every payload (pyspec's stub), the parent_execution_payload runner builds the pubkey cache
a node always has (without it the parent payload's withdrawal / consolidation requests were silently skipped), and a
sanity/blocks vector whose block the candidate cannot decode fails, also when it expects the block to be rejected (the
rejection has to come from the state transition, not from a type the candidate lacks), except where Prysm's runners
take a decoding rejection as the rejection (EF_TESTS_LIST_LIMIT below) and except a signature that is not a valid BLS
point: Lighthouse's `Signature` decompresses the point, so such a block is rejected at decoding (upstream's
InvalidBLSInput) where Prysm, which keeps the bytes, rejects it when it verifies the signature. That is the rejection on
both clients (sanity/blocks and finality: when the blocks of the suite's valid vectors decode; fork_choice: a block or
envelope the step expects to be invalid). A vector that does not load is listed with its error (EF-ERR), as one that
fails in the state transition is.

The overlay also makes the runners read a vector as Prysm's runners do (eip_bench.scorers.cl, the whole-chain bases'
testing/spectest): the same fork schedule and the same meta.yaml keys, so a vector means the same on both clients.
    fork_choice   meta.yaml `fork_epoch`: the vector starts in Gloas and upgrades to BenchFork at that epoch (anchor
                  state and blocks decode by slot against that schedule); a `valid: false` block must not import; the
                  chain starts from the vector's anchor block when the client's own genesis block for the anchor
                  state is another block, as Prysm's runner always starts from it (vectors made before pyspec's
                  post-Gloas genesis helper copied the state's bid into the genesis body carry an empty genesis bid,
                  which a genesis_block that copies it never derives: every case failed in setup); an
                  `execution_payload` step without `valid` is valid (consensus-specs' format, Prysm's runner;
                  upstream requires the key, so such vectors did not load); the task checks the tasks' Prysm runner
                  overlays read from the node's Beacon API handlers (<task>/verifiers/cl_overlay.patch) are read
                  after the head update from the candidate's own HTTP API server on the case's chain (http_api's
                  test_utils server, on loopback; OVERLAY_LOCK_DEPS: the lock lists the dependency), from the same
                  endpoints in the same order, whatever route serves them: `confirmed_head_root` from GET
                  /eth/v1/beacon/headers/confirmed, `fast_confirmed_root` from GET .../headers/fast_confirmed, else
                  GET /eth/v1/beacon/states/head/finality_checkpoints `fast_confirmed_root`. Upstream's Checks deny
                  unknown keys, so every case asserting one did not load; reading them only as http_api `BlockId`s
                  failed every three-slot-finality candidate, which all serve .../headers/fast_confirmed from a
                  route of their own (the spec names the path, not a block id). An `attestation` step whose target
                  is not a checkpoint of its own slot's epoch (three-slot-finality: a slot checkpoint,
                  `target.epoch` is a slot) is indexed by the candidate's own attestation committee lookup (beacon_chain
                  obtain_indexed_attestation_and_committees_per_slot, its gossip and API path), as Prysm's runner hands
                  every attestation to the client's OnAttestation; upstream indexes it from the target block's state
                  advanced to the start of epoch `target.epoch`, whose committee caches no longer cover the
                  attestation's slot, so it failed for every candidate whose committee lookup is Lighthouse's own
    fork          BenchFork is scheduled at the pre-state's epoch (the upgrade runs at the start of the fork epoch);
                  the vector is read from its pre and post states alone, as Prysm's runner reads it, as an upgrade to
                  the fork the handler directory names: its meta.yaml is not read. Upstream requires the file and
                  asserts that its one key, `fork`, names the handler's fork, so the fork vectors that carry none, or
                  one naming the pre-state's fork (`fork: gloas`), failed to load on every Lighthouse row
    sanity/slots  meta.yaml `max_seconds` bounds the slot processing
    transition    without a post state, a rejected block after meta.yaml `fork_block` passes, one up to it fails
    config.yaml   not applied, as on Prysm (it schedules every fork at genesis like the runner's own spec; the keys it
                  omits would take Config's mainnet defaults)
    list limits   EF_TESTS_LIST_LIMIT=1, set exactly for the tasks whose Prysm scoring applies spectest-listlimit (a
                  whole-chain Prysm base: eip_bench.scorers.cl_spectest.prysm_wholechain): a block or envelope the
                  vector expects to be rejected may be rejected at decoding for a list over the compiled-in maximum
                  (ssz_types "... items exceeds maximum of ..."); sanity/blocks also takes any decoding error of the last
                  block of an over-cap vector (*too_many*, *over_limit*) when every block of the suite's vectors with a
                  post state decodes. Elsewhere a block that does not decode still fails the vector
    effective balances above the fork's maximum (synthetic states, e.g. a flaw task's 2**44..2**47 Gwei validators):
                  the epoch_processing and sanity/blocks runners grow the epoch cache's base-reward table to the state's
                  largest balance (the client's own initialize_epoch_cache; Prysm computes a base reward for any
                  balance, Lighthouse's table stops at the maximum), before each sub-transition, slot and block
    no active validator in an epoch: epoch_processing builds no committee cache for it (Prysm's runner builds none;
                  upstream's unwrap panicked)

Which vectors count. Exactly the vectors Prysm's scorer counts (a (runner, handler) in eip_bench.scorers.cl_spectest.RUNNERS),
so totals stay comparable; vectors Prysm does not wire either (gossip, ...) are `unwired`, as on Prysm. The vectors
Prysm's runners never start for any candidate (`runner_skips`: case names on the skip maps of the task's Prysm runners,
e.g. the list-limit cases Prysm rejects at decoding, and bls_setting 2; eip_bench.scorers.cl_spectest.task_runner_skips) are
left out up front, as on Prysm, so both clients count the same set (tests.json `cl`). Of the rest, a
vector whose (runner, handler) - ssz_static: whose type - has no Lighthouse runner (WIRED below: custom task runners
such as operations/rotation_request, ssz_static types Lighthouse does not know) is `not_supported`, listed per vector
and never scored. A vector a Lighthouse runner reports SKIP (bls_setting the build cannot honour, a known upstream
failure) is not scored either, as on Prysm. Everything else is PASS or FAIL.

One scoring run: a fresh `--network none` container from the scoring image (sandbox/lighthouse/build.sh: the stock tree
at /lighthouse with a warm /target), the gated candidate tree (+ the runner overlay) synced into /lighthouse by content
(rsync -c: only changed files get new mtimes, so cargo rebuilds only what the candidate touched), vectors mounted
read-only, `cargo test --no-run` of the ef_tests binary, then the binary itself. A run that ends abnormally (abort,
segfault, the wall limit) is resumed: the vectors without a verdict are re-run one handler at a time, then one vector
at a time, each in a vector tree holding only them; a vector that still crashes, hangs or reports nothing fails.
"""
from __future__ import annotations

import re
import shlex
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..errors import HarnessError
from ..scorers.cl_spectest import Vector, list_vectors
from ..scorers.container import SyncBox as _SyncBox

WORKDIR = "/lighthouse"
VEC_LINK = f"{WORKDIR}/testing/ef_tests/consensus-spec-tests/tests"
EF_FEATURES = {"minimal": "ef_tests,spec-minimal", "mainnet": "ef_tests"}
JOBS = 8
BUILD_TIMEOUT = 3600
SETUP_TIMEOUT = 900
ISO_TIMEOUT = 300            # one handler's or one vector's isolated re-run
OK_RCS = (0, 101)            # libtest: 0 all passed, 101 some test failed; anything else is a crash or the wall limit

# (runner, handler) pairs Lighthouse's ef_tests (stock BenchFork scaffold + lighthouse_ef_runners.patch) report at
# BenchFork, and the ssz_static types they know there: measured, never guessed. A pair listed here that did not report
# would turn its vectors into failures; one missing is only reported not_supported. Sources: the probe over one vector
# per (runner, handler) / ssz type of every task's hidden vectors (python -m eip_bench.clients.lighthouse_spectest probe,
# 2026-11-15), and the scoping report's stock-vector run (the operations and epoch_processing handlers no task vector
# uses yet: block_header, builder_exit_request, eth1_data_reset, participation_flag_updates, randao_mixes_reset).
# Not measured yet, so not_supported until probed: random, light_client, networking/get_custody_groups and
# compute_columns_for_custody_group. fork_choice and rewards run any handler directory (the overlay).
WIRED_ANY_HANDLER = frozenset({"fork_choice", "rewards"})
WIRED: frozenset[str] = frozenset({
    "epoch_processing/builder_pending_payments", "epoch_processing/effective_balance_updates",
    "epoch_processing/eth1_data_reset", "epoch_processing/historical_summaries_update",
    "epoch_processing/inactivity_updates", "epoch_processing/justification_and_finalization",
    "epoch_processing/participation_flag_updates", "epoch_processing/pending_consolidations",
    "epoch_processing/pending_deposits", "epoch_processing/pending_deposits_churn",
    "epoch_processing/proposer_lookahead", "epoch_processing/ptc_window", "epoch_processing/randao_mixes_reset",
    "epoch_processing/registry_updates", "epoch_processing/rewards_and_penalties", "epoch_processing/slashings",
    "epoch_processing/slashings_reset", "epoch_processing/sync_committee_updates",
    "finality/finality", "fork/fork", "sanity/blocks", "sanity/slots", "transition/core",
    "operations/attestation", "operations/attester_slashing", "operations/block_header",
    "operations/bls_to_execution_change", "operations/builder_deposit_request", "operations/builder_exit_request",
    "operations/consolidation_request", "operations/deposit_request", "operations/execution_payload_bid",
    "operations/parent_execution_payload", "operations/payload_attestation", "operations/proposer_slashing",
    "operations/sync_aggregate", "operations/voluntary_exit", "operations/voluntary_exit_churn",
    "operations/withdrawal_request", "operations/withdrawals",
    # ssz_static (fake_crypto build); IndexedPayloadAttestation does not report at BenchFork
    *(f"ssz_static/{t}" for t in (
        "Attestation", "AttestationData", "BeaconBlock", "BeaconBlockBody", "BeaconBlockHeader", "BeaconState",
        "ExecutionPayload", "ExecutionPayloadEnvelope", "ExecutionRequests", "IndexedAttestation", "PayloadAttestation",
        "PayloadAttestationData", "PayloadAttestationMessage", "SignedBeaconBlock", "SignedBeaconBlockHeader",
        "SignedExecutionPayloadEnvelope", "SingleAttestation")),
})


def wired_key(v: Vector) -> str:
    return f"{v.runner}/{v.handler}"


def lh_wired(v: Vector) -> bool:
    return v.runner in WIRED_ANY_HANDLER or wired_key(v) in WIRED


@dataclass
class LhClResult:
    per_vector: dict[str, bool]                  # scored vectors only
    not_supported: list[str]                     # Prysm-wired vectors with no Lighthouse runner
    skipped: list[str]                           # SKIP verdicts (not scored)
    unwired: dict[str, int]                      # no runner on Prysm either (as eip_bench.scorers.cl)
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)
    runner_skips: list[str] = field(default_factory=list)   # Prysm's runners never start them: no client counts them

    @property
    def score(self) -> float:
        n = len(self.per_vector)
        return sum(self.per_vector.values()) / n if n else 0.0

    def groups(self) -> dict[str, dict[str, int]]:
        g: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
        for vid, ok in self.per_vector.items():
            r = vid.split("/")[2]
            g[r]["total"] += 1
            g[r]["passed"] += int(ok)
        return dict(g)


class Container(_SyncBox):
    def __init__(self, image: str, tree: Path, vectors: Path, cpus: int = JOBS, env: str = ""):
        self.tree, self.vectors, self.cpus, self.env = tree, vectors, cpus, env
        super().__init__(
            image, workdir=WORKDIR, prefix="eipbench-lhcl-", cpus=cpus, memory="24g", pids_limit=8192,
            mounts=(f"{tree.resolve()}:/src:ro", f"{vectors.resolve()}:/vectors:ro"),
            entrypoint="sleep", start_timeout=180, label="the Lighthouse CL scoring",
        )


# rsync by content into the warm tree: unchanged files keep their mtimes, so cargo rebuilds only what changed. Build
# outputs that live in the source tree (extracted genesis states) and the vectors link are kept.
def sync_cmd(src: str = "/src") -> str:
    """The shell command that syncs the candidate tree at `src` (in the container) into the warm tree by content."""
    return (f"test -f {src}/Cargo.toml || {{ echo 'the candidate tree is not mounted at {src} (not a docker-shared path?)'; "
            "exit 3; }; "
            "rsync -rc --delete --exclude=/.git --exclude=/.exported --exclude=/target "
            "--exclude=/testing/ef_tests/consensus-spec-tests --exclude=/testing/ef_tests/.accessed_file_log.txt "
            f"--filter='P genesis.ssz' {src}/ " + WORKDIR + "/")


SYNC = sync_cmd()



def ef_build(features: str) -> str:
    """The cargo command that builds the ef_tests binary of one feature set (warmed in the scoring image:
    sandbox/lighthouse/build.sh, eip_bench.scorers.cargo_cache.lighthouse_warm_commands)."""
    return (f"CARGO_NET_OFFLINE=true cargo test --release --locked -j {JOBS} -p ef_tests --features {features} "
            "--test tests --no-run")


# Not anchored at the line start: libtest prints "test <name> ... " and its "ok" in separate writes, so with
# --nocapture an EF-CASE line can follow another test's unfinished status line (println! itself is one write).
_CASE = re.compile(r"EF-CASE (PASS|FAIL|SKIP) \S*?/consensus-spec-tests/tests/(\S+)")
_EXE = re.compile(r"Executable tests/tests\.rs \((\S+)\)")


def parse_cases(out: str) -> dict[str, str]:
    """{vector id: PASS|FAIL|SKIP}; a vector reported more than once takes its worst verdict (FAIL > SKIP > PASS)."""
    rank = {"PASS": 0, "SKIP": 1, "FAIL": 2}
    res: dict[str, str] = {}
    for verdict, vid in _CASE.findall(out):
        if vid not in res or rank[verdict] > rank[res[vid]]:
            res[vid] = verdict
    return res


_ERR = re.compile(r"EF-ERR \S*?/consensus-spec-tests/tests/(\S+) (.*)$", re.M)


def parse_errors(out: str) -> dict[str, str]:
    """{vector id: the runner's error (truncated)} of the failed vectors (EF-ERR lines of the runner overlay)."""
    return {vid: msg[:300] for vid, msg in _ERR.findall(out)}


def _run_binary(box: Container, binary: str, link_to: str, threads: int, timeout: int, filt: str = "") -> tuple[int, str]:
    env = "EF_TESTS_FORKS=benchfork EF_TESTS_REPORT_CASES=1 EF_TESTS_SKIP_FULL_EPOCH=1 RUST_BACKTRACE=0"
    if getattr(box, "env", ""):
        env += " " + box.env
    cmd = (f"ln -sfn {shlex.quote(link_to)} {VEC_LINK} && cd {WORKDIR}/testing/ef_tests && "
           f"{env} timeout -s KILL {timeout} {binary} {shlex.quote(filt) if filt else ''} --test-threads {threads} "
           "--nocapture > /tmp/ef.out 2>&1; "
           f"rc=$?; cat /tmp/ef.out; echo \"@@RC $rc\"")
    rc, out = box.sh(cmd, timeout=timeout + 300)
    m = re.findall(r"@@RC (\d+)", out)
    return (int(m[-1]) if m else 124), out


def _iso_tree(box: Container, vids: list[str], n: int | str) -> str:
    """A vector tree in the container holding only `vids` (copies from /vectors), at /work/iso<n>. `cp -R`, not `cp -a`:
    the container runs with every capability dropped, so preserving the owner of a Linux host's vector files (not root)
    fails (EPERM on chown); the runner only reads them."""
    d = f"/work/iso{n}"
    script = f"rm -rf {d} && mkdir -p {d} && cd /vectors && " + " && ".join(
        f"mkdir -p {d}/{shlex.quote(str(Path(v).parent))} && cp -R {shlex.quote(v)} {d}/{shlex.quote(v)}" for v in vids)
    rc, out = box.sh(script, timeout=600)
    if rc != 0:
        raise HarnessError(f"Lighthouse CL scorer: cannot build an isolated vector tree: {out[-300:]}")
    return d


def run_vectors(box: Container, binary: str, vids: list[str], timeout: int, filt: str = "",
                root: str = "/vectors") -> tuple[dict[str, str], dict]:
    """Verdicts of `vids` (all of one preset and build): one run over the vector tree `root` (the whole hidden set, or
    a tree of only `vids`: _iso_tree; only the test fns matching `filt`), then isolated re-runs of whatever an abnormal
    end left without a verdict. -> ({vector id: verdict}, info)."""
    info: dict = {"runs": 1, "crashes": 0, "isolated": 0}
    rc, out = _run_binary(box, binary, root, JOBS, timeout, filt)
    verdicts = {k: v for k, v in parse_cases(out).items() if k in set(vids)}
    info["rc"] = rc
    info["errors"] = {k: e for k, e in parse_errors(out).items() if k in set(vids)}
    if rc in OK_RCS:
        return verdicts, info
    info["crashes"] += 1
    info["crash_tail"] = out[-1500:]
    pending = [v for v in vids if v not in verdicts]
    by_handler: dict[str, list[str]] = defaultdict(list)
    for v in pending:
        by_handler["/".join(v.split("/")[:4])].append(v)
    n = 0
    for _, group in sorted(by_handler.items()):
        n += 1
        rc, out = _run_binary(box, binary, _iso_tree(box, group, n), 1, ISO_TIMEOUT, filt)
        info["runs"] += 1
        got = {k: v for k, v in parse_cases(out).items() if k in set(group)}
        verdicts.update(got)
        if rc in OK_RCS:
            continue
        info["crashes"] += 1
        for v in group:                        # the handler crashes again: one vector at a time
            if v in got:
                continue
            n += 1
            rc, out = _run_binary(box, binary, _iso_tree(box, [v], n), 1, ISO_TIMEOUT, filt)
            info["runs"] += 1
            info["isolated"] += 1
            verdicts[v] = parse_cases(out).get(v, "FAIL") if rc in OK_RCS else "FAIL"
    return verdicts, info


def _builds(vecs: list[Vector]) -> dict[tuple[str, str], list[Vector]]:
    """Vectors by the ef_tests build that runs them: (preset, "real") with real BLS, (preset, "fake") for ssz_static,
    whose Lighthouse tests exist only in the `fake_crypto` build (signatures are opaque bytes there; nothing else of
    it is used: every other runner needs real BLS for bls_setting 1 vectors)."""
    out: dict[tuple[str, str], list[Vector]] = defaultdict(list)
    for v in vecs:
        out[(v.preset, "fake" if v.runner == "ssz_static" else "real")].append(v)
    return dict(out)


def score_lighthouse_cl(tree: Path, vectors: Path, image: str, skip: set[str] | frozenset[str] = frozenset(),
                        list_limit: bool = False, keep: Callable[[Vector], bool] | None = None,
                        isolate: bool = False) -> LhClResult:
    """Score the gated Lighthouse tree `tree` (the runner overlay already applied) on the vectors dir `vectors`.
    `skip`: the task's runner_skips (eip_bench.scorers.cl_spectest.task_runner_skips), never counted. `list_limit`: the task's
    Prysm scoring applies spectest-listlimit (eip_bench.scorers.cl_spectest.prysm_wholechain): EF_TESTS_LIST_LIMIT=1.
    `keep`: only the vectors it accepts are counted (the others are not part of the result). `isolate`: run only those,
    from a tree holding just them, instead of the whole vector tree. .extra["run_seconds"] {build label: seconds of the
    vectors' run}, without the build (.extra["build_seconds"]) and the container's setup."""
    t0 = time.time()
    vecs = list_vectors(vectors)
    if keep is not None:
        vecs = [v for v in vecs if keep(v)]
    unwired = Counter(f"{v.runner}/{v.handler}" for v in vecs if not v.func)
    counted = [v for v in vecs if v.func and v.id not in skip]
    lh = [v for v in counted if lh_wired(v)]
    not_supported = sorted(v.id for v in counted if not lh_wired(v))
    res = LhClResult({}, not_supported, [], dict(unwired), extra={"image": image},
                     runner_skips=sorted(v.id for v in vecs if v.func and v.id in skip))
    if not lh:
        res.seconds = time.time() - t0
        return res
    res.extra["list_limit"] = list_limit
    with Container(image, tree, vectors, env="EF_TESTS_LIST_LIMIT=1" if list_limit else "") as box:
        rc, out = box.sh(f"set -e; {SYNC}; mkdir -p $(dirname {VEC_LINK})", SETUP_TIMEOUT)
        if rc != 0:      # syncing the tree in: the harness, never the candidate
            raise HarnessError(f"Lighthouse CL scorer setup failed: {out[-500:]}")
        for (preset, kind), group in sorted(_builds(lh).items()):
            pv = [v.id for v in group]
            label = f"{preset}{'+fake_crypto' if kind == 'fake' else ''}"
            feats = EF_FEATURES[preset] + (",fake_crypto" if kind == "fake" else "")
            b0 = time.time()
            rc, out = box.sh(f"cd {WORKDIR} && {ef_build(feats)} 2>&1", BUILD_TIMEOUT)
            res.extra.setdefault("build_seconds", {})[label] = round(time.time() - b0)
            if rc == 124:
                raise HarnessError(f"Lighthouse ef_tests build ({label}) exceeded {BUILD_TIMEOUT}s: {out[-500:]}")
            exe = _EXE.findall(out)
            if rc != 0 or not exe:    # the candidate's tree does not build the runner: its vectors fail
                from ..infra import classify_failure
                if rc != 0 and (why := classify_failure(out, "cargo")):
                    raise HarnessError(f"Lighthouse ef_tests build ({label}) was cut: {why}")
                res.extra.setdefault("build_errors", {})[label] = out[-3000:]
                res.per_vector.update({v: False for v in pv})
                continue
            where = {"root": _iso_tree(box, pv, f"-{preset}-{kind}")} if isolate else {}    # only these vectors
            r0 = time.time()
            verdicts, info = run_vectors(box, exe[-1], pv, max(900, 3 * len(pv)), "ssz_static::" if kind == "fake" else "",
                                         **where)
            res.extra.setdefault("run_seconds", {})[label] = round(time.time() - r0, 1)
            res.extra.setdefault("errors", {}).update(info.pop("errors", {}))
            res.extra.setdefault("runs", {})[label] = info
            for v in pv:
                verdict = verdicts.get(v)
                if verdict == "SKIP":
                    res.skipped.append(v)
                else:
                    # no verdict after a normal end: the runner is wired (WIRED) but never reported the vector - a
                    # whole-handler panic (e.g. in the runner's own setup): failed, listed
                    if verdict is None:
                        res.extra.setdefault("no_verdict", []).append(v)
                    res.per_vector[v] = verdict == "PASS"
    res.seconds = time.time() - t0
    return res


# ------------------------------------------------------------------ probe: which handlers Lighthouse runs

def probe(image: str, tree: Path, vector_dirs: list[Path], out: Path) -> dict:
    """Run the stock tree over one vector per (runner, handler) (ssz_static: per type) of every given task, and report
    which of them Lighthouse's runner reports at all. Used to derive WIRED. Writes the union tree to `out`."""
    import shutil
    picked: dict[str, Path] = {}
    for d in vector_dirs:
        for v in list_vectors(d):
            picked.setdefault(f"{v.preset}/{v.runner}/{v.handler}", d / v.id)
    if out.exists():
        shutil.rmtree(out)
    for key, src in picked.items():
        dst = out / src.relative_to(src.parents[5])
        shutil.copytree(src, dst)
    with Container(image, tree, out) as box:
        rc, o = box.sh(f"set -e; {SYNC}; mkdir -p $(dirname {VEC_LINK})", SETUP_TIMEOUT)
        if rc:
            raise HarnessError(o[-500:])
        o = ""
        for feats, filt in ((EF_FEATURES["minimal"], ""), (EF_FEATURES["minimal"] + ",fake_crypto", "ssz_static::")):
            rc, b = box.sh(f"cd {WORKDIR} && {ef_build(feats)} 2>&1", BUILD_TIMEOUT)
            exe = _EXE.findall(b)
            if not exe:
                raise HarnessError(b[-1500:])
            rc, r = _run_binary(box, exe[-1], "/vectors", JOBS, 1800, filt)
            o += r
    (out.parent / (out.name + ".log")).write_text(o)
    got = parse_cases(o)
    reported = {"/".join(k.split("/")[2:4]) for k in got}
    return {"reported": sorted(reported), "silent": sorted({k.split("/", 1)[1] for k in picked} - reported),
            "verdicts": got, "rc": rc}


def main(argv: list[str]) -> int:
    import json
    import sys
    if len(argv) >= 2 and argv[1] == "probe":
        from ..config import _index, task_data, task_layers
        from . import CLIENTS
        from .lighthouse import IMAGE, ef_tree
        dirs = [task_data(t, "cl-vectors") for t in sorted(_index()) if "cl" in task_layers(t)]
        out = Path(argv[2] if len(argv) > 2 else "/tmp/lh-probe-vectors")
        with ef_tree(CLIENTS["lighthouse"].repo) as tree:
            r = probe(IMAGE, tree, [d for d in dirs if d.is_dir()], out)
        r.pop("verdicts")
        json.dump(r, sys.stdout, indent=1)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv))
