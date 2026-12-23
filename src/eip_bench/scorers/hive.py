"""Hive scorer: `consume rlp` + `consume engine` against the candidate geth.

Hive runs whenever the EIP has block fixtures, whatever direct scored (H5, #316: until then it ran only after every
direct fixture passed, and one failed direct fixture counted every Hive fixture as failed). Only `block` entries are
Hive-consumable (Hive has no state-test route). `state` entries are scored by direct alone and are ignored here.

A block fixture passes iff its test passes in every simulator that was asked for (rlp AND engine);
a test missing from the Hive result JSON counts as failed. Verdicts are read from the Hive result JSON.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ..config import task_name
from ..devnet.image_build import CandidateBuildError
from ..errors import HarnessError
from ..hive import build_candidate, ensure_consume_env, run_consume
from ..hive.runner import consume_timeout
from ..workspace.fixtures import Entry

# Fixture-name -> the pytest node id each simulator reports. Fixture keys carry the fill format token
# (`blockchain_test...`); the engine simulator's keys carry `blockchain_test_engine...`.
_FMT = re.compile(r"blockchain_test(?!_engine)")


def node_id(entry_name: str, sim: str) -> str:
    if sim == "rlp":
        return entry_name
    if sim == "engine":
        return _FMT.sub("blockchain_test_engine", entry_name, count=1)
    if sim == "enginex":
        return _FMT.sub("blockchain_test_engine_x", entry_name, count=1)
    raise ValueError(sim)


def stale_index_entries(fixtures_dir: Path, hive_entries: list[Entry], sims: tuple[str, ...]) -> list[str]:
    """Block fixtures that consume cannot collect because `.meta/index.json` of the tree does not list them.

    consume collects ONLY what the index lists. A tree whose fixtures were added after the index was written (the
    hardened s4/s5/s6 trees: extra `more/` groups filled on top of an older fill) has fixture files that Hive never
    runs: no verdict, which used to be scored as a candidate failure (fail for every model, reference included).
    A tree without an index is rebuilt by consume itself, so it is not stale."""
    ix = fixtures_dir / ".meta" / "index.json"
    if not ix.is_file():
        return []
    ids = {t["id"] for t in json.loads(ix.read_text()).get("test_cases", [])}
    return sorted({e.name for e in hive_entries for s in sims if node_id(e.name, s) not in ids})


def refresh_index(fixtures_dir: Path) -> None:
    """Regenerate `.meta/index.json` with EEST's `genindex` (run in the consume container on a private copy, then
    swapped in atomically, so a concurrent scorer reading the tree never sees a half-written index)."""
    from ..hive import runner as R
    tmp = Path(tempfile.mkdtemp(prefix="idx-"))
    try:
        cp = tmp / "fx"
        shutil.copytree(fixtures_dir, cp)
        r = R._run(["docker", "run", "--rm", "-v", f"{R.VOL_S}:/s:ro", "-v", f"{R.VOL_VENV}:/venv:ro", "-v", f"{cp}:/fixtures", "-w", "/tmp", R.CONSUME_IMAGE,
                    "/venv/bin/genindex", "--input", "/fixtures", "--force", "--quiet"], timeout=900)
        new = cp / ".meta" / "index.json"
        if r.returncode or not new.is_file():
            raise HarnessError(f"fixture index refresh: genindex failed: {r.stderr[-500:]}")
        meta = fixtures_dir / ".meta"
        meta.mkdir(exist_ok=True)
        part = meta / f".index.json.{uuid.uuid4().hex[:6]}"
        shutil.copyfile(new, part)
        part.replace(meta / "index.json")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# the client's last words when it gives up on its own: generic failure vocabulary, no client's own wording
_CLIENT_FATAL = re.compile(r"(?i)\b(fatal|panic(ked)?|error|exception|failed|failure|invalid|cannot|unable|abort(ed)?)\b")
# the stack trace a runtime prints AFTER those words (a Rust backtrace or error report, a Go goroutine dump, .NET / JVM
# frames): frame, location and trace header lines, skipped from the end of the log so the last words are the client's
_TRACE_LINE = re.compile(
    r"^\s*\d+: "                                    # a numbered frame (Rust: `  15: <unknown>`, `   0: rust_begin_unwind`)
    r"|^\s+at\s"                                    # a frame's location / a frame (Rust, .NET, JVM)
    r"|^\s*(stack )?backtrace:\s*$|^\s*location:\s*$|^note: .*backtrace"   # Rust (std panic, eyre report) headers
    r"|^\s*\S+\.(rs|go|cs|java):\d+"                # a source location line (`crates/x.rs:177:13`, `\t/src/x.go:12 +0x1d`)
    r"|^goroutine \d+ \[|^\[signal |^created by |^\S+\(.*\)$|^exit status \d+$",   # a Go goroutine dump
    re.I)


def client_exited(ev: dict | None) -> bool:
    """A test's setup failed because of the client itself: Hive started the client container and its process exited
    before the client's port went live ("client did not start: terminated unexpectedly"), and the client's last output
    lines say it gave up (a fatal genesis / chain import error, a panic, an exception): e.g. a candidate geth that
    cannot decode the test's genesis.json exits `geth init` with "Fatal: invalid genesis file".
    Client-neutral: Hive's own start error plus generic failure words in the client's own log tail. A stack trace the
    client's runtime printed after its last words is skipped first (2026-11-29: a candidate reth that rejected the test
    genesis ended its log with `Error: invalid genesis system call ...` and 96 lines of backtrace, an infra error 4 times).
    Not client-side (host / simulator, infra): a start that timed out (a busy host), no IP / Docker create or start
    errors, a setup that failed before or after starting the client, an exit with no client output, or one whose log
    just stops (a container killed from outside)."""
    ev = ev or {}
    if "terminated unexpectedly" not in (ev.get("start_error") or ""):
        return False
    lines = [ln for ln in (ev.get("client_log") or "").splitlines() if ln.strip()]
    while lines and _TRACE_LINE.search(lines[-1]):
        lines.pop()
    return any(_CLIENT_FATAL.search(ln) for ln in lines[-5:])


MEMORY_BYTES = 4 << 30   # every client container: 4 GiB, no swap (OOM = its tests fail). The same cap for every
# client; 1 GiB was identical but unfair (2026-11-21: Nethermind's .NET node hit System.OutOfMemoryException in Hive
# tests that geth / reth pass well under 1 GiB)
TEST_TIMEOUT_S = 90      # per test (setup + call): a stalled client fails its test instead of hanging the run


@dataclass
class HiveResult:
    per_fixture: dict[str, bool]
    per_group: dict[str, dict[str, int]]
    score: float
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


def _aggregate(hive_entries: list[Entry], per_fixture: dict[str, bool], seconds: float, extra: dict) -> HiveResult:
    groups: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    for e in hive_entries:
        groups[e.group]["total"] += 1
        groups[e.group]["passed"] += int(per_fixture[e.name])
    n = len(hive_entries)
    return HiveResult(per_fixture, dict(groups), sum(per_fixture.values()) / n if n else 0.0, seconds, extra)


def group_fields(per_group: dict[str, dict], skipped=None) -> dict:
    """The group lists of a Hive component: `failed_groups` (a group with a failing fixture) of a run that ran; when Hive
    was skipped (no block fixtures, or "direct failed" in rows scored before Hive ran whatever direct scored) no group
    ran, so every group is listed as `skipped_groups` and none as failed. Reporting only: the fixtures of a skipped run
    still count 0 passed (the score is unchanged)."""
    if skipped:
        return {"failed_groups": [], "skipped_groups": sorted(per_group)}
    return {"failed_groups": sorted(g for g, c in per_group.items() if c["passed"] < c["total"])}


def skipped_groups_fix(h: dict) -> dict:
    """A stored Hive component of a skipped run that lists its groups as failed (rows scored before group_fields):
    the same groups as skipped. Other components unchanged."""
    if isinstance(h, dict) and h.get("skipped") and h.get("failed_groups"):
        return {**h, "failed_groups": [], "skipped_groups": sorted(set(h["failed_groups"]) | set(h.get("skipped_groups") or ()))}
    return h


# Tasks whose Hive score leaves out the `consume rlp` half (user 2026-12-06 "remove all those", after the cross-layer
# flakiness scan): their fork adds a list to the block body, and Hive's geth client imports an rlp fixture with
# `geth import`, whose file format (base geth's cmd/utils exportBlock) reads that element as a block access list. A
# client that implements the spec then never imports block 1 ("block number mismatch in last block: got 0x00, expected
# 0x01") unless it also rewrites geth's import decoder, which no spec asks for. The engine half scores the same fixtures.
ENGINE_ONLY_TASKS = frozenset({
    "enshrined-cross-chain-light-bridge", "programmable-validator-smart-accounts", "sealed-bid-epbs-escrow-auction",
    "sharded-execution-domains", "enshrined-based-preconfirmations", "request-outcome-receipts",
    "parallel-execution-waves",
})


def simulators(fixtures_dir: Path) -> tuple[str, ...]:
    """rlp + enginex (pre-alloc sharing, ~20x faster than engine) if the tree has blockchain_tests_engine_x, else rlp +
    engine; engine-only fixture trees (X4: their names already are the engine simulator's node ids): engine."""
    if not (fixtures_dir / "blockchain_tests").is_dir():
        return ("engine",)
    return ("rlp", "enginex" if (fixtures_dir / "blockchain_tests_engine_x").is_dir() else "engine")


def score_hive(candidate_src: Path, fixtures_dir: Path, hidden: list[Entry], *, task: str | None = None,
               memory_bytes: int = MEMORY_BYTES, test_timeout: int = TEST_TIMEOUT_S,
               client_kw: dict | None = None) -> HiveResult:
    """Score `hidden` (block entries only are used) with Hive against the client tree at `candidate_src` (geth unless
    `client_kw` names another client: build_candidate's client / image / dockerfile_local / hive_patches).

    `fixtures_dir` must contain ONLY the hidden fixtures (blockchain_tests[, blockchain_tests_engine,
    blockchain_tests_engine_x]); it is the only thing mounted into the consume container. Simulators: `simulators()`.
    `task`: the scored task: a task in ENGINE_ONLY_TASKS runs without the rlp simulator (otherwise unused by the scoring
    itself: a fixture expected to fail passes on any refusal, whatever its error message or code, on every client;
    hive_runner.generic_failure).
    Every client container is capped at `memory_bytes` and every test at `test_timeout` s (setup+call): a dead (OOM-killed)
    client fails fast on connection errors, a stalled one is cut by the timeout.
    A harness failure raises HarnessError (no score, rescore): docker, Hive, the consume env, the fixture index, tests
    that cannot even be set up for a reason outside the client (see client_exited: a client that exits on its own at
    start-up twice fails its tests instead), a consume over its wall budget, and a candidate image build that fails for
    the machine. A candidate image that does not compile (CandidateBuildError) fails every fixture, with `build_error`.
    """
    hive_entries = [e for e in hidden if e.kind == "block"]
    t0 = time.time()
    if not hive_entries:
        return _aggregate(hive_entries, {}, 0.0, {"skipped": "no block fixtures"})
    sims = simulators(fixtures_dir)
    if task is not None and len(sims) > 1:
        try:
            name = task_name(task)
        except KeyError:
            name = task
        if name in ENGINE_ONLY_TASKS:
            sims = tuple(s for s in sims if s != "rlp")
    ensure_consume_env()
    if stale_index_entries(fixtures_dir, hive_entries, sims):
        refresh_index(fixtures_dir)
    stale = stale_index_entries(fixtures_dir, hive_entries, sims)
    if stale:
        raise HarnessError(f"fixture index lists neither of {len(stale)} block fixtures (e.g. {stale[0]}); consume would skip them")
    tag = f"att-{uuid.uuid4().hex[:10]}"
    verdicts: dict[str, dict[str, bool]] = {}
    extra: dict = {"timings": {}, "memory_bytes": memory_bytes, "test_timeout": test_timeout, "simulators": list(sims)}
    def consume(c, sim):
        return run_consume(c, sim, fixtures_dir, test_timeout=test_timeout,
                           timeout=consume_timeout(len(hive_entries), sim, test_timeout))
    for attempt in range(2):   # one retry when consume could not reach the dev server (transient on a busy host)
        verdicts, unreachable = {}, None
        try:
            client = build_candidate(candidate_src, tag if not attempt else f"{tag}-r{attempt}",
                                     memory_bytes=memory_bytes, **(client_kw or {}))
        except CandidateBuildError as ex:
            name = (client_kw or {}).get("client") or "geth"
            return _aggregate(hive_entries, {e.name: False for e in hive_entries}, time.time() - t0,
                              {**extra, "build_error": f"candidate {name} image build failed: {str(ex)[-1500:]}"})
        with client as c:
            extra["timings"]["build_s"] = round(c.build_seconds, 1)
            for sim in sims:
                run = consume(c, sim)
                if run.extra.get("timed_out"):
                    # over consume_timeout, which no client can reach (every test is cut at test_timeout): the harness
                    raise HarnessError(f"consume {sim} exceeded its wall budget ({run.seconds:.0f}s) with "
                                       f"{len(run.verdicts)} of {len(hive_entries)} results")
                verdicts[sim] = run.verdicts
                extra["timings"][sim + "_s"] = round(run.seconds, 1)
                extra[sim + "_rc"] = run.rc
                extra[sim + "_tail"] = run.extra["tail"][-1500:]
                extra[sim + "_failures"] = run.extra.get("failures", {})
                if not run.verdicts:
                    # consume ended without a single test result (rc, missing venv volume, collection error): the
                    # simulator never ran, whatever the client does (a dead client still yields failed results)
                    msg = f"consume {sim} produced no test results (rc={run.rc}): {run.extra['tail'][-1500:]}"
                    if "Error connecting to hive simulator" in run.extra["tail"] and attempt == 0:
                        unreachable = msg
                        break
                    raise HarnessError(msg)
                # A busy host or simulator can leave a test without a running client. Retry setup once
                # and use the second verdict for the affected tests. A test that
                # fails at setup twice is the candidate's failure only when both times the client itself is to blame
                # (client_exited: the container started, its process exited before its port went live, and it
                # logged why -- e.g. a candidate geth that cannot decode the test's genesis.json); otherwise it is an
                # infra error (no score, rescore), never a candidate 0.
                setup_failed = {n for n, m in (run.extra.get("failures") or {}).items() if "Test setup failed" in str(m)}
                if setup_failed:
                    rerun = consume(c, sim)
                    if rerun.extra.get("timed_out"):
                        raise HarnessError(f"consume {sim} (setup-failure rerun) exceeded its wall budget")
                    still = {n for n, m in (rerun.extra.get("failures") or {}).items()
                             if n in setup_failed and "Test setup failed" in str(m)}
                    extra[sim + "_setup_failed_rerun"] = {"first": sorted(setup_failed)[:20], "still": sorted(still)[:20]}
                    if not rerun.verdicts:
                        raise HarnessError(f"{sim}: the setup-failure rerun produced no test results")
                    first_ev, rerun_ev = run.extra.get("setup") or {}, rerun.extra.get("setup") or {}
                    exited = {n for n in still if client_exited(first_ev.get(n)) and client_exited(rerun_ev.get(n))}
                    infra = still - exited
                    if infra:
                        e = sorted(infra)[0]
                        why = (rerun_ev.get(e) or {}).get("start_error") or "no client start error"
                        raise HarnessError(f"{sim}: {len(infra)} test(s) failed at setup twice with no client-side "
                                           f"cause (e.g. {e}: {why})")
                    if exited:
                        e = sorted(exited)[0]
                        extra[sim + "_setup_client_exited"] = {
                            "n": len(exited), "tests": sorted(exited)[:20],
                            "example": {"test": e, "start_error": rerun_ev[e]["start_error"],
                                        "client_log": rerun_ev[e]["client_log"][-1500:]}}
                        for n in exited:   # the stored failure text says why (Hive's own text is just "Test setup failed.")
                            last = [ln for ln in rerun_ev[n]["client_log"].splitlines() if ln.strip()][-3:]
                            extra[sim + "_failures"][n] = ("Test setup failed twice: the client exited at start-up "
                                                           "(client did not start: terminated unexpectedly). Client log: "
                                                           + " | ".join(last))[-1500:]
                    for n in setup_failed:
                        verdicts[sim][n] = rerun.verdicts.get(n, False) and n not in exited
        if unreachable is None:
            break
        extra["retried_after"] = unreachable[:500]
    per_fixture = {e.name: all(verdicts[s].get(node_id(e.name, s), False) for s in sims) for e in hive_entries}
    return _aggregate(hive_entries, per_fixture, time.time() - t0, extra)
