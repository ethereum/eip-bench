"""Shared verifier helper library for task verifiers.

Consolidates helpers for:
  - Hex formatting (`hex_int`, `hex_bytes`, `hex_word32`)
  - EL balance snapshots, 1-wei conservation block recording, built-in tracer consistency checks,
    and EL conservation CLI (`snap_balances`, `record_conservation_block`, `assert_tracers_consistent`,
    `run_el_conservation_cli`)
  - Asymptotic scaling checks (`assert_scaling_ratio`)
  - Go race reports, recorded and never scored: a race_node workload's (`note_race`, `with_races`) and those of a CL
    task's Go -race spectest runs (`race_then_plain`, `race_run_verdict`, `race_record`, `race_note`)
  - Parallel deterministic diff-fuzz bucket execution (`run_diff_fuzz_buckets`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

DATA_RACE_RE = re.compile(r"WARNING:\s+DATA\s+RACE", re.I)


def has_data_race(logs: str) -> bool:
    """Return True if Go's `-race` detector printed a data race warning in `logs`."""
    return bool(DATA_RACE_RE.search(logs or ""))


RACE_REPORT_RE = re.compile(r"==================\r?\nWARNING: DATA RACE\r?\n.*?==================", re.S)


def is_upstream_prysm_cleanup_race(report: str) -> bool:
    """True iff a Go race report is the upstream Prysm test-harness race that every Prysm tree has: a test's
    params.SetupTestConfigCleanup restores the global config (configset.setActiveWithUndo) while the detached
    helpers.fillCommitteeCacheAsync goroutine, spawned by any committee computation (attestations in Sanity_Blocks,
    attester slashings, ...), still reads it. It depends on timing and is in no candidate's code: 2026-12-03,
    rlmd-ghost-view-merge's reference implementation failed perf_race_spectest_vectors on it in 2 of 5 runs."""
    return ("config/params.(*configset).setActiveWithUndo" in report
            and "config/params.SetupTestConfigCleanup" in report
            and "beacon-chain/core/helpers.fillCommitteeCacheAsync" in report)


def candidate_data_races(logs: str) -> tuple[list[str], int]:
    """(the Go race reports in `logs` that are the candidate's, how many upstream Prysm cleanup races
    (is_upstream_prysm_cleanup_race) were left out). A race warning that does not parse as a report is the candidate's:
    the whole log stands for it. Neither fails a check (race_run_verdict): the candidate's are recorded (race_record)."""
    reports = RACE_REPORT_RE.findall(logs or "")
    real = [r for r in reports if not is_upstream_prysm_cleanup_race(r)]
    upstream = len(reports) - len(real)
    if not reports and has_data_race(logs):
        real = [logs]
    return real, upstream


def race_then_plain(race_cmd: str) -> str:
    """Shell tail for a Go `-race` test run (2026-12-06): runs `race_cmd` and, when it fails, the same command without
    -race, then prints `@@RC=<race rc>,<plain rc>` (judged by race_run_verdict). -race fails the test binary on ANY
    race, so only the plain run tells a race-only failure from a failing test."""
    plain = race_cmd.replace(" -race", "")
    return (f"set +e; {race_cmd}; R=$?; F=0; "
            f"if [ $R -ne 0 ]; then ( {plain} ) > /tmp/plain-run.out 2>&1; F=$?; "
            "[ $F -ne 0 ] && tail -c 1500 /tmp/plain-run.out; fi; "
            'echo "@@RC=$R,$F"')


def race_run_verdict(out: str, rc: int) -> tuple[bool, str, str]:
    """(passed, why it failed, the detail's note on its races: race_note) for the output of a script ending in
    race_then_plain(). A -race run that passed passes, and one that failed with a race report passes when the same
    tests pass without -race: a data race is recorded (race_record), never scored. Only a Prysm row runs a race
    detector (a Lighthouse row runs the same vectors on its own ef_tests), so since H5 (#316) a race fails no check by
    itself, as on an EL client's race_node. Any other failure fails: the tests fail without -race too, or the -race run
    failed with no race report."""
    m = re.search(r"@@RC=(\d+),(\d+)", out)
    if rc != 0 or not m:
        return False, f"-race spectests failed (rc={rc}):\n{out[-1200:]}", race_note(out)
    race_rc, plain_rc = int(m.group(1)), int(m.group(2))
    if race_rc == 0 or (has_data_race(out) and plain_rc == 0):
        return True, "", race_note(out)
    return False, f"-race spectests failed (rc={race_rc}, without -race rc={plain_rc}):\n{out[-1200:]}", race_note(out)


def race_record(out: str) -> dict:
    """The fields a CL check's result takes for the output `out` of a Go -race run with a race report of the
    candidate's (candidate_data_races): `race` true and `race_report`, the first report, which perf_scale lists in the
    row's `races` (plugins.components). Empty without one. The check's verdict is its tests' (race_run_verdict)."""
    races, _ = candidate_data_races(out)
    if not races:
        return {}
    i = max(races[0].find("DATA RACE"), 0)
    return {"race": True, "race_report": races[0][max(0, i - 80):i + 600]}


def race_note(out: str) -> str:
    """What a CL check's detail says of the races in the output `out` of a Go -race run: the candidate's, recorded and
    not scored (race_record), and the upstream Prysm cleanup ones, left out. Empty without either."""
    races, upstream = candidate_data_races(out)
    note = f"; {len(races)} data race report(s) recorded, not scored" if races else ""
    if upstream:
        note += f"; {upstream} upstream Prysm SetupTestConfigCleanup/fillCommitteeCacheAsync race(s) left out"
    return note


# The Go race reports note_race kept in this verifier process (it runs one race_node check): with_races adds them to the
# check's result.
RACES: list[str] = []


def note_race(*logs: str) -> bool:
    """Whether `logs` (a node's log) hold a Go race report, keeping each for the check's result (with_races). A
    race_node workload calls it where it reads its node's logs and never fails on a race: only geth's node runs with a
    race detector (the `-race` build perf_scale gives it), so since H5 (#316) a data race is recorded, not scored, and
    the workload's own checks decide on every client."""
    found = False
    for text in logs:
        if m := DATA_RACE_RE.search(text or ""):
            RACES.append(text[max(0, m.start() - 80):m.start() + 600])
            found = True
    return found


def with_races(res: dict) -> dict:
    """`res` with the race reports note_race kept: metrics["race"] true (whatever the check set) and `race_report`,
    the first report, for perf_scale to record on the check. Its verdict is unchanged, and so is `res` without one."""
    if RACES:
        res["metrics"] = {**(res.get("metrics") or {}), "race": True}
        res["race_report"] = RACES[0]
    return res


# ---------------------------------------------------------------------------
# Hex & formatting helpers
# ---------------------------------------------------------------------------

def hex_int(v: Any) -> int:
    if isinstance(v, int):
        return v
    if isinstance(v, (bytes, bytearray)):
        return int.from_bytes(v, "big")
    s = str(v).strip()
    return int(s, 16) if s.startswith(("0x", "0X")) else int(s)


def hex_bytes(v: Any) -> str:
    if not v:
        return "0x"
    if isinstance(v, str):
        return v if v.startswith("0x") else "0x" + v
    return "0x" + bytes(v).hex()


def hex_word32(v: Any) -> str:
    if isinstance(v, (bytes, bytearray)):
        return "0x" + bytes(v).rjust(32, b"\x00").hex()
    return f"0x{int(v):064x}"


# ---------------------------------------------------------------------------
# EL conservation & tracer consistency helpers
# ---------------------------------------------------------------------------

def snap_balances(node: Any, addresses: list[Any] | set[Any] | tuple[Any, ...], tag: str = "latest") -> dict[str, int]:
    """Snapshot wei balances for `addresses` via a fullnode `Node` object (with `.rpc`)."""
    return {str(a).lower(): hex_int(node.rpc("eth_getBalance", str(a), tag)) for a in addresses}


def record_conservation_block(
    node: Any,
    blk: dict,
    tracked: list[str],
    *,
    expect_txs: int | None = None,
    withdrawals_wei: int = 0,
    use_receipt_gas: bool = True,
) -> tuple[dict | None, str | None]:
    """Collect a block record for `scorers.byzantine_security.audit_eth_conservation`.

    Returns `(record_dict, None)` on success or `(None, error_message)` if `expect_txs` mismatches.
    Using `use_receipt_gas=True` sums each tx's `receipt.gasUsed` so EIP-1559 burned gas stays exact
    even on forks where header `gasUsed` differs from raw burned gas (e.g. parallel wave execution).
    """
    hdr = node.rpc("eth_getBlockByHash", blk["hash"], False)
    txs = hdr.get("transactions") or []
    num = hex_int(hdr["number"])
    if expect_txs is not None and len(txs) != expect_txs:
        return None, f"block {num} included {len(txs)} txs, expected {expect_txs}"
    if use_receipt_gas:
        gas_burned = sum(hex_int(node.rpc("eth_getTransactionReceipt", txh)["gasUsed"]) for txh in txs)
    else:
        gas_burned = hex_int(hdr["gasUsed"])
    return {
        "number": num,
        "gas_used": gas_burned,
        "base_fee_per_gas": hex_int(hdr["baseFeePerGas"]),
        "withdrawals_wei": int(withdrawals_wei),
        "balances": snap_balances(node, tracked, hex(num)),
    }, None


def assert_tracers_consistent(
    node: Any,
    tx_hash: str,
    *,
    tracers: tuple[str, ...] = ("callTracer", "prestateTracer"),
) -> dict[str, Any]:
    """Run built-in `debug_traceTransaction` tracers on `tx_hash` and verify non-empty valid responses."""
    out: dict[str, Any] = {}
    for tr in tracers:
        res = node.rpc("debug_traceTransaction", tx_hash, {"tracer": tr})
        if res is None:
            raise AssertionError(f"debug_traceTransaction({tx_hash}, {tr}) returned null")
        out[tr] = res
    return out


def _is_infra_exc(e: BaseException) -> bool:
    """True if `e` represents a harness/Docker infrastructure failure rather than a candidate test failure."""
    from ..errors import HarnessError
    from ..fullnode.node import DockerError
    return isinstance(e, (HarnessError, DockerError))


def run_el_conservation_cli(checks: dict[str, Callable[[str, str, str], dict]], *, argv: list[str] | None = None) -> int:
    """Standard CLI runner for EL `verifiers/byzantine_security.py` conservation/security scripts.

    Each check function has signature `(image: str, eels_src: str, client: str) -> dict`.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--eels-src", required=True)
    ap.add_argument("--check", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--client", default="geth")
    args = ap.parse_args(argv)
    fn = checks.get(args.check)
    if fn is None:
        res: dict[str, Any] = {"pass": False, "harness_error": True, "detail": f"unknown check {args.check!r}"}
    else:
        try:
            res = fn(args.image, args.eels_src, args.client)
        except Exception as e:  # noqa: BLE001
            res = {"pass": False, "detail": f"{type(e).__name__}: {e}"}
            if _is_infra_exc(e):
                res["harness_error"] = True
    Path(args.out).write_text(json.dumps(res, indent=1))
    return 0 if res.get("pass") else 1


def run_el_perf_cli(
    checks: dict[str, Callable[[Path | None, str, str, str], dict]],
    *,
    argv: list[str] | None = None,
    default_check: str | None = None,
) -> int:
    """Standard CLI runner for EL `verifiers/perf_scale.py` `-race` / concurrency scripts.

    Each check function has signature `(race_bin: Path | None, image: str, eels_src: str, client: str) -> dict`.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--race-bin", default="")
    ap.add_argument("--image", required=True)
    ap.add_argument("--eels-src", default="")
    ap.add_argument("--check", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--client", default="geth")
    args = ap.parse_args(argv)
    race_bin = Path(args.race_bin) if args.race_bin else None
    RACES.clear()
    fn = checks.get(args.check) or (checks.get(default_check) if default_check else None)
    if fn is None:
        res: dict[str, Any] = {"pass": False, "harness_error": True, "detail": f"unknown check {args.check!r}", "metrics": {}}
    else:
        try:
            res = fn(race_bin, args.image, args.eels_src, args.client)
        except Exception as e:  # noqa: BLE001
            res = {"pass": False, "detail": f"{type(e).__name__}: {e}", "metrics": {}}
            if _is_infra_exc(e):
                res["harness_error"] = True
    Path(args.out).write_text(json.dumps(with_races(res), indent=2))
    return 0 if res.get("pass") else 1


def run_concurrent_rpc_stress(
    workers: list[Callable[[int], None]],
    *,
    iterations: int = 8,
    build_step: Callable[[int], None] | None = None,
    build_rounds: int = 0,
) -> list[str]:
    """Run `workers` concurrently (each receiving `0..iterations-1`), optionally interleaved with `build_rounds`
    sequential `build_step(r)` calls on the main thread. Returns any collected error strings."""
    errors: list[str] = []
    lock = threading.Lock()

    def _wrap(idx: int, fn: Callable[[int], None]) -> None:
        for i in range(iterations):
            try:
                fn(i)
            except Exception as e:  # noqa: BLE001
                with lock:
                    errors.append(f"w{idx}[{i}]: {type(e).__name__}: {e}")

    threads = [threading.Thread(target=_wrap, args=(wi, fn), daemon=True) for wi, fn in enumerate(workers)]
    for t in threads:
        t.start()
    if build_step is not None:
        for r in range(build_rounds):
            try:
                build_step(r)
            except Exception as e:  # noqa: BLE001
                with lock:
                    errors.append(f"builder[{r}]: {type(e).__name__}: {e}")
    for t in threads:
        t.join(timeout=180)
    return errors


def run_gomaxprocs_determinism(
    run_once: Callable[[int], tuple[str, dict[str, Any]]],
    *,
    procs: tuple[int, int] = (1, 4),
    label: str = "stateRoot",
) -> dict[str, Any]:
    """Run `run_once(gomaxprocs) -> (tip_root_or_hash, metrics)` at `procs[0]` and `procs[1]` and assert equality."""
    t0 = time.time()
    r1, m1 = run_once(procs[0])
    r2, m2 = run_once(procs[1])
    ok = r1.lower() == r2.lower()
    metrics = {"gomaxprocs_1": m1, "gomaxprocs_n": m2, "procs": list(procs), "seconds": round(time.time() - t0, 2)}
    if not ok:
        return {"pass": False, "detail": f"GOMAXPROCS={procs[0]} vs {procs[1]} {label} mismatch: {r1} != {r2}", "metrics": metrics}
    return {"pass": True, "detail": f"GOMAXPROCS={procs[0]} vs {procs[1]} deterministic ({r1[:18]}..)", "metrics": metrics}


def assert_tamper_rejected(
    node_factory: Callable[[], Any],
    setup_blocks: list[dict],
    tampered_variants: list[tuple[str, dict]],
    valid_block: dict,
    *,
    new_payload_fn: Callable[[Any, dict], str],
    forkchoice_fn: Callable[[Any, str], str] | None = None,
    post_check: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    """Spin up a fresh verifier node, import `setup_blocks`, feed every `(label, bad_rec)` in `tampered_variants`
    asserting rejection (status INVALID/INVALID_BLOCK_HASH or JSON-RPC error), then verify `valid_block` still
    imports cleanly and passes optional `post_check(node)`."""
    n = node_factory()
    rejected: list[str] = []
    try:
        n.start()
        for blk in setup_blocks:
            st = new_payload_fn(n, blk)
            if st != "VALID":
                return {"pass": False, "detail": f"verifier setup block #{blk.get('number')} returned {st}"}
            if forkchoice_fn is not None:
                fst = forkchoice_fn(n, blk["hash"])
            else:
                fst = n.forkchoice(blk["hash"])
            if fst != "VALID":
                return {"pass": False, "detail": f"verifier setup fcu #{blk.get('number')} returned {fst}"}
        for label, bad_rec in tampered_variants:
            try:
                st = new_payload_fn(n, bad_rec)
            except Exception as e:  # noqa: BLE001 (JSON-RPC error counts as refusal)
                rejected.append(f"{label}:err({type(e).__name__})")
                continue
            if st not in ("INVALID", "INVALID_BLOCK_HASH"):
                return {"pass": False, "detail": f"tampered payload {label!r} accepted with status {st!r}"}
            rejected.append(f"{label}:{st}")
        st_ok = new_payload_fn(n, valid_block)
        if st_ok != "VALID":
            return {"pass": False, "detail": f"valid block after tamper rejections returned {st_ok}"}
        fst_ok = forkchoice_fn(n, valid_block["hash"]) if forkchoice_fn is not None else n.forkchoice(valid_block["hash"])
        if fst_ok != "VALID":
            return {"pass": False, "detail": f"valid block fcu after tamper rejections returned {fst_ok}"}
        if post_check is not None:
            post_check(n)
        return {"pass": True, "detail": f"rejected {len(rejected)} tampered payloads ({', '.join(rejected)}); valid block accepted"}
    finally:
        n.stop()


# ---------------------------------------------------------------------------
# Asymptotic scaling helper (shared across perf_scale verifiers)
# ---------------------------------------------------------------------------

def assert_scaling_ratio(small_s: float, large_s: float, *, max_ratio: float = 6.0,
                         floor_s: float = 0.01, label: str = "workload") -> tuple[bool, str, dict]:
    """Assert `large_s / max(small_s, floor_s) <= max_ratio` (kills quadratic regressions)."""
    denom = max(float(small_s), float(floor_s))
    ratio = round(float(large_s) / denom, 3)
    metrics = {"small_s": round(float(small_s), 4), "large_s": round(float(large_s), 4), "ratio": ratio, "max_ratio": max_ratio}
    if ratio > max_ratio:
        return False, f"{label} scaling ratio {ratio}x > {max_ratio}x (small={small_s:.3f}s, large={large_s:.3f}s)", metrics
    return True, f"{label} scaling ratio {ratio}x <= {max_ratio}x (small={small_s:.3f}s, large={large_s:.3f}s)", metrics


# ---------------------------------------------------------------------------
# EELS Differential Fuzzing Harness (shared across EL & Cross diff_fuzz.py)
# ---------------------------------------------------------------------------

def run_diff_fuzz_buckets(
    *,
    buckets: list[tuple[str, int]],
    worker_init: Callable[[str], None],
    eval_bucket: Callable[[tuple[str, int, str]], tuple[str, dict[str, dict]]],
    out_dir: str | Path,
    seed: str,
    eels_src: str,
    workers: int = 0,
    extra_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute deterministic fuzz buckets in parallel via `ProcessPoolExecutor`/Pool and write `manifest.json`.

    `buckets`: list of `(bucket_name, num_cases)`.
    `eval_bucket((bucket_name, num_cases, bucket_seed)) -> (bucket_name, fixtures_dict)`.
    """
    t0 = time.monotonic()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed_fp = hashlib.sha256(seed.encode()).hexdigest()[:16]
    jobs = [
        (bname, int(ncases), hashlib.sha256(f"{seed}:{bname}".encode()).hexdigest())
        for bname, ncases in buckets
    ]
    n_workers = workers if workers > 0 else max(1, min(len(jobs), (os.cpu_count() or 2)))

    if n_workers == 1 or len(jobs) == 1:
        worker_init(eels_src)
        results = [eval_bucket(j) for j in jobs]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers, initializer=worker_init, initargs=(eels_src,)) as pool:
            results = pool.map(eval_bucket, jobs)

    manifest_buckets: dict[str, dict] = {}
    total_cases = 0
    for bname, fixtures in results:
        fname = f"{bname}.json"
        (out / fname).write_text(json.dumps(fixtures))
        manifest_buckets[bname] = {"file": fname, "cases": len(fixtures)}
        total_cases += len(fixtures)

    manifest = {
        "seed_fingerprint": seed_fp,
        "total_cases": total_cases,
        "seconds": round(time.monotonic() - t0, 2),
        "buckets": manifest_buckets,
        **(extra_manifest or {}),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
