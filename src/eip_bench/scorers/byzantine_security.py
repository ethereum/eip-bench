"""Adversarial security, sandbox isolation, determinism & 1-wei ETH conservation scorer (`byzantine_security`, issue #105 paradigm #7).

Configured per task via `<task dir>/byzantine_security.json` (plus optional `<task dir>/verifiers/byzantine_security.py`).

Supported check kinds:
  - `fixture_group`: runs a dedicated security fixture group (sandbox escape, STATICCALL write-escape matrix,
    malformed container forgeries, fork-boundary isolation, crypto forgery vectors) from
    `$EIPBENCH_WORK/fixtures-security/<task>/` inside a capped `--network none` container.
  - `determinism`: executes a mixed-VM fixture file multiple times in fresh isolated containers with varied Go runtime
    knobs (`GOGC`, `GOMAXPROCS`) and verifies both 100% pass and bit-identical reports/roots across every run.
  - `conservation`: drives a live candidate node + EELS oracle through `<task dir>/verifiers/byzantine_security.py` and
    audits exact 1-wei ETH conservation across every single block (all account balances + coinbase + burned EIP-1559
    base fee - withdrawals). Even 1 wei unaccounted = fail!
"""
from __future__ import annotations

import functools
import json
import os
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from ..config import GETH_IMAGE, SPECS_PY, task_data, task_dir
from ..errors import HarnessError
from ..workspace.evm_output import fixture_names
from ..workspace.scored_tree import ScoredTree, wait_container_ready
from .live import ensure_geth_image, run_driver_process
from .perf_scale import CheckOutcome as SecurityCheckOutcome
from .resource import Runner, evm_runner, fixture_kind, parse_runner_verdicts, run_runner_container


@dataclass
class ByzantineSecurityResult:
    score: float
    passed: int
    total: int
    checks: dict[str, SecurityCheckOutcome]
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


def config_file(task: str) -> Path:
    return task_dir(task) / "byzantine_security.json"


def load_config(task: str) -> dict:
    p = config_file(task)
    if not p.is_file():
        raise HarnessError(f"no byzantine_security.json for {task} at {p}")
    return json.loads(p.read_text())


def audit_eth_conservation(pre_balances: dict[str, int], blocks: list[dict]) -> tuple[bool, str]:
    """Verify exact 1-wei ETH conservation across every block of a run.

    `pre_balances`: `{addr_lower: wei_int}` over the complete universe of tracked accounts at genesis.
    Each entry of `blocks` has:
      - `number`: int
      - `gas_used`: int
      - `base_fee_per_gas`: int
      - `withdrawals_wei`: int (optional, default 0)
      - `balances`: `{addr_lower: wei_int}` after this block.

    Invariant per block b:
        sum(balances_b) + gas_used_b * base_fee_per_gas_b == sum(balances_{b-1}) + withdrawals_wei_b
    """
    prev_total = sum(int(v) for v in pre_balances.values())
    for b in blocks:
        num = b.get("number", "?")
        gas_used = int(b["gas_used"])
        base_fee = int(b["base_fee_per_gas"])
        burned = gas_used * base_fee
        withdrawals = int(b.get("withdrawals_wei", 0))
        cur_total = sum(int(v) for v in b["balances"].values())
        expected = prev_total + withdrawals - burned
        if cur_total != expected:
            delta = cur_total - expected
            return False, (f"ETH conservation violated at block {num}: total={cur_total} wei != expected={expected} wei "
                           f"(delta={delta:+d} wei, burned={burned}, withdrawals={withdrawals})")
        prev_total = cur_total
    return True, f"1-wei ETH conservation verified across {len(blocks)} blocks"


_run_runner_container = functools.partial(run_runner_container, prefix="eipbench-sec-", label="byzantine_security")


def run_fixture_group(evm: Path | Runner, path: Path, *, timeout: float = 120.0,
                      image: str | None = GETH_IMAGE, extra_env: dict[str, str] | None = None) -> tuple[bool, str, dict]:
    """Run a security fixture file under memory/CPU caps; 100% of fixtures in the file must pass cleanly."""
    expected = sorted(fixture_names(path))
    if not expected:
        raise HarnessError(f"byzantine_security fixture file {path} has no tests")
    subcmd = fixture_kind(path)
    is_runner = isinstance(evm, Runner)
    runner = evm if is_runner else evm_runner(Path(evm), image or GETH_IMAGE)
    local_bin = None if (is_runner or image is not None) else Path(evm)
    try:
        rc, stdout, stderr, oom = _run_runner_container(runner, subcmd, path, timeout=timeout, local_bin=local_bin, extra_env=extra_env)
    except subprocess.TimeoutExpired:
        return False, f"timeout>{timeout:.0f}s", {"passed": 0, "total": len(expected)}
    if oom or rc == 137:
        return False, "OOM killed (>1 GiB)", {"passed": 0, "total": len(expected)}
    verdict, roots = parse_runner_verdicts(runner, is_runner, path, stdout, expected, collect_roots=True)
    if not verdict:
        tail = (stderr.strip().splitlines() or ["no report"])[-1][:300]
        return False, f"crash rc={rc}: {tail}", {"passed": 0, "total": len(expected)}
    failed = [nm for nm in expected if not verdict.get(nm, False)]
    passed = len(expected) - len(failed)
    metrics = {"passed": passed, "total": len(expected), "roots": roots}
    if failed:
        return False, f"failed {len(failed)}/{len(expected)} security cases: {failed[:5]}", metrics
    return True, f"passed {passed}/{len(expected)} security cases", metrics


def run_determinism(evm: Path | Runner, path: Path, *, runs: int = 2, timeout: float = 120.0,
                    image: str | None = GETH_IMAGE) -> tuple[bool, str, dict]:
    """Execute `path` across `runs` isolated runs with varied runtime settings and assert identical passing results."""
    profiles = [
        {"GOGC": "100", "GOMAXPROCS": "2", "RAYON_NUM_THREADS": "2", "DOTNET_gcServer": "0"},
        {"GOGC": "20", "GOMAXPROCS": "1", "RAYON_NUM_THREADS": "1", "DOTNET_gcServer": "1"},
        {"GOGC": "200", "GOMAXPROCS": "2", "RAYON_NUM_THREADS": "2", "DOTNET_gcServer": "0"},
    ]
    fingerprints: list[dict] = []
    for i in range(max(2, runs)):
        ok, detail, metrics = run_fixture_group(evm, path, timeout=timeout, image=image,
                                                extra_env=profiles[i % len(profiles)])
        if not ok:
            return False, f"determinism run {i + 1} failed: {detail}", {"run": i + 1, **metrics}
        fingerprints.append(metrics.get("roots") or {})
    first = fingerprints[0]
    for i, fp in enumerate(fingerprints[1:], 2):
        if fp != first:
            return False, f"nondeterminism detected between run 1 and run {i}", {"runs": len(fingerprints)}
    return True, f"deterministic across {len(fingerprints)} runs ({metrics['total']} cases)", {"runs": len(fingerprints), "total": metrics["total"]}


def run_conservation(st: ScoredTree | None, task: str, check: dict, eels_tree: str, *,
                     timeout: float = 600, client: str = "geth", node_image: str | None = None) -> tuple[bool, str, dict]:
    """Run live fullnode ETH conservation audit via `<task dir>/verifiers/byzantine_security.py`."""
    from .fullnode import NODE_RUN_ENV, eels_src, remove_nodes
    verifier = task_dir(task) / "verifiers" / "byzantine_security.py"
    if not verifier.is_file():
        raise HarnessError(f"no byzantine_security verifier at {verifier}")
    if node_image is not None:
        cand_image = node_image
    else:
        if st is None:
            raise HarnessError("byzantine_security conservation check requires ScoredTree or node_image")
        cand_image = ensure_geth_image(st.path, label="byzantine_security")
    run_id = uuid.uuid4().hex[:12]
    r, res = run_driver_process(
        lambda out: [str(SPECS_PY), str(verifier), "--image", cand_image, "--eels-src", str(eels_src(eels_tree)),
                     "--check", check["name"], "--out", str(out),
                     *(["--client", client] if client != "geth" else [])],
        prefix="sec-cons-", timeout=int(timeout),
        timeout_msg=f"byzantine_security {check['name']!r} exceeded {timeout:.0f}s",
        env={**os.environ, NODE_RUN_ENV: run_id},
        cleanup=lambda: remove_nodes(run_id),
    )
    if res.get("harness_error"):
        raise HarnessError(f"byzantine_security harness error: {res.get('detail', '')[-800:]}")
    if not res:
        raise HarnessError(f"byzantine_security verifier (rc={r.returncode}) left no output: {r.stderr[-1200:]}")
    if not res.get("pass"):
        return False, str(res.get("detail", "failed")), dict(res.get("metrics") or {})
    if "pre_balances" in res and "blocks" in res:
        ok, msg = audit_eth_conservation(res["pre_balances"], res["blocks"])
        return ok, msg, {**(res.get("metrics") or {}), "blocks": len(res["blocks"])}
    return True, str(res.get("detail", "ok")), dict(res.get("metrics") or {})


def score_byzantine_security(st: ScoredTree | None, task: str, *, evm: Path | Runner | None = None,
                             image: str | None = GETH_IMAGE, fixtures_root: Path | None = None,
                             client: str = "geth", node_image: str | None = None) -> ByzantineSecurityResult:
    """Execute all configured `byzantine_security` checks for `task` against any EL client."""
    t0 = time.time()
    cfg = load_config(task)
    checks_cfg = cfg.get("checks") or []
    if not checks_cfg:
        raise HarnessError(f"byzantine_security.json for {task} has no checks")
    fx_root = Path(fixtures_root) if fixtures_root is not None else task_data(task, "fixtures-security")
    needs_evm = any(c["kind"] in ("fixture_group", "determinism") for c in checks_cfg)
    target: Path | Runner | None = None
    if needs_evm:
        target = evm if isinstance(evm, Runner) else (Path(evm) if evm is not None else st.linux_evm())
        if isinstance(target, Runner):
            wait_container_ready(target.image, target.path, target.mount)
        elif image is not None:
            wait_container_ready(image, target, "/cand/evm")

    outcomes: dict[str, SecurityCheckOutcome] = {}
    for c in checks_cfg:
        name, kind = c["name"], c["kind"]
        ct0 = time.time()
        if kind == "fixture_group":
            fpath = fx_root / c["file"]
            if not fpath.is_file():
                raise HarnessError(f"byzantine_security fixture missing: {fpath}")
            ok, detail, metrics = run_fixture_group(target, fpath, timeout=float(c.get("timeout_s") or 120.0), image=image)
            metrics.pop("roots", None)
        elif kind == "determinism":
            fpath = fx_root / c["file"]
            if not fpath.is_file():
                raise HarnessError(f"byzantine_security determinism fixture missing: {fpath}")
            ok, detail, metrics = run_determinism(target, fpath, runs=int(c.get("runs") or 2),
                                                  timeout=float(c.get("timeout_s") or 120.0), image=image)
        elif kind == "conservation":
            ok, detail, metrics = run_conservation(st, task, c, cfg["eels_tree"],
                                                   timeout=float(c.get("timeout_s") or 600.0),
                                                   client=client, node_image=node_image)
        else:
            raise HarnessError(f"unknown byzantine_security check kind {kind!r} in {task}")
        outcomes[name] = SecurityCheckOutcome(name, kind, ok, round(time.time() - ct0, 2), detail, metrics)

    n_pass = sum(1 for o in outcomes.values() if o.passed)
    n_tot = len(outcomes)
    return ByzantineSecurityResult(
        score=round(n_pass / n_tot, 3) if n_tot else 0.0,
        passed=n_pass,
        total=n_tot,
        checks=outcomes,
        seconds=round(time.time() - t0, 1),
    )
