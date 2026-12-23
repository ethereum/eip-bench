"""Reusable Large-task mutation testing & kill-rate gate runner (issue #105 item #10).

A Large task passes the authoring mutation gate iff a suite of realistic cross-subsystem mutants
(40-60 mutants spanning every layer: ISA/VM, container validation, gas, memory, ECALLs, BAL,
fork boundaries, RPC/access-list/tracing, persistence, concurrency) achieves >= 92% kill rate
against the task's hidden verification suites.

Each mutant is a pure declarative edit against the reference client tree:
    {"id": "...", "subsystem": "...", "file": "core/vm/riscv.go",
     "target": "exact old text", "replacement": "mutated text",
     "check": "evm" | "fullnode" | "rpc" | "perf",
     "edits": [{"file": ..., "target": ..., "replacement": ...}, ...]}   # optional, applied after the first edit
A rule a client may enforce in several places is mutated by removing every check of it (`edits`).

A mutant counts as killed only by checks the scorers score. No race detector or unit test run kills one: no EL client
is scored on a data race (race_unit is not applicable on any client since #352, and race_node records a race without
failing on it since #373), and no scorer runs an EL client's own unit tests.

Usage:
    python -m eip_bench mutate <task> --ref-tree DIR --mutants FILE.json [--min-kill-rate 0.92]
"""
from __future__ import annotations

import json
import os
import resource
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

DEFAULT_KILL_RATE_BAR = 0.92


@dataclass
class MutantSpec:
    id: str
    subsystem: str
    file: str
    target: str
    replacement: str
    description: str = ""
    check: str = "evm"      # "evm" | "fullnode" | "security" | "diff_fuzz" | "perf"
    edits: list[dict] = field(default_factory=list)   # further {"file", "target", "replacement"} edits, in order

    def files(self) -> list[str]:
        """Every file the mutant edits (first edit first, no repeats)."""
        return list(dict.fromkeys([self.file, *(e["file"] for e in self.edits)]))


@dataclass
class MutantOutcome:
    id: str
    subsystem: str
    check: str
    killed: bool
    killer: str
    seconds: float
    detail: str = ""


@dataclass
class MutationGateReport:
    task: str
    killed: int
    total: int
    kill_rate: float
    min_kill_rate: float
    passed: bool
    seconds: float
    by_subsystem: dict[str, dict[str, int]] = field(default_factory=dict)
    outcomes: list[MutantOutcome] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def apply_mutant(tree: Path, m: MutantSpec) -> Path:
    """Apply `m` (its first edit, then each of `m.edits` in order, each replacing the first occurrence of its target in
    the file as already edited) in place on `tree`; returns the first edit's path. Raises ValueError if a file or a
    target is missing."""
    for file, target, replacement in [(m.file, m.target, m.replacement),
                                      *((e["file"], e["target"], e["replacement"]) for e in m.edits)]:
        p = Path(tree) / file
        if not p.is_file():
            raise ValueError(f"mutant {m.id!r}: file not found {p}")
        src = p.read_text()
        if target not in src:
            raise ValueError(f"mutant {m.id!r}: target snippet not found in {file}")
        p.write_text(src.replace(target, replacement, 1))
    return Path(tree) / m.file


def load_mutants(path: Path) -> list[MutantSpec]:
    raw = json.loads(Path(path).read_text())
    items = raw["mutants"] if isinstance(raw, dict) else raw
    return [MutantSpec(**item) for item in items]


def run_mutation_gate(
    task: str,
    ref_tree: Path,
    mutants: list[MutantSpec],
    evaluator: Callable[[Path, MutantSpec], tuple[bool, str, str]],
    *,
    min_kill_rate: float = DEFAULT_KILL_RATE_BAR,
    verify_baseline: bool = True,
) -> MutationGateReport:
    """Evaluate every mutant cleanly on a restored copy of `ref_tree` and compute the kill rate.

    `evaluator(mutated_tree, mutant)` returns `(killed, killer_name, detail)`.
    When `verify_baseline=True`, runs `evaluator` once on the unmutated reference tree first and
    raises `RuntimeError` if the unmutated baseline itself fails (prevents false kills from broken
    or unwired tests).
    Uses a single working tree copy and reverts each modified file byte-for-byte after each mutant
    to keep Go's incremental build cache warm (10-30x faster than copying the entire repo per mutant).
    """
    t0 = time.time()
    ref_tree = Path(ref_tree).resolve()
    outcomes: list[MutantOutcome] = []
    by_sub: dict[str, dict[str, int]] = {}

    with tempfile.TemporaryDirectory(prefix=f"mutate-{task}-") as td:
        work = Path(td) / "tree"
        shutil.copytree(ref_tree, work, symlinks=True, ignore=shutil.ignore_patterns(".git"))
        if verify_baseline:
            base_probe = MutantSpec(id="__baseline__", subsystem="baseline", file="", target="", replacement="", check="baseline")
            base_killed, base_killer, base_detail = evaluator(work, base_probe)
            if base_killed or base_killer == "compile_error":
                raise RuntimeError(f"mutation gate baseline failed on unmutated {task} ({base_killer}): {base_detail}")
        for m in mutants:
            mt0 = time.time()
            orig = {f: (work / f).read_bytes() for f in m.files() if (work / f).is_file()}
            try:
                apply_mutant(work, m)
                killed, killer, detail = evaluator(work, m)
            except Exception as e:  # noqa: BLE001
                killed, killer, detail = False, "error", f"{type(e).__name__}: {e}"
            finally:
                for f, b in orig.items():
                    (work / f).write_bytes(b)
            dt = round(time.time() - mt0, 2)
            outcomes.append(MutantOutcome(m.id, m.subsystem, m.check, killed, killer, dt, detail[:300]))
            bucket = by_sub.setdefault(m.subsystem, {"killed": 0, "total": 0})
            bucket["total"] += 1
            if killed:
                bucket["killed"] += 1

    killed_n = sum(1 for o in outcomes if o.killed)
    total_n = len(outcomes)
    rate = round(killed_n / total_n, 4) if total_n else 0.0
    return MutationGateReport(
        task=task,
        killed=killed_n,
        total=total_n,
        kill_rate=rate,
        min_kill_rate=min_kill_rate,
        passed=rate >= min_kill_rate and total_n > 0,
        seconds=round(time.time() - t0, 1),
        by_subsystem=by_sub,
        outcomes=outcomes,
    )


def default_geth_evaluator(task: str, *, go_bin: str = "go", extra_fixture_files: list[Path] | None = None):
    """Fast local Go evaluator for EL Large tasks: builds `evm` with warm Go cache and checks
    `direct` + `security` + `attacks` + `diff_fuzz` fixtures. It builds no `-race` binary and runs no `go test`:
    the scorers score neither a data race nor a client's unit tests (module docstring).

    `m.check == 'perf'` mutants (and the baseline probe, so a perf calibration the unmutated tree fails raises instead
    of killing every perf mutant) also run the task's perf_scale ratio checks on the host evm: `asymptotic_slope`
    (child CPU time of the large vs the small fixture) and `multi_core_speedup` (wall time with GOMAXPROCS=1 vs
    GOMAXPROCS=par_cpus, re-measured once below the bar). Absolute CPU / memory budgets are calibrated for the scoring
    container and are not judged here."""
    from ..config import task_data, task_groups
    from ..workspace.evm_output import parse_report
    from .resource import fixture_kind

    fx_root = task_data(task, "fixtures")
    sec_root = task_data(task, "fixtures-security")
    atk_root = task_data(task, "fixtures-attacks")
    fuzz_root = task_data(task, "fuzz-corpus")

    state_files: list[Path] = []
    block_files: list[Path] = []
    for root in (fx_root, sec_root, atk_root):
        if not root.is_dir():
            continue
        state_files.extend(sorted((root / "state_tests").rglob("*.json")) if (root / "state_tests").is_dir() else [])
        block_files.extend(sorted((root / "blockchain_tests").rglob("*.json")) if (root / "blockchain_tests").is_dir() else [])
    if fuzz_root.is_dir():
        fuzz_state_dir = fuzz_root / "state_tests" if (fuzz_root / "state_tests").is_dir() else fuzz_root
        for p in sorted(fuzz_state_dir.glob("*.json")):
            if p.name != "manifest.json":
                if fixture_kind(p) == "blocktest":
                    block_files.append(p)
                else:
                    state_files.append(p)
    perf_root = task_data(task, "fixtures-perf")
    for p in extra_fixture_files or []:
        if p.is_file():
            if fixture_kind(p) == "blocktest":
                block_files.append(p)
            else:
                state_files.append(p)

    def _run_evm(evm_bin: Path, kind: str, fpath: Path, env: dict | None = None, timeout: float = 60) -> bool:
        r = subprocess.run([str(evm_bin), kind, str(fpath)], capture_output=True, text=True, timeout=timeout, env=env)
        try:
            rep = parse_report(r.stdout)
        except Exception:  # noqa: BLE001
            return False
        return bool(rep) and all(bool(t.get("pass")) for t in rep)

    def _timed_evm(evm_bin: Path, fpath: Path, procs: int | None = None) -> tuple[bool, float, float]:
        """(passed, wall seconds, child CPU seconds) of one fixture run (GOMAXPROCS=procs when given)."""
        env = {**os.environ, "GOMAXPROCS": str(procs)} if procs else None
        c0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.monotonic()
        try:
            ok = _run_evm(evm_bin, fixture_kind(fpath), fpath, env=env, timeout=300)
        except subprocess.TimeoutExpired:
            return False, 300.0, 300.0
        wall = time.monotonic() - t0
        c1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        return ok, wall, (c1.ru_utime - c0.ru_utime) + (c1.ru_stime - c0.ru_stime)

    def _perf_checks(evm_bin: Path) -> tuple[bool, str, str] | None:
        """The first perf_scale ratio check `evm_bin` fails as (True, killer, detail), else None."""
        ps_cfg = task_groups(task, "perf_scale") or {}
        for c in ps_cfg.get("checks", []):
            if c.get("kind") == "asymptotic_slope":
                sm, lg = perf_root / c["small_file"], perf_root / c["large_file"]
                if not (sm.is_file() and lg.is_file()):
                    continue
                ok_s, _, cs = _timed_evm(evm_bin, sm)
                ok_l, _, cl = _timed_evm(evm_bin, lg)
                if not (ok_s and ok_l):
                    return True, f"perf:{c['name']}:fail", "fixture failed"
                ratio = cl / max(cs, float(c.get("cpu_floor_s", 0.05)))
                if ratio > float(c.get("max_ratio", 24.0)) or cl > float(c.get("max_large_cpu_s", 25.0)):
                    return True, f"perf:{c['name']}", f"ratio={ratio:.1f}x large={cl:.2f}s cpu"
            elif c.get("kind") == "multi_core_speedup":
                fp = perf_root / c["file"]
                if not fp.is_file():
                    continue
                par, bar = max(2, int(float(c.get("par_cpus", 4.0)))), float(c["min_speedup"])
                best = 0.0
                for _ in range(2):           # one re-measurement below the bar (host-load noise)
                    ok_1, w1, _ = _timed_evm(evm_bin, fp, procs=1)
                    ok_p, wp, _ = _timed_evm(evm_bin, fp, procs=par)
                    if not (ok_1 and ok_p):
                        return True, f"perf:{c['name']}:fail", "fixture failed"
                    best = max(best, w1 / max(wp, 1e-4))
                    if best >= bar:
                        break
                if best < bar:
                    return True, f"perf:{c['name']}", f"speedup={best:.2f}x < {bar}x (GOMAXPROCS 1 vs {par})"
        return None

    def evaluate(tree: Path, m: MutantSpec) -> tuple[bool, str, str]:
        evm_bin = tree / ".mutate-evm"
        b = subprocess.run([go_bin, "build", "-buildvcs=false", "-p", "4", "-o", str(evm_bin), "./cmd/evm"],
                           cwd=tree, capture_output=True, text=True, timeout=180)
        if b.returncode != 0:
            # Non-compiling mutant is invalid, never counted as killed by tests.
            return False, "compile_error", (b.stderr or b.stdout)[-200:]
        if m.check in ("perf", "baseline") and perf_root.is_dir():
            if (perf_kill := _perf_checks(evm_bin)) is not None:
                return perf_kill
        for kind, files in (("statetest", state_files), ("blocktest", block_files)):
            for fp in files:
                if not _run_evm(evm_bin, kind, fp):
                    return True, f"{kind}:{fp.name}", f"failed on {fp.name}"
        return False, "survived", "all checks passed"

    return evaluate
