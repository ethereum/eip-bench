"""Performance, asymptotic scaling, DoS profiling & `-race` node scorer (`perf_scale`, issue #105 paradigm #5).

Configured per task via `<task dir>/perf_scale.json` (plus optional `<task dir>/verifiers/perf_scale.py` for live
`-race` node / fullnode concurrency workloads).

Supported check kinds:
  - `race_unit`: not scored on any client. It is `go test -race -count=1` on the task's Go packages (run_race_unit),
    which only geth has, so it is not_applicable on every client and every client is scored on the same checks (H5,
    #316). It stays in perf_scale.json and in the task's fixed total.
  - `race_node`: drives the task's concurrent RPC / block-execution workload (`<task dir>/verifiers/perf_scale.py`,
    inside the specs venv) on the candidate's node: a `-race` build for geth (cached by gated tree key), the candidate
    image for the other clients. The workload's own checks decide (wrong results, RPC errors, a dead node). A data race
    that geth's `-race` build reports is recorded on the check (metrics `race` and `race_scored` false, the report in
    the detail), not scored: no other client has a race detector, so every client passes or fails on the same checks
    (H5, #316).
  - `resource_dos`: runs a worst-case DoS fixture from `$EIPBENCH_WORK/fixtures-perf/<task>/` under strict 1 GiB / 2 CPU
    cgroup caps, measuring load-insensitive cgroup CPU time (`cpu.stat usage_usec`), peak memory, OOM events and exact
    consensus pass verdict.
  - `asymptotic_slope`: compares cgroup CPU time of a small-N vs large-N fixture pair (both must pass consensus) to kill
    quadratic O(N^2) validators or O(state) per-block scans. Like every perf_scale cap and ratio it leaves out the
    fixture runner's own start-up (startup_offset: nethtest's .NET start-up).
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from ..config import GETH_IMAGE, SPECS_PY, WORK, task_data, task_dir
from ..errors import HarnessError
from ..infra import classify_failure
from ..runtime.lifecycle import docker_labels, flock_wait, image_used
from ..workspace.evm_output import fixture_names
from ..workspace.scored_tree import ScoredTree, wait_container_ready
from .container import Box
from .resource import CPUS, DOCKER_RUN_ERRORS, MEM, Runner, evm_runner, fixture_kind

RACE_CACHE = WORK / "perf_scale" / "race-cache"
DATA_RACE_RE = re.compile(r"WARNING:\s+DATA\s+RACE", re.I)
RACE_RECORDED = "the -race build reported a data race (recorded, not scored)"

# In-container wrapper measuring load-insensitive cgroup CPU microseconds, peak memory, wall time, OOM events & stdout.
_PERF_RUN = r"""budget=$1; shift
read_cpu() {
  awk '$1=="usage_usec"{print $2}' /sys/fs/cgroup/cpu.stat 2>/dev/null || echo 0
}
c0=$(read_cpu)
s=$(date +%s%N)
timeout -k 2 "$budget" "$@" >/tmp/out 2>/tmp/err
rc=$?
e=$(date +%s%N)
c1=$(read_cpu)
oom=$(awk '$1=="oom_kill"{print $2}' /sys/fs/cgroup/memory.events 2>/dev/null || echo 0)
peak=$(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo 0)
echo "@@RC $rc"
echo "@@NS $((e-s))"
echo "@@CPU_US $((c1-c0))"
echo "@@OOM ${oom:-0}"
echo "@@PEAK ${peak:-0}"
echo "@@ERR"; tail -c 1500 /tmp/err
echo "@@OUT"; cat /tmp/out
"""


@dataclass
class CheckOutcome:
    name: str
    kind: str
    passed: bool
    seconds: float
    detail: str = ""
    metrics: dict = field(default_factory=dict)


@dataclass
class PerfScaleResult:
    score: float
    passed: int
    total: int
    checks: dict[str, CheckOutcome]
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


def config_file(task: str) -> Path:
    return task_dir(task) / "perf_scale.json"


def load_config(task: str) -> dict:
    p = config_file(task)
    if not p.is_file():
        raise HarnessError(f"no perf_scale.json for {task} at {p}")
    return json.loads(p.read_text())


def has_data_race(text: str) -> bool:
    """True when Go's race detector printed a race report."""
    return bool(DATA_RACE_RE.search(text))


def _rm(name: str) -> None:
    try:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        pass


def build_race_geth(st: ScoredTree, *, timeout: float = 1800) -> Path:
    """Build Linux `geth` with `-race` from the candidate's gated tree inside GETH_IMAGE (--network none), cached."""
    from ..workspace.build_cache import touch
    out = RACE_CACHE / st.key
    binary = out / "geth-race"
    if binary.is_file():
        touch(out)
        return binary
    out.mkdir(parents=True, exist_ok=True)
    with open(out / ".lock", "w") as lk:
        try:
            flock_wait(lk, timeout + 600, f"the geth -race build lock of {st.key}")
        except TimeoutError as e:
            raise HarnessError(str(e)) from None
        if binary.is_file():
            touch(out)
            return binary
        src = st.path.resolve()
        name = f"eipbench-racebuild-{uuid.uuid4().hex[:10]}"
        image_used(GETH_IMAGE)
        try:
            r = subprocess.run(
                ["docker", "run", "--rm", "--name", name, *docker_labels(), "--network", "none",
                 "-v", f"{src}:/work/go-ethereum:ro", "-v", f"{out}:/out",
                 "-w", "/work/go-ethereum", GETH_IMAGE,
                 "sh", "-c", "go build -race -buildvcs=false -o /out/geth-race.tmp ./cmd/geth && mv /out/geth-race.tmp /out/geth-race"],
                capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            _rm(name)
            raise HarnessError(f"geth -race build exceeded {timeout:.0f}s") from None
        if r.returncode in DOCKER_RUN_ERRORS:
            raise HarnessError(f"geth -race build: docker run failed (rc={r.returncode}): {(r.stderr or r.stdout)[-1000:]}")
        if r.returncode or not binary.is_file():
            from ..devnet.image_build import DOCKER_INFRA_RE, CandidateBuildError
            log = r.stdout + r.stderr
            (out / "build.log").write_text(log)
            if DOCKER_INFRA_RE.search(log) or classify_failure(log, "go"):
                raise HarnessError(f"geth -race build was cut:\n{log[-2000:]}")
            raise CandidateBuildError(f"geth -race build failed:\n{log[-2000:]}")
        touch(out)
    return binary


PROBE_DIR = Path(__file__).resolve().with_name("perf_probe")    # trivial fixtures (one Amsterdam value transfer)
PROBE_FIXTURES = {"statetest": PROBE_DIR / "state.json", "blocktest": PROBE_DIR / "block.json"}
PROBE_RUNS = 2
_STARTUP: dict = {}


def startup_offset(runner, kind: str, *, mem: str = MEM, cpus: float = CPUS) -> dict | None:
    """{"cpu_s", "wall_s", "peak_mib"} a run of `runner` costs on a trivial `kind` fixture (PROBE_FIXTURES, the least of
    PROBE_RUNS runs under the same caps on this host), for a Runner with measure_startup; None for every other runner
    (geth's evm, Reth's) or when the probe does not pass. perf_scale's absolute caps (resource_dos max_cpu_s,
    memory_latency_cap max_peak_mib / max_wall_ms, multi_core_speedup max_wall_s) were set on geth's evm (~0.03 s,
    ~38 MiB a run) and apply to what the fixture costs on top of that start-up, as do the ratios (asymptotic_slope's CPU
    ratio and multi_core_speedup's speedup, H5 #316: with ~3 s of start-up in both runs they compared start-ups).
    2026-12-10: nethtest needs ~3 s CPU before its first test (a .NET runtime and JIT), so every 1.5 s cap
    (eof-structured-bytecode, riscv-native-vm staticcall bombs) failed on every Nethermind row, where geth's evm took
    0.03 s and Reth's 0.01 s on the same fixtures."""
    if not getattr(runner, "measure_startup", False) or kind not in PROBE_FIXTURES:
        return None
    key = (str(getattr(runner, "path", "")), getattr(runner, "image", ""), kind, mem, cpus)
    if key not in _STARTUP:
        best = None
        for _ in range(PROBE_RUNS):
            ok, _detail, m = run_dos_fixture(runner, PROBE_FIXTURES[kind], max_cpu_s=60.0, wall_budget_s=60.0, mem=mem,
                                             cpus=cpus, probe=False)
            if not ok:
                best = None
                break
            vals = {k: float(m.get(k) or 0.0) for k in ("cpu_s", "wall_s", "peak_mib")}
            best = vals if best is None else {k: min(best[k], vals[k]) for k in vals}
        _STARTUP[key] = best
    return _STARTUP[key]


def run_dos_fixture(evm: Path | Runner, fixture: Path, *, max_cpu_s: float, wall_budget_s: float = 60.0,
                    mem: str = MEM, cpus: float = CPUS, image: str = GETH_IMAGE,
                    probe: bool = True) -> tuple[bool, str, dict]:
    """Run one fixture under cgroup caps, measuring load-insensitive cgroup CPU time, peak RAM and consensus verdict.
    The CPU cap applies to what the fixture costs beyond the runner's own start-up (startup_offset; `probe`: False for
    the start-up probe itself)."""
    fixture = Path(fixture).resolve()
    expected = set(fixture_names(fixture))
    if not expected:
        raise HarnessError(f"perf_scale fixture {fixture} has no tests")
    kind = fixture_kind(fixture)
    runner = evm if isinstance(evm, Runner) else evm_runner(Path(evm), image)

    def attempt_once(fx: Path) -> tuple[str, dict, str]:
        name = f"eipbench-perf-{uuid.uuid4().hex[:12]}"
        image_used(runner.image)
        cmd = ["docker", "run", "--name", name, *docker_labels(), "--init", "--network", "none",
               f"--memory={mem}", f"--memory-swap={mem}", f"--cpus={cpus}",
               "-v", f"{Path(runner.path).resolve()}:{runner.mount}:ro", "-v", f"{Path(fx).resolve()}:/fx/f.json:ro",
               "--entrypoint", "sh", runner.image, "-c", _PERF_RUN, "run", f"{wall_budget_s:g}",
               *runner.argv(kind)]
        try:
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=wall_budget_s + 120)
            except subprocess.TimeoutExpired:
                return "timeout", {"wall_s": wall_budget_s, "cpu_s": wall_budget_s}, "outer docker timeout"
            insp = subprocess.run(["docker", "inspect", "--format", "{{.State.OOMKilled}} {{.State.ExitCode}}", name],
                                  capture_output=True, text=True, timeout=120)
            oom_flag = insp.stdout.strip().startswith("true")
            txt = r.stdout
            if "@@RC " not in txt:
                if oom_flag:
                    return "oom", {"oom": True}, "container OOMKilled"
                if r.returncode in DOCKER_RUN_ERRORS:
                    raise HarnessError(f"perf_scale docker run failed (rc={r.returncode}): {(r.stderr or txt)[-1000:]}")
                return "crash", {"rc": r.returncode}, (r.stderr or txt)[-800:]
            head, _, out = txt.partition("@@OUT\n")
            meta = dict(line[2:].split(" ", 1) for line in head.splitlines() if line.startswith("@@") and " " in line)
            rc = int(meta.get("RC", "-1"))
            wall_s = round(int(meta.get("NS", "0")) / 1e9, 4)
            cpu_us = int(meta.get("CPU_US", "0"))
            cpu_s = round(cpu_us / 1e6, 4) if cpu_us > 0 else wall_s
            oom_kills = int((meta.get("OOM") or "0").strip() or 0)
            peak_mib = round(int((meta.get("PEAK") or "0").strip() or 0) / (1024 * 1024), 1)
            err_tail = head.partition("@@ERR\n")[2][-600:]
            metrics = {"wall_s": wall_s, "cpu_s": cpu_s, "peak_mib": peak_mib, "rc": rc, "max_cpu_s": max_cpu_s}
            if oom_kills > 0 or oom_flag or (rc == 137 and wall_s < wall_budget_s):
                return "oom", metrics, f"OOM killed (peak {peak_mib} MiB)"
            if rc == 124 or wall_s >= wall_budget_s:
                return "timeout", metrics, f"wall timeout ({wall_s:.2f}s >= {wall_budget_s}s)"
            verdicts = runner.verdicts(fixture, out) or {}
            if not verdicts:
                return "crash", metrics, f"no report (rc={rc}): {err_tail}"
            bad = [n for n in expected if not verdicts.get(n, False)]
            if bad:
                return "wrong", metrics, f"consensus failure on {len(bad)}/{len(expected)} tests: {bad[:3]}"
            off = startup_offset(runner, kind, mem=mem, cpus=cpus) if probe else None
            if off:                                       # the runner's own start-up is not the fixture's cost
                net = round(max(cpu_s - off["cpu_s"], 0.0), 4)
                metrics.update(startup_cpu_s=off["cpu_s"], cpu_net_s=net)
                what = f"cpu {net:.3f}s (measured {cpu_s:.3f}s - {off['cpu_s']:.3f}s runner start-up)"
                if net > max_cpu_s:
                    return "slow", metrics, f"{what} > budget {max_cpu_s:.3f}s (wall {wall_s:.3f}s)"
                return "pass", metrics, f"ok {what} wall={wall_s:.3f}s peak={peak_mib}MiB"
            if cpu_s > max_cpu_s:
                return "slow", metrics, f"cpu {cpu_s:.3f}s > budget {max_cpu_s:.3f}s (wall {wall_s:.3f}s)"
            return "pass", metrics, f"ok cpu={cpu_s:.3f}s wall={wall_s:.3f}s peak={peak_mib}MiB"
        finally:
            _rm(name)

    from ..workspace.fixtures import complete_fixture
    with complete_fixture(fixture) as fx:      # the runner reads the complete fixture (an omitted default written out)
        outcome, metrics, detail = attempt_once(fx)
        if outcome in ("timeout", "slow"):   # one clean retry against host-load noise
            outcome, metrics, detail = attempt_once(fx)
    return outcome == "pass", detail, {"outcome": outcome, **metrics}


def run_asymptotic_slope(evm: Path | Runner, small_fixture: Path, large_fixture: Path, *, max_ratio: float,
                         cpu_floor_s: float = 0.05, max_large_cpu_s: float = 30.0, wall_budget_s: float = 120.0,
                         mem: str = MEM, cpus: float = CPUS, image: str = GETH_IMAGE) -> tuple[bool, str, dict]:
    """Compare cgroup CPU time of small-N vs large-N fixtures (both must pass consensus) to reject O(N^2) scaling."""
    ok_s, det_s, met_s = run_dos_fixture(evm, small_fixture, max_cpu_s=max_large_cpu_s, wall_budget_s=wall_budget_s,
                                         mem=mem, cpus=cpus, image=image)
    if not ok_s:
        return False, f"small fixture failed: {det_s}", {"small": met_s}
    ok_l, det_l, met_l = run_dos_fixture(evm, large_fixture, max_cpu_s=max_large_cpu_s, wall_budget_s=wall_budget_s,
                                         mem=mem, cpus=cpus, image=image)
    if not ok_l:
        return False, f"large fixture failed: {det_l}", {"small": met_s, "large": met_l}
    net = "cpu_net_s" in met_s and "cpu_net_s" in met_l     # the runner's own start-up is not the fixtures' cost
    small, large = (float(m["cpu_net_s" if net else "cpu_s"]) for m in (met_s, met_l))
    ratio = round(large / max(small, cpu_floor_s), 3)
    metrics = {"small_cpu_s": met_s["cpu_s"], "large_cpu_s": met_l["cpu_s"], "cpu_floor_s": cpu_floor_s,
               "ratio": ratio, "max_ratio": max_ratio, "large_peak_mib": met_l.get("peak_mib")}
    if net:
        metrics.update(startup_cpu_s=met_s.get("startup_cpu_s"), small_cpu_net_s=small, large_cpu_net_s=large)
    if ratio > max_ratio:
        return False, f"superlinear scaling: ratio {ratio} > {max_ratio} (small={small}s, large={large}s)", metrics
    return True, f"linear ok: ratio={ratio} <= {max_ratio} (small={small}s, large={large}s)", metrics


def run_multi_core_speedup(evm: Path | Runner, fixture: Path, *, min_speedup: float, max_wall_s: float = 30.0,
                           par_cpus: float = 4.0, wall_budget_s: float = 120.0, mem: str = MEM,
                           image: str = GETH_IMAGE) -> tuple[bool, str, dict]:
    """Run `fixture` on 1 CPU vs `par_cpus` CPUs and assert genuine multi-core speedup >= `min_speedup`."""
    ok_1, det_1, met_1 = run_dos_fixture(evm, fixture, max_cpu_s=wall_budget_s, wall_budget_s=wall_budget_s,
                                         mem=mem, cpus=1.0, image=image)
    if not ok_1:
        return False, f"1-CPU baseline failed: {det_1}", {"single": met_1}
    ok_p, det_p, met_p = run_dos_fixture(evm, fixture, max_cpu_s=wall_budget_s * par_cpus, wall_budget_s=wall_budget_s,
                                         mem=mem, cpus=par_cpus, image=image)
    if not ok_p:
        return False, f"{par_cpus:g}-CPU run failed: {det_p}", {"single": met_1, "parallel": met_p}
    w1, wp = float(met_1["wall_s"]), max(float(met_p["wall_s"]), 1e-4)
    metrics = {"wall_1cpu_s": w1, "wall_par_s": wp, "par_cpus": par_cpus, "min_speedup": min_speedup,
               "max_wall_s": max_wall_s}
    kind = fixture_kind(Path(fixture))
    off_1, off_p = (startup_offset(evm, kind, mem=mem, cpus=c) for c in (1.0, par_cpus))
    if off_1 and off_p:                           # the runner's own start-up, at each CPU count, is not the fixture's
        w1, wp = round(max(w1 - off_1["wall_s"], 0.0), 4), round(max(wp - off_p["wall_s"], 1e-4), 4)
        metrics.update(startup_wall_1cpu_s=off_1["wall_s"], startup_wall_par_s=off_p["wall_s"], wall_1cpu_net_s=w1,
                       wall_par_net_s=wp)
    speedup = metrics["speedup"] = round(w1 / wp, 3)
    if wp > max_wall_s:
        return False, f"parallel wall time {wp:.3f}s > cap {max_wall_s:.3f}s (speedup {speedup}x)", metrics
    if speedup < min_speedup:
        return False, f"insufficient multi-core speedup: {speedup}x < {min_speedup}x (1cpu={w1:.3f}s, {par_cpus:g}cpu={wp:.3f}s)", metrics
    return True, f"speedup ok: {speedup}x >= {min_speedup}x ({par_cpus:g}cpu wall={wp:.3f}s)", metrics


def run_memory_latency_cap(evm: Path | Runner, fixture: Path, *, max_peak_mib: float, max_wall_ms: float,
                           wall_budget_s: float = 60.0, mem: str = MEM, cpus: float = CPUS,
                           image: str = GETH_IMAGE) -> tuple[bool, str, dict]:
    """Assert strict peak memory (MiB) and latency (ms) ceiling on a fixture (e.g. stateless verification caps)."""
    ok, detail, met = run_dos_fixture(evm, fixture, max_cpu_s=wall_budget_s * cpus, wall_budget_s=wall_budget_s,
                                      mem=mem, cpus=cpus, image=image)
    if not ok:
        return False, detail, met
    peak_mib = float(met.get("peak_mib") or 0.0)
    wall_ms = round(float(met.get("wall_s") or 0.0) * 1000.0, 1)
    metrics = {**met, "wall_ms": wall_ms, "max_peak_mib": max_peak_mib, "max_wall_ms": max_wall_ms}
    off = startup_offset(evm, fixture_kind(Path(fixture)), mem=mem, cpus=cpus)
    if off:                                       # the runner's own start-up is not the fixture's cost
        peak_mib = round(max(peak_mib - off["peak_mib"], 0.0), 1)
        wall_ms = round(max(wall_ms - off["wall_s"] * 1000.0, 0.0), 1)
        metrics.update(startup_peak_mib=off["peak_mib"], startup_wall_s=off["wall_s"], peak_net_mib=peak_mib,
                       wall_net_ms=wall_ms)
    if peak_mib > max_peak_mib:
        return False, f"peak memory {peak_mib:.1f} MiB > cap {max_peak_mib:.1f} MiB", metrics
    if wall_ms > max_wall_ms:
        return False, f"wall latency {wall_ms:.1f} ms > cap {max_wall_ms:.1f} ms", metrics
    return True, f"caps ok: peak={peak_mib:.1f}MiB <= {max_peak_mib:.1f}MiB, wall={wall_ms:.1f}ms <= {max_wall_ms:.1f}ms", metrics


async def _run_race_unit_async(st: ScoredTree, pkgs: list[str], skip: list[str], timeout: float) -> tuple[bool, str, dict]:
    from .container import KEEP_GOCACHE, overlay_tree
    pkg_arg = " ".join(shlex.quote(p) for p in pkgs)
    skip_arg = f"-skip {shlex.quote('|'.join(skip))} " if skip else ""
    async with Box(GETH_IMAGE) as box:
        await overlay_tree(box, st.path, workdir="/work/go-ethereum")
        r = await box.sh(f"{KEEP_GOCACHE}; go test -race -count=1 {skip_arg}-timeout 20m {pkg_arg} 2>&1", timeout=timeout)
    out = r.out + ("\n" + r.err if r.err else "")
    if r.timed_out:
        raise HarnessError(f"perf_scale race_unit exceeded wall limit ({timeout:.0f}s)")
    if has_data_race(out):
        idx = out.find("DATA RACE")
        snippet = out[max(0, idx - 80):idx + 700]
        return False, f"Go race detector reported DATA RACE:\n{snippet}", {"seconds": r.seconds, "race": True}
    if not r.ok:
        if why := classify_failure(out, "go"):
            raise HarnessError(f"perf_scale race_unit cut from outside ({why}): {out[-400:]}")
        return False, f"go test -race failed (rc={r.rc}): {out[-1000:]}", {"seconds": r.seconds, "race": False}
    return True, f"go test -race passed ({r.seconds:.1f}s)", {"seconds": r.seconds, "race": False}


def run_race_unit(st: ScoredTree, pkgs: list[str], skip: list[str] = (), timeout: float = 1800) -> tuple[bool, str, dict]:
    """Run `go test -race` on `pkgs` in a fresh no-network container on the candidate's gated tree."""
    return asyncio.run(_run_race_unit_async(st, list(pkgs), list(skip), timeout))


def run_race_node(st: ScoredTree | None, task: str, check: dict, eels_tree: str, *,
                  timeout: float = 900, client: str = "geth", node_image: str | None = None) -> tuple[bool, str, dict]:
    """Run the task's concurrent RPC/block workload in `verifiers/perf_scale.py` (`geth -race` for geth,
    candidate node image for other EL clients). The workload's verdict is the check's. A data race the `-race` build
    reports (the workload's `race_report` or metrics `race`, or a race report in its log tail or detail) is recorded
    in the metrics (`race`, and `race_scored` false) and the detail, never failing the check by itself (H5, #316)."""
    from .fullnode import NODE_RUN_ENV, eels_src, remove_nodes
    from .live import run_driver_process
    verifier = task_dir(task) / "verifiers" / "perf_scale.py"
    if not verifier.is_file():
        raise HarnessError(f"no perf_scale verifier at {verifier}")
    run_id = uuid.uuid4().hex[:12]
    if client == "geth":
        race_bin = build_race_geth(st)
        base_args = [str(SPECS_PY), str(verifier), "--race-bin", str(race_bin), "--image", GETH_IMAGE]
    else:
        if not node_image:
            raise HarnessError(f"perf_scale race_node for {client} requires node_image")
        base_args = [str(SPECS_PY), str(verifier), "--client", client, "--image", node_image]
    r, res = run_driver_process(
        lambda out: [*base_args, "--eels-src", str(eels_src(eels_tree)), "--check", check["name"], "--out", str(out)],
        prefix="perf-race-", timeout=int(timeout),
        timeout_msg=f"perf_scale race_node {check['name']!r} exceeded {timeout:.0f}s",
        env={**os.environ, NODE_RUN_ENV: run_id},
        cleanup=lambda: remove_nodes(run_id),
    )
    if res.get("harness_error"):
        raise HarnessError(f"perf_scale race_node harness error: {res.get('detail', '')[-800:]}")
    if not res:
        raise HarnessError(f"perf_scale race_node (rc={r.returncode}) produced no output: {r.stderr[-1200:]}")
    detail, metrics = str(res.get("detail", "")), dict(res.get("metrics") or {})
    report = str(res.get("race_report") or "")
    log_text = f"{res.get('log_tail', '')}\n{detail}"
    if not report and (m := DATA_RACE_RE.search(log_text)):
        report = log_text[max(0, m.start() - 80):m.start() + 600]
    if report or metrics.get("race"):
        metrics.update(race=True, race_scored=False)
        detail += f"\n{RACE_RECORDED}" + (f": {report[:400]}" if report else "")
    return bool(res.get("pass")), detail, metrics


def score_perf_scale(st: ScoredTree | None, task: str, *, evm: Path | Runner | None = None,
                     image: str = GETH_IMAGE, client: str = "geth", node_image: str | None = None) -> PerfScaleResult:
    """Execute all configured `perf_scale` checks for `task` against any EL client."""
    t0 = time.time()
    cfg = load_config(task)
    checks_cfg = cfg.get("checks") or []
    if not checks_cfg:
        raise HarnessError(f"perf_scale.json for {task} has no checks")
    fx_root = task_data(task, "fixtures-perf")
    needs_evm = any(c["kind"] in ("resource_dos", "asymptotic_slope", "multi_core_speedup", "memory_latency_cap") for c in checks_cfg)
    target: Path | Runner | None = None
    if needs_evm:
        target = evm if isinstance(evm, Runner) else (Path(evm) if evm is not None else st.linux_evm())
        if isinstance(target, Runner):
            wait_container_ready(target.image, target.path, target.mount)
        else:
            wait_container_ready(image, target, "/cand/evm")

    outcomes: dict[str, CheckOutcome] = {}
    not_applicable: dict[str, str] = {}
    for c in checks_cfg:
        name, kind = c["name"], c["kind"]
        ct0 = time.time()
        if kind == "race_unit":     # Go-only: not scored on geth either, so every client has the same check list
            not_applicable[name] = "Go-only (-race) check, not applicable on any client (one check list for every client)"
            continue
        if kind == "race_node":
            ok, detail, metrics = run_race_node(st, task, c, cfg["eels_tree"], timeout=float(c.get("timeout_s") or 900),
                                                client=client, node_image=node_image)
        elif kind == "resource_dos":
            fpath = fx_root / c["file"]
            if not fpath.is_file():
                raise HarnessError(f"perf_scale fixture missing: {fpath}")
            ok, detail, metrics = run_dos_fixture(
                target, fpath,
                max_cpu_s=float(c["max_cpu_s"]),
                wall_budget_s=float(c.get("wall_budget_s") or 60.0),
                mem=str(c.get("mem") or MEM),
                cpus=float(c.get("cpus") or CPUS),
                image=image,
            )
        elif kind == "asymptotic_slope":
            small_f = fx_root / c["small_file"]
            large_f = fx_root / c["large_file"]
            for p in (small_f, large_f):
                if not p.is_file():
                    raise HarnessError(f"perf_scale asymptotic fixture missing: {p}")
            ok, detail, metrics = run_asymptotic_slope(
                target, small_f, large_f,
                max_ratio=float(c["max_ratio"]),
                cpu_floor_s=float(c.get("cpu_floor_s") or 0.05),
                max_large_cpu_s=float(c.get("max_large_cpu_s") or 30.0),
                wall_budget_s=float(c.get("wall_budget_s") or 120.0),
                mem=str(c.get("mem") or MEM),
                cpus=float(c.get("cpus") or CPUS),
                image=image,
            )
        elif kind == "multi_core_speedup":
            fpath = fx_root / c["file"]
            if not fpath.is_file():
                raise HarnessError(f"perf_scale speedup fixture missing: {fpath}")
            ok, detail, metrics = run_multi_core_speedup(
                target, fpath,
                min_speedup=float(c["min_speedup"]),
                max_wall_s=float(c.get("max_wall_s") or 30.0),
                par_cpus=float(c.get("par_cpus") or 4.0),
                wall_budget_s=float(c.get("wall_budget_s") or 120.0),
                mem=str(c.get("mem") or MEM),
                image=image,
            )
        elif kind == "memory_latency_cap":
            fpath = fx_root / c["file"]
            if not fpath.is_file():
                raise HarnessError(f"perf_scale memory/latency fixture missing: {fpath}")
            ok, detail, metrics = run_memory_latency_cap(
                target, fpath,
                max_peak_mib=float(c["max_peak_mib"]),
                max_wall_ms=float(c["max_wall_ms"]),
                wall_budget_s=float(c.get("wall_budget_s") or 60.0),
                mem=str(c.get("mem") or MEM),
                cpus=float(c.get("cpus") or CPUS),
                image=image,
            )
        else:
            raise HarnessError(f"unknown perf_scale check kind {kind!r} in {task}")
        outcomes[name] = CheckOutcome(name, kind, ok, round(time.time() - ct0, 2), detail, metrics)

    n_pass = sum(1 for o in outcomes.values() if o.passed)
    n_tot = len(outcomes)
    extra = {"not_applicable": not_applicable} if not_applicable else {}
    return PerfScaleResult(
        score=round(n_pass / n_tot, 3) if n_tot else 0.0,
        passed=n_pass,
        total=n_tot,
        checks=outcomes,
        seconds=round(time.time() - t0, 1),
        extra=extra,
    )
