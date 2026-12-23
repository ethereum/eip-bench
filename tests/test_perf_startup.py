"""perf_scale's absolute caps on a client whose fixture runner has its own start-up cost (scorers.perf_scale
startup_offset, Runner.measure_startup): the cap applies to measured - start-up, the start-up measured with a trivial
fixture on the same host; geth's evm and Reth's runner are judged as measured (2026-12-10: every 1.5 s cap failed on
every Nethermind row, nethtest's .NET start-up alone is ~3 s)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from eip_bench.clients import nethermind as N
from eip_bench.scorers import perf_scale as PS
from eip_bench.scorers.resource import Runner, evm_runner

NAME = "tests/x/test_a.py::test_a[fork_BenchFork-state_test]"


@pytest.fixture(autouse=True)
def _fresh_probe_cache(monkeypatch):
    monkeypatch.setattr(PS, "_STARTUP", {})


def _fake_docker(monkeypatch, cpu_s: float | list[float], probe_cpu_s: float = 2.9, peak_mib: float = 230.0,
                 probe_peak_mib: float = 225.0, wall_s: float | None = None, probe_ok: bool = True,
                 walls: dict[str, tuple[float, float]] | None = None):
    """`cpu_s`: a list gives each fixture run the next value. `walls`: {--cpus value: (a fixture run's wall, a probe
    run's wall)}."""
    calls = []

    def run(cmd, *a, **kw):
        if cmd[:2] == ["docker", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, "false 0\n", "")
        if cmd[:2] == ["docker", "rm"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        probe = any("perf_probe" in str(x) for x in cmd)
        calls.append("probe" if probe else "fixture")
        if probe:
            c, p = probe_cpu_s, probe_peak_mib
        else:
            c, p = (cpu_s.pop(0) if isinstance(cpu_s, list) else cpu_s), peak_mib
        w = c if (wall_s is None or probe) else wall_s
        if walls:
            w = walls[next(x for x in cmd if x.startswith("--cpus="))[len("--cpus="):]][probe]
        names = list(json.loads(Path(PS.PROBE_FIXTURES["statetest"]).read_text())) if probe else [NAME]
        rep = [{"name": n.split("::", 1)[-1] + "_d0g0v0_", "pass": probe_ok or not probe, "fork": "Amsterdam"}
               for n in names]
        out = (f"@@RC 0\n@@NS {int(w * 1e9)}\n@@CPU_US {int(c * 1e6)}\n@@OOM 0\n@@PEAK {int(p * 2**20)}\n"
               f"@@ERR\n@@OUT\n" + json.dumps(rep))
        return subprocess.CompletedProcess(cmd, 0, out, "")
    monkeypatch.setattr(PS.subprocess, "run", run)
    return calls


def _fixture(tmp_path: Path) -> Path:
    f = tmp_path / "state_tests" / "f.json"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps({NAME: {"transaction": {}, "post": {"BenchFork": [{}]}}}))
    return f


def _runner(tmp_path: Path, measure: bool) -> Runner:
    return Runner(tmp_path, "/cand/nethtest", N.nethtest_argv, N.nethtest_verdicts, "img", 35.0, measure_startup=measure)


def test_runner_startup_is_left_out_of_the_cpu_cap(tmp_path, monkeypatch):
    f = _fixture(tmp_path)
    calls = _fake_docker(monkeypatch, cpu_s=3.3, probe_cpu_s=2.9)
    ok, detail, m = PS.run_dos_fixture(_runner(tmp_path, True), f, max_cpu_s=1.5)
    assert ok and m["cpu_s"] == 3.3 and m["startup_cpu_s"] == 2.9 and m["cpu_net_s"] == 0.4, detail
    assert calls == ["fixture", "probe", "probe"]                     # probed once per kind (least of 2 runs)
    ok, _, _ = PS.run_dos_fixture(_runner(tmp_path, True), f, max_cpu_s=1.5)
    assert ok and calls.count("probe") == 2                           # cached
    _fake_docker(monkeypatch, cpu_s=4.7, probe_cpu_s=2.9)             # 1.8 s of the fixture's own: over the cap
    ok, detail, m = PS.run_dos_fixture(_runner(tmp_path, True), f, max_cpu_s=1.5)
    assert not ok and m["outcome"] == "slow" and "1.800s" in detail


def test_runners_without_startup_measurement_are_judged_as_measured(tmp_path, monkeypatch):
    f = _fixture(tmp_path)
    calls = _fake_docker(monkeypatch, cpu_s=3.3)
    ok, _, m = PS.run_dos_fixture(_runner(tmp_path, False), f, max_cpu_s=1.5)
    assert not ok and m["outcome"] == "slow" and "cpu_net_s" not in m and "probe" not in calls
    assert PS.startup_offset(evm_runner(tmp_path / "evm"), "statetest") is None
    # a probe that does not pass gives no offset (judged as measured)
    PS._STARTUP.clear()
    _fake_docker(monkeypatch, cpu_s=3.3, probe_ok=False)
    ok, _, m = PS.run_dos_fixture(_runner(tmp_path, True), f, max_cpu_s=1.5)
    assert not ok and "cpu_net_s" not in m


def test_memory_latency_cap_leaves_out_the_runner_startup(tmp_path, monkeypatch):
    f = _fixture(tmp_path)
    _fake_docker(monkeypatch, cpu_s=3.0, peak_mib=260.0, wall_s=3.1, probe_cpu_s=2.5, probe_peak_mib=225.0)
    ok, detail, m = PS.run_memory_latency_cap(_runner(tmp_path, True), f, max_peak_mib=256.0, max_wall_ms=2000.0)
    assert ok and m["peak_net_mib"] == 35.0 and m["wall_net_ms"] == 600.0, detail
    ok, detail, _ = PS.run_memory_latency_cap(_runner(tmp_path, False), f, max_peak_mib=256.0, max_wall_ms=2000.0)
    assert not ok and "peak memory" in detail


def test_asymptotic_slope_leaves_out_the_runner_startup(tmp_path, monkeypatch):
    """H5 (#316): with nethtest's ~3 s start-up in both CPU times, a superlinear fixture pair passed (3.5 s / 3.1 s).
    The ratio is of the fixtures' own CPU time, as on geth's evm (~0.03 s start-up)."""
    f = _fixture(tmp_path)
    _fake_docker(monkeypatch, cpu_s=[3.1, 3.5], probe_cpu_s=3.0)
    ok, detail, m = PS.run_asymptotic_slope(_runner(tmp_path, True), f, f, max_ratio=4.0)
    assert not ok and m["ratio"] == 5.0 and m["small_cpu_net_s"] == 0.1 and m["startup_cpu_s"] == 3.0, detail
    assert m["small_cpu_s"] == 3.1 and "superlinear" in detail
    _fake_docker(monkeypatch, cpu_s=[3.1, 3.5])
    ok, detail, m = PS.run_asymptotic_slope(_runner(tmp_path, False), f, f, max_ratio=4.0)
    assert ok and m["ratio"] == 1.129 and "startup_cpu_s" not in m, detail


def test_multi_core_speedup_leaves_out_the_runner_startup(tmp_path, monkeypatch):
    """H5 (#316): nethtest's start-up, in both runs, held its measured speedup down and counted against the wall cap.
    Each run is judged on its wall less the start-up measured at the same CPU count."""
    f = _fixture(tmp_path)
    _fake_docker(monkeypatch, cpu_s=1.0, walls={"1.0": (6.0, 3.0), "4.0": (3.0, 2.25)})
    ok, detail, m = PS.run_multi_core_speedup(_runner(tmp_path, True), f, min_speedup=3.0, max_wall_s=1.0)
    assert ok and m["speedup"] == 4.0 and m["wall_par_net_s"] == 0.75, detail      # (6 - 3) / (3 - 2.25)
    assert m["wall_1cpu_s"] == 6.0 and m["startup_wall_1cpu_s"] == 3.0 and m["startup_wall_par_s"] == 2.25
    ok, detail, m = PS.run_multi_core_speedup(_runner(tmp_path, False), f, min_speedup=3.0, max_wall_s=1.0)
    assert not ok and m["speedup"] == 2.0 and "startup_wall_1cpu_s" not in m and "cap" in detail


def test_probe_fixtures_and_runner_flags():
    for kind, path in PS.PROBE_FIXTURES.items():
        doc = json.loads(Path(path).read_text())
        (name,) = doc
        assert "fork_Amsterdam" in name and ("blocks" in doc[name]) == (kind == "blocktest")
    assert N.resource_runner(Path("/x")).measure_startup and not evm_runner(Path("/x")).measure_startup
