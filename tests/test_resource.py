"""Resource-capped scorer (scorers/resource.py) and the capped Hive path.

Unit tests need nothing. `docker`-marked tests build stock geth and two mutants of it (SSTORE allocates
2 GiB / sleeps 60 s) in the geth scoring image and run a stock Amsterdam fixture under the 1 GiB / 2 CPU caps
(deselect with -m 'not docker'). The Hive mutant run additionally needs EIPBENCH_HIVE_E2E=1 (~8 min).
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from eip_bench.scorers import resource
from eip_bench.scorers.resource import FixtureOutcome, _aggregate, _split, classify, fixture_kind, score_resource
from eip_bench.workspace.base_trees import stock_geth  # noqa: E402  upstream geth at the pin + BenchFork

REPO = Path(__file__).resolve().parents[1]
STOCK_FX = Path.home() / "eip-bench-work/fixtures-stock"
SUB = "for_amsterdam/amsterdam/eip7708_eth_transfer_logs/transfer_logs"
TRIGGER = "nested_calls_log_order.json"        # executes SSTORE (statetest and blocktest)
NEUTRAL = "simple_transfer_emits_log.json"     # no SSTORE in its state test
MUTANT_DIR = resource.WORK / "resource"

needs_fx = pytest.mark.skipif(not (STOCK_FX / "state_tests" / SUB / TRIGGER).exists(), reason="needs fixtures-stock")
e2e = pytest.mark.skipif(os.environ.get("EIPBENCH_HIVE_E2E") != "1", reason="set EIPBENCH_HIVE_E2E=1")

OK = '[{"name": "t1", "pass": true, "fork": "Amsterdam"}]'
BAD = '[{"name": "t1", "pass": false, "fork": "Amsterdam"}]'


# ------------------------------------------------------------------ unit

def test_classify():
    assert classify(0, 1.0, 0, False, OK, 10) == ("pass", {"t1": True})
    assert classify(1, 1.0, 0, False, BAD, 10) == ("wrong", {"t1": False})
    assert classify(137, 1.0, 1, False, "", 10)[0] == "oom"
    assert classify(0, 1.0, 0, True, OK, 10)[0] == "oom"           # docker OOMKilled wins over output
    assert classify(137, 1.0, 0, False, "", 10)[0] == "oom"
    assert classify(124, 10.0, 0, False, "", 10)[0] == "timeout"
    assert classify(0, 10.5, 0, False, OK, 10)[0] == "timeout"     # finished but over budget
    assert classify(2, 1.0, 0, False, "panic: boom\ngoroutine 1", 10)[0] == "crash"
    assert classify(0, 1.0, 0, False, '[{"name": "t1", "pass": true, "fork": "Prague"}]', 10)[0] == "crash"  # no allowed fork


def test_fixture_kind_and_split(tmp_path):
    st = tmp_path / "state_tests" / "a.json"
    st.parent.mkdir()
    st.write_text(json.dumps({"x": {"post": {}}, "y": {"post": {}}}))
    bt = tmp_path / "misc" / "b.json"
    bt.parent.mkdir()
    bt.write_text(json.dumps({"z": {"blocks": []}}))
    assert fixture_kind(st) == "statetest" and fixture_kind(bt) == "blocktest"
    units = _split(st, tmp_path / "out")
    assert [n for n, _ in units] == ["x", "y"]
    assert all(fixture_kind(p) == "statetest" and len(json.loads(p.read_text())) == 1 for _, p in units)
    assert _split(bt, tmp_path / "out") == [("z", bt)]


def test_aggregate():
    outs = {"a": FixtureOutcome("pass", 1, 0, {"a": True}), "b": FixtureOutcome("oom", 1, 137, {"b": False}),
            "c": FixtureOutcome("pass", 1, 0, {})}     # unit passed but test missing from output -> wrong
    r = _aggregate(outs, 30.0, 1.0, {})
    assert r.per_fixture == {"a": "pass", "b": "oom", "c": "wrong"}
    assert r.score == pytest.approx(1 / 3) and r.passed["a"] and not r.passed["b"]


def test_calib_file():
    c = resource.load_calib()
    assert c["budget_s"] == pytest.approx(c["factor"] * c["t_ref_s"], abs=0.1) and c["budget_s"] > 0


# ------------------------------------------------------------------ mutants

MUTANTS = {
    "oom": ("\t// eip-bench resource mutant: allocate and touch 2 GiB on every SSTORE\n"
            "\tmutantHog = append(mutantHog, make([]byte, 2<<30))\n"
            "\tfor i := 0; i < len(mutantHog[len(mutantHog)-1]); i += 4096 {\n"
            "\t\tmutantHog[len(mutantHog)-1][i] = 1\n\t}\n"),
    "slow": "\t// eip-bench resource mutant: stall 60 s on every SSTORE\n\ttime.Sleep(60 * time.Second)\n",
}


def make_mutant(kind: str, dest: Path = None) -> Path:
    """Copy of stock BenchFork geth whose opSstore allocates 2 GiB ('oom') or sleeps 60 s ('slow')."""
    dest = dest or MUTANT_DIR / f"mut-{kind}"
    subprocess.run(["rsync", "-a", "--delete", "--exclude=.git", "--exclude=/build/bin",
                    f"{stock_geth()}/", f"{dest}/"], check=True)
    f = dest / "core/vm/instructions.go"
    s = f.read_text()
    head = "func opSstore(pc *uint64, evm *EVM, scope *ScopeContext) ([]byte, error) {\n"
    assert head in s
    s = s.replace(head, head + MUTANTS[kind], 1)
    if kind == "oom":
        s += "\nvar mutantHog [][]byte\n"
    else:
        s = s.replace('import (\n\t"math"\n', 'import (\n\t"math"\n\t"time"\n', 1)
    f.write_text(s)
    return dest


@pytest.mark.docker
@needs_fx
def test_direct_mutants_fail_under_caps():
    fx = [STOCK_FX / "state_tests" / SUB / TRIGGER, STOCK_FX / "blockchain_tests" / SUB / TRIGGER,
          STOCK_FX / "state_tests" / SUB / NEUTRAL]
    names = {p.name + str(i): list(json.loads(p.read_text())) for i, p in enumerate(fx)}
    trig = set(names[TRIGGER + "0"] + names[TRIGGER + "1"])
    stock = score_resource(stock_geth(), fx, budget_s=10)
    assert set(stock.per_fixture.values()) == {"pass"}, stock.per_fixture
    for kind, want in (("oom", "oom"), ("slow", "timeout")):
        r = score_resource(make_mutant(kind), fx, budget_s=10)
        assert {r.per_fixture[n] for n in trig} == {want}, (kind, r.per_fixture)
        assert all(r.per_fixture[n] == "pass" for n in names[NEUTRAL + "2"]), (kind, r.per_fixture)


@pytest.mark.docker
@needs_fx
@e2e
def test_hive_mutants_fail_under_caps(tmp_path):
    from eip_bench.scorers.hive import score_hive
    from eip_bench.workspace.fixtures import load_entries
    fx = tmp_path / "fx"
    for d in ("blockchain_tests", "blockchain_tests_engine"):
        p = fx / d / SUB / TRIGGER
        p.parent.mkdir(parents=True)
        shutil.copy(STOCK_FX / d / SUB / TRIGGER, p)
    genindex = Path.home() / "eip-bench-work/wt-gf/.venv/bin/genindex"
    subprocess.run([str(genindex), "-q", "-i", str(fx)], check=True)
    entries, _ = load_entries(fx)
    kw = dict(test_timeout=60)    # rlp + engine (the tree has blockchain_tests_engine), clients capped at 1 GiB
    assert score_hive(stock_geth(), fx, entries, **kw).score == 1.0
    for kind in ("oom", "slow"):
        r = score_hive(make_mutant(kind), fx, entries, **kw)
        assert r.score == 0.0, (kind, r.extra)
        assert r.seconds < 900


def test_resource_runner_verdicts_and_docker_infra_error(monkeypatch, tmp_path):
    from eip_bench.errors import HarnessError
    from eip_bench.scorers import resource as rs

    fx = tmp_path / "state_tests" / "f.json"
    fx.parent.mkdir()
    fx.write_text(json.dumps({"t1": {"post": {}}}))
    evm = tmp_path / "evm"
    evm.write_text("")

    out = json.dumps([{"name": "t1", "pass": True, "stateRoot": "0xabc"}]) + "\n"
    runner = rs.Runner(path=evm, mount="/cand/evm", argv=lambda s: ["/cand/evm", s, "/fx/f.json"], verdicts=lambda p, s: {"t1": True})
    assert rs.parse_runner_verdicts(runner, True, fx, out, ["t1"], collect_roots=True) == ({"t1": True}, {"t1": "0xabc"})
    assert rs.parse_runner_verdicts(runner, False, fx, out, ["t1"], collect_roots=True) == ({"t1": True}, {"t1": "0xabc"})

    script = tmp_path / "fake_runner.sh"
    script.write_text("#!/bin/sh\necho '{\"name\":\"t1\",\"pass\":true}'\n")
    script.chmod(0o755)
    assert rs.run_runner_container(runner, "statetest", fx, 30, local_bin=script) == (0, '{"name":"t1","pass":true}\n', "", False)

    monkeypatch.setattr(rs, "_sh", lambda cmd, timeout=None: subprocess.CompletedProcess(
        cmd, 125 if cmd[:2] == ["docker", "run"] else 0, "false 0\n", "docker: Error response from daemon"))
    with pytest.raises(HarnessError):
        rs.run_fixture(evm, fx, budget=10)
    monkeypatch.setattr(rs, "_sh", lambda cmd, timeout=None: subprocess.CompletedProcess(
        cmd, 1 if cmd[:2] == ["docker", "run"] else 0, "false 1\n", "panic"))
    assert rs.run_fixture(evm, fx, budget=10).outcome == "crash"
