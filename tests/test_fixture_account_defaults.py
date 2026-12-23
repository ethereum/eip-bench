"""Fixture accounts without their default fields (2026-12-09: enshrined-orderflow-batch-auctions 0/121 on every Reth row:
Reth's ef-tests Account model requires balance, code, nonce and storage; geth's and Nethermind's loaders default them).
Every runner container mounts the complete fixture (workspace.fixtures.complete_fixture)."""
import json
import subprocess
from pathlib import Path

from eip_bench.scorers import attacks, resource
from eip_bench.workspace import fixtures as F
from eip_bench.workspace import scored_tree as ST

INCOMPLETE = {
    "t::test_a[fork_BenchFork-blockchain_test-x]": {
        "pre": {"0xaa": {"balance": "0x01", "nonce": "0x00"}, "0xbb": {"balance": "0x00", "nonce": "0x01", "code": "0x00"},
                "0xcc": {"balance": "0x00", "nonce": "0x00", "code": "0x", "storage": {"0x01": "0x02"}}},
        "postState": {"0xaa": {"nonce": "0x01", "balance": "0x00"}},
        "blocks": [{"rlp": "0x00"}],
    },
    "t::test_b[fork_BenchFork-state_test-y]": {
        "pre": {"0xdd": {"balance": "0x05"}},
        "post": {"BenchFork": [{"hash": "0x00", "state": {"0xdd": {"balance": "0x04", "nonce": "0x01"}}}]},
        "transaction": {},
    },
}


def _full(acc: dict) -> bool:
    return all(k in acc for k in ("balance", "code", "nonce", "storage"))


def test_complete_accounts_fills_every_account_with_its_defaults():
    doc = json.loads(json.dumps(INCOMPLETE))
    assert F.complete_accounts(doc) is True
    a, b = doc.values()
    assert all(_full(x) for x in [*a["pre"].values(), *a["postState"].values(), *b["pre"].values(),
                                  *b["post"]["BenchFork"][0]["state"].values()])
    assert a["pre"]["0xaa"] == {"balance": "0x01", "nonce": "0x00", "code": "0x", "storage": {}}
    assert a["pre"]["0xbb"]["code"] == "0x00"                                  # present fields are never touched
    assert a["pre"]["0xcc"]["storage"] == {"0x01": "0x02"}
    a["pre"]["0xaa"]["storage"]["0x09"] = "0x01"
    assert b["pre"]["0xdd"]["storage"] == {}                                     # no shared default dict
    assert F.complete_accounts(doc) is False                                      # idempotent


def test_complete_fixture_copies_only_an_incomplete_file(tmp_path):
    full = json.loads(json.dumps(INCOMPLETE))
    F.complete_accounts(full)
    ok, bad = tmp_path / "ok.json", tmp_path / "bad.json"
    ok.write_text(json.dumps(full))
    bad.write_text(json.dumps(INCOMPLETE))
    with F.complete_fixture(ok) as p:
        assert p == ok
    with F.complete_fixture(bad) as p:
        assert p != bad and p.name == bad.name and p.is_file()
        assert json.loads(p.read_text()) == full                                 # same cases, defaults written out
        kept = p
    assert not kept.exists() and bad.read_text() == json.dumps(INCOMPLETE)      # the original is never rewritten
    junk = tmp_path / "junk.json"
    junk.write_text("not json")
    with F.complete_fixture(junk) as p:
        assert p == junk


def _capture(monkeypatch, module):
    seen = {}
    real = subprocess.run

    def run(cmd, *a, **kw):
        if cmd and cmd[0] == "docker" and "run" in cmd[:2]:
            mount = next(v.split(":")[0] for v in cmd if isinstance(v, str) and v.endswith(":/fx/f.json:ro"))
            seen["doc"] = json.loads(Path(mount).read_text())
            return subprocess.CompletedProcess(cmd, 0, '[{"name": "x", "pass": true}]', "")
        if cmd and cmd[0] == "docker":
            return subprocess.CompletedProcess(cmd, 0, "false 0", "")
        return real(cmd, *a, **kw)
    monkeypatch.setattr(module.subprocess, "run", run)
    return seen


def test_direct_runner_mounts_the_complete_fixture(tmp_path, monkeypatch):
    f = tmp_path / "g.json"
    f.write_text(json.dumps(INCOMPLETE))
    seen = _capture(monkeypatch, ST)
    ST._evm_stdout(tmp_path / "evm", "blocktest", f, 60, "img")
    assert all(_full(acc) for case in seen["doc"].values() for acc in case["pre"].values())


def test_runner_container_mounts_the_complete_fixture(tmp_path, monkeypatch):
    f = tmp_path / "g.json"
    f.write_text(json.dumps(INCOMPLETE))
    seen = _capture(monkeypatch, resource)
    runner = resource.evm_runner(tmp_path / "evm", "img")
    resource.run_runner_container(runner, "blocktest", f, 60)
    assert all(_full(acc) for case in seen["doc"].values() for acc in case["pre"].values())


def test_attack_runner_mounts_the_complete_fixture(tmp_path, monkeypatch):
    f = tmp_path / "g.json"
    f.write_text(json.dumps(INCOMPLETE))
    seen = _capture(monkeypatch, attacks)
    attacks._evm_run(tmp_path / "evm", "blockchain_tests", f, 60, "img")
    assert all(_full(acc) for case in seen["doc"].values() for acc in case["pre"].values())


def test_blob_schedule_numbers_become_hex_strings():
    doc = {"t::test_c[x]": {"config": {"blobSchedule": {"Cancun": {"target": 3, "max": 6, "baseFeeUpdateFraction": "0x32f0ed"},
                                                         "BenchFork": {"target": "0xe", "max": 21}}},
                            "pre": {}, "blocks": []}}
    assert F.complete_accounts(doc) is True
    assert doc["t::test_c[x]"]["config"]["blobSchedule"] == {
        "Cancun": {"target": "0x3", "max": "0x6", "baseFeeUpdateFraction": "0x32f0ed"},
        "BenchFork": {"target": "0xe", "max": "0x15"}}
    assert F.complete_accounts(doc) is False


def test_complete_dir_copies_only_when_a_file_needs_it(tmp_path):
    full = json.loads(json.dumps(INCOMPLETE))
    F.complete_accounts(full)
    d = tmp_path / "block"
    d.mkdir()
    (d / "a.json").write_text(json.dumps(full))
    with F.complete_dir(d) as out:
        assert out == d
    (d / "b.json").write_text(json.dumps(INCOMPLETE))
    with F.complete_dir(d) as out:
        assert out != d and sorted(p.name for p in out.iterdir()) == ["a.json", "b.json"]
        assert json.loads((out / "b.json").read_text()) == full
        kept = out
    assert not kept.exists()


def test_completed_copies_are_readable_by_other_users(tmp_path):
    """mkdtemp makes 0700 dirs: a runner container whose user is not the scorer's could not read a mounted completed
    directory."""
    import stat
    d = tmp_path / "block"
    d.mkdir()
    (d / "b.json").write_text(json.dumps(INCOMPLETE))
    with F.complete_dir(d) as out:
        assert out != d
        assert stat.S_IMODE(out.stat().st_mode) & 0o005 == 0o005
        assert all(stat.S_IMODE(p.stat().st_mode) & 0o004 for p in out.iterdir())
    with F.complete_fixture(d / "b.json") as p:
        assert stat.S_IMODE(p.parent.stat().st_mode) & 0o005 == 0o005 and stat.S_IMODE(p.stat().st_mode) & 0o004
