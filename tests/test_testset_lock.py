"""The frozen, versioned test set (C1 #310, M6 #323): tasks/testset.lock.json pins every task's tests.json and the
other task files that define its checks (and, when known, its hidden data on a scoring host), scripts/lock_testset.py
writes it and bumps its version on any change, every scored row records its test set, strict mode refuses a task whose
inputs differ from the lock, and tests/fixtures/testset_versions.jsonl keeps one record (version, date, tasks, root cause) per
version."""
import asyncio
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from inspect_ai.util import Store

from eip_bench import config
from eip_bench.config import TESTSET_LOCK, all_tasks, task_dir
from eip_bench.runtime import provenance as prov

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ROOT / "tests" / "fixtures" / "testset_versions.jsonl"
SCRIPT = ROOT / "scripts" / "lock_testset.py"
FIX = ("A change to a scored task is a new test-set version: run `uv run python scripts/lock_testset.py --source DIR` and add the "
       "version, date, tasks and root cause to tests/fixtures/testset_versions.jsonl")
EMPTY = hashlib.sha256(b"").hexdigest()


def test_the_lock_pins_every_tasks_tests_json_and_task_files(task_release):
    """CI fails when a task's tests.json or task files change without the lock, when a task is added or removed without
    it, and when the lock is not one the script wrote (an edit by hand, a merge of two locks)."""
    try:
        lock = prov.read_lock()
    except ValueError as e:
        pytest.fail(f"{e}. {FIX}")
    assert lock is not None, f"no {TESTSET_LOCK}. {FIX}"
    stale = prov.unlocked(lock)
    assert not stale, (f"{len(stale)} task(s) differ from test set {lock['version']} "
                       f"({TESTSET_LOCK}): "
                       + ", ".join(f"{t} ({', '.join(d)})" for t, d in sorted(stale.items())) + f". {FIX}")


def test_every_test_set_version_has_a_changelog_entry():
    version = json.loads(config.PIN.read_bytes())["testset_version"]
    records = [json.loads(line) for line in VERSIONS.read_text().splitlines()]
    assert [r["version"] for r in records] == list(range(1, version + 1)), FIX
    assert all(r["tasks"].strip() and r["cause"].strip() for r in records), FIX
    dates = [datetime.date.fromisoformat(r["date"]) for r in records]
    assert dates == sorted(dates), f"the changelog's dates go back: {dates}"


def test_the_check_sees_a_change_to_a_check_and_not_to_the_task_text(tmp_path, monkeypatch):
    """What the CI test above finds when a change to bid-burn reaches it without a new lock: tests.json, a verifier, a
    new task file and a scoring key of task.yaml (hidden_exclude) are part of the test set. The task text, the erratum,
    a comment, the agent's time limit, the hardening metadata and caches are not."""
    lock = prov.next_lock(None)
    copy = tmp_path / "bid-burn"
    real = prov.task_dir
    monkeypatch.setattr(prov, "task_dir", lambda t: copy if t == "bid-burn" else real(t))

    def after(change) -> dict:
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(task_dir("bid-burn"), copy)
        change()
        return prov.unlocked(lock)

    def append(rel, text):
        return lambda: (copy / rel).write_text((copy / rel).read_text() + text)

    def task_yaml(**keys):        # task.yaml with `keys` set, written back without its comments
        def change():
            cfg = yaml.safe_load((copy / "task.yaml").read_text())
            (copy / "task.yaml").write_text(yaml.safe_dump({**cfg, **keys}))
        return change

    def cache():
        (copy / "verifiers" / "__pycache__").mkdir(exist_ok=True)   # there when a test imported the verifier
        (copy / "verifiers" / "__pycache__" / "pair.cpython-312.pyc").write_bytes(b"\0")
        (copy / ".DS_Store").write_bytes(b"\0")
    meta = [*config.hardened_after_results("bid-burn"), "e" * 40]
    assert after(lambda: None) == {}
    for unscored in (append("spec.md", "\nA clarification.\n"), append("erratum.md", "\nmore\n"),
                     append("task.yaml", "# a comment\n"), task_yaml(), task_yaml(title="Burn the bid"),
                     task_yaml(agent_timeout_s=7200, agent_cpus=8, agent_memory="16g"),
                     task_yaml(hardened_after_results=meta), cache):
        assert after(unscored) == {}
    assert after(append("tests.json", " ")) == {"bid-burn": ["tests.json"]}
    assert after(task_yaml(hidden_exclude=list(config.hidden_exclude("bid-burn"))[1:])) == {"bid-burn": ["task files"]}
    assert after(task_yaml(pyspec_tree="a" * 40)) == {"bid-burn": ["task files"]}
    assert after(append("verifiers/pair.py", "\n# relaxed\n")) == {"bid-burn": ["task files"]}
    assert after(lambda: (copy / "verifiers" / "extra.py").write_text("")) == {"bid-burn": ["task files"]}
    gone = {**lock, "tasks": {t: e for t, e in lock["tasks"].items() if t != "bid-burn"}}
    assert prov.unlocked({**gone, "tasks": {**gone["tasks"], "old-name": {}}}) == {
        "bid-burn": ["not in the lock"], "old-name": ["not a task of the checkout"]}


def test_next_lock_bumps_the_version_on_any_change(tmp_path):
    first = prov.next_lock(None)
    assert first["version"] == 1 and sorted(first["tasks"]) == sorted(all_tasks())
    assert first["digest"] == prov.lock_digest(first["tasks"]) and first["tasks"]["bid-burn"] == prov.task_hashes("bid-burn")
    assert not any("hidden" in e for e in first["tasks"].values())          # no work dir: no hidden data pinned
    assert prov.next_lock(first) == first                                   # nothing changed: the same version
    older = json.loads(json.dumps(first))                                   # bid-burn's tests.json changed since v4
    older["tasks"]["bid-burn"]["tests_json"] = "0" * 64
    older.update(version=4, digest=prov.lock_digest(older["tasks"]))
    assert prov.next_lock(older) == {**first, "version": 5}
    assert prov.next_lock({**first, "digest": "0" * 64})["version"] == 2    # a digest edited by hand: a new version
    work = tmp_path / "work"
    vec = config.task_data("bid-burn", "cl-vectors", work) / "minimal" / "case" / "pre.ssz_snappy"
    vec.parent.mkdir(parents=True)
    vec.write_bytes(b"abc")
    pinned = prov.next_lock(first, work)
    assert pinned["version"] == 2 and all(set(e) == {"tests_json", "task_files", "hidden"} for e in pinned["tasks"].values())
    assert pinned["tasks"]["bid-burn"]["hidden"] == {"files": 1, "manifest": prov.hidden_data("bid-burn", work)["manifest"]}
    assert pinned["tasks"]["access-list-cap"]["hidden"] == {"files": 0, "manifest": EMPTY}
    assert prov.next_lock(pinned) == pinned            # without a work dir the lock keeps the hidden data it pins
    assert prov.next_lock(pinned, work) == pinned      # the same hidden data: the same version
    vec.write_bytes(b"abcd")                           # regenerated on the scoring host: a new version
    again = prov.next_lock(pinned, work)
    assert again["version"] == 3 and again["tasks"]["bid-burn"]["hidden"] != pinned["tasks"]["bid-burn"]["hidden"]


@pytest.mark.strict_mode
def test_rows_record_their_test_set_and_strict_mode_refuses_other_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORK", tmp_path / "work")
    monkeypatch.setattr(prov, "TESTSET_LOCK", tmp_path / "testset.lock.json")
    monkeypatch.setenv(prov.STRICT_ENV, "0")
    task = "bid-burn"
    assert prov.testset(task) == {"version": None, "digest": None, "match": False,
                                  "differs": ["no test-set lock (testset.lock.json)"], "hidden_locked": False}
    prov.require_locked([task])                                   # strict mode off: nothing is checked
    monkeypatch.delenv(prov.STRICT_ENV)                           # unset: strict
    with pytest.raises(RuntimeError, match="refusing to score because there is no test-set lock"):
        prov.require_locked([task])
    vec = config.task_data(task, "cl-vectors") / "minimal" / "case" / "pre.ssz_snappy"
    vec.parent.mkdir(parents=True)
    vec.write_bytes(b"abc")
    lock = prov.next_lock(None)
    prov.TESTSET_LOCK.write_text(prov.dump_lock(lock))
    assert prov.testset(task) == {"version": 1, "digest": lock["digest"], "match": True, "differs": [],
                                  "hidden_locked": False}
    vec.write_bytes(b"abcd")
    assert prov.testset(task)["match"]                            # the lock pins no hidden data: none is compared
    prov.require_locked([task, "access-list-cap"])
    pinned = prov.next_lock(lock, config.WORK)
    prov.TESTSET_LOCK.write_text(prov.dump_lock(pinned))
    assert prov.testset(task) == {"version": 2, "digest": pinned["digest"], "match": True, "differs": [],
                                  "hidden_locked": True}
    prov.require_locked([task, "access-list-cap"])
    vec.write_bytes(b"abcde")                                     # hidden data regenerated after the lock
    assert prov.testset(task)["differs"] == ["hidden data"]
    with pytest.raises(RuntimeError, match=r"refusing to score 1 task\(s\) whose inputs differ from test set 2 "
                                           r"\(testset.lock.json\): bid-burn \(hidden data\)"):
        prov.require_locked(["access-list-cap", task])
    inputs = {**prov.task_inputs(task), "tests_json": "0" * 64}
    assert prov.testset(task, inputs)["differs"] == ["tests.json", "hidden data"]
    with pytest.raises(RuntimeError, match=r"no-such-task \(not in the lock\)"):     # a task renamed since its log
        prov.require_locked(["no-such-task"])


@pytest.mark.strict_mode
def test_a_lock_the_script_did_not_write_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "testset.lock.json"
    monkeypatch.setattr(prov, "TESTSET_LOCK", path)
    lock = prov.next_lock(None)
    lock["tasks"]["bid-burn"]["tests_json"] = "0" * 64           # edited by hand: the digest names other content
    path.write_text(prov.dump_lock(lock))
    with pytest.raises(ValueError, match="digest of testset.lock.json is not its content's"):
        prov.read_lock()
    assert prov.read_lock(verify=False)["tasks"]["bid-burn"]["tests_json"] == "0" * 64
    ts = prov.testset("bid-burn")
    assert ts["version"] is None and not ts["match"] and "is not its content's" in ts["differs"][0]
    monkeypatch.delenv(prov.STRICT_ENV, raising=False)           # strict by default
    with pytest.raises(RuntimeError, match="refusing to score because the digest of testset.lock.json"):
        prov.require_locked(["bid-burn"])
    for bad in ("<<<<<<< HEAD\n", json.dumps({**lock, "version": "1"}), json.dumps({**lock, "version": True}),
                json.dumps({**lock, "version": 0}), json.dumps({"version": 1, "tasks": {}})):
        path.write_text(bad)
        with pytest.raises(ValueError, match="test-set lock"):
            prov.read_lock(verify=False)


def _script(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)


def test_lock_testset_script_writes_the_lock_and_bumps_its_version(task_release, tmp_path):
    lock = tmp_path / "testset.lock.json"
    r = _script("--lock", str(lock))
    first = prov.read_lock(lock)
    assert r.returncode == 0 and first == prov.next_lock(None) and lock.read_text() == prov.dump_lock(first), r.stderr
    assert f"test set 1 (digest {first['digest'][:12]}): {len(all_tasks())} task(s) changed" in r.stdout
    assert json.loads(r.stdout.splitlines()[-1]) == {
        "version": 1, "date": datetime.date.today().isoformat(), "tasks": f"{len(all_tasks())} tasks", "cause": "",
    }
    r = _script("--lock", str(lock))
    assert r.returncode == 0 and "test set 1 unchanged" in r.stdout and prov.read_lock(lock) == first
    work = tmp_path / "work"
    r = _script("--lock", str(lock), "--work", str(work))
    assert r.returncode and "no such directory" in r.stderr
    work.mkdir()
    r = _script("--lock", str(lock), "--work", str(work))
    assert r.returncode and "no task has hidden data" in r.stderr and prov.read_lock(lock) == first
    vec = config.task_data("bid-burn", "cl-vectors", work) / "minimal" / "case" / "pre.ssz_snappy"
    vec.parent.mkdir(parents=True)
    vec.write_bytes(b"abc")
    r = _script("--lock", str(lock), "--work", str(work))
    second = prov.read_lock(lock)
    assert r.returncode == 0 and second == prov.next_lock(first, work) and second["version"] == 2, r.stderr
    assert "test set 1 -> 2" in r.stdout and "  bid-burn: hidden data\n" in r.stdout
    assert f"{len(all_tasks()) - 1} task(s) have no hidden data" in r.stderr
    lock.write_text(lock.read_text().replace(second["tasks"]["bid-burn"]["tests_json"], "0" * 64))
    r = _script("--lock", str(lock))                   # a task entry edited by hand: rewritten as its digest names it
    assert r.returncode == 0 and "rewritten" in r.stdout and lock.read_text() == prov.dump_lock(second)
    lock.write_text(lock.read_text().replace(second["digest"], "0" * 64))
    r = _script("--lock", str(lock))                   # a digest edited by hand (a merge of two locks): a new version
    assert r.returncode == 0 and prov.read_lock(lock) == {**second, "version": 3}
    lock.write_text("<<<<<<< HEAD\n")
    r = _script("--lock", str(lock))
    assert r.returncode and "unreadable test-set lock" in r.stderr and "take either side" in r.stderr


def test_the_provenance_plugin_records_the_rows_test_set(tmp_path, monkeypatch):
    from eip_bench.plugins import protocol as P
    from eip_bench.reporting.headline import row_from_sample
    monkeypatch.setattr(config, "WORK", tmp_path / "work")
    monkeypatch.setattr(prov, "TESTSET_LOCK", tmp_path / "testset.lock.json")
    lock = prov.next_lock(None)
    prov.TESTSET_LOCK.write_text(prov.dump_lock(lock))
    task = "access-list-cap"

    def scored() -> tuple[dict, object]:
        state = SimpleNamespace(store=Store(), metadata={"task": task})
        P.store_set(state, "row", {"task": task, "layers": ["el"], "run": str(tmp_path)})
        s = asyncio.run(P.load_plugins()["provenance"].factory()(state, None))
        return row_from_sample(SimpleNamespace(store=dict(state.store.items()), scores={"provenance": s})), s
    row, s = scored()
    assert row["testset"] == {"version": 1, "digest": lock["digest"], "match": True, "differs": [], "hidden_locked": False}
    assert row["provenance"]["task"]["task_files"] == lock["tasks"][task]["task_files"]
    assert f"test set 1 ({lock['digest'][:12]}): the inputs it pins (it pins no hidden data)" in s.explanation
    other = json.loads(json.dumps(lock))
    other["tasks"][task]["task_files"] = "0" * 64               # a verifier changed since the lock
    other["digest"] = prov.lock_digest(other["tasks"])
    prov.TESTSET_LOCK.write_text(prov.dump_lock(other))
    row, s = scored()
    assert row["testset"]["differs"] == ["task files"] and not row["testset"]["match"]
    assert "other inputs: task files" in s.explanation


@pytest.mark.strict_mode
def test_run_replay_and_rescore_refuse_a_task_off_the_lock_in_strict_mode(tmp_path, monkeypatch):
    """A run or a replay (preflight) and a rescore (the tasks of its log) score nothing in strict mode when one of their
    tasks has other inputs than the lock pins, though the tree is a pushed commit."""
    import inspect_ai
    import inspect_ai.log as ilog

    import eip_bench.__main__ as cli
    from eip_bench.runtime import benchmark
    from eip_bench.runtime import preflight as pf
    lock = prov.next_lock(None)
    lock["tasks"]["bid-burn"]["tests_json"] = "0" * 64           # bid-burn's tests.json is not the locked one
    lock["digest"] = prov.lock_digest(lock["tasks"])
    monkeypatch.setattr(prov, "TESTSET_LOCK", tmp_path / "testset.lock.json")
    prov.TESTSET_LOCK.write_text(prov.dump_lock(lock))
    monkeypatch.delenv(prov.STRICT_ENV, raising=False)           # strict by default
    monkeypatch.setattr(prov, "harness", lambda root=None: {"commit": "a" * 40, "dirty": False, "tree": "f" * 64,
                                                             "tree_commit": "a" * 40})
    monkeypatch.setattr(prov, "remote_branches", lambda root, commit: ["origin/main"])
    with pytest.raises(RuntimeError, match=r"preflight failed \(nothing started\)(.|\n)*bid-burn \(tests.json\)"):
        benchmark._prepare_host(["direct"], None, None, ["access-list-cap", "bid-burn"])
    monkeypatch.setattr(pf, "pin_go", lambda: None)
    monkeypatch.setattr(pf, "pin_docker_host", lambda: None)
    monkeypatch.setattr(cli, "WORK", tmp_path)
    monkeypatch.setenv("TMPDIR", tempfile.gettempdir())          # _rescore sets both: restored after the test
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    log = SimpleNamespace(eval=SimpleNamespace(metadata={"plugins": ["cl"]}),
                          samples=[SimpleNamespace(metadata={"task": t}) for t in ("access-list-cap", "bid-burn")])
    monkeypatch.setattr(ilog, "read_eval_log", lambda p: log)
    monkeypatch.setattr(inspect_ai, "score", lambda *a, **k: pytest.fail("a refused rescore scores nothing"))
    with pytest.raises(RuntimeError, match=r"refusing to score 1 task\(s\) .*: bid-burn \(tests.json\)"):
        cli._rescore([str(tmp_path / "run.eval")])
