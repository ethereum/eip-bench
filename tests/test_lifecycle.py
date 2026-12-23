"""Scoring lifecycle (issue #15, items 8-12, 15-17): cancellation and deadlines of component workers, the leftover
sweep, infra results never cached, timeouts classified as the harness's, run dirs and checkpoints, shared caches."""
import asyncio
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import make_raising
from inspect_ai.util import Store

import eip_bench.plugins.protocol as P
from eip_bench.errors import HarnessError
from eip_bench.plugins.protocol import is_infra, shared, store_get
from eip_bench.reporting.summary import infra_components, summarize
from eip_bench.runtime import attempt as at
from eip_bench.runtime import lifecycle
from eip_bench.workspace import cache_dir as cachedir


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:   # a zombie (exited, not yet reaped by its parent) is gone for our purposes
        out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return bool(out) and not out.startswith("Z")
    except OSError:
        return True


def _wait_gone(pid: int, s: float = 10) -> bool:
    end = time.time() + s
    while time.time() < end:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


# ---------------------------------------------------------------- item 10: infra results are never cached

def _state():
    return SimpleNamespace(store=Store(), metadata={"task": "access-list-cap"})


@pytest.mark.parametrize("v,infra", [
    ({"ok": False, "infra_error": True, "reason": "docker"}, True),                   # gate infra
    ({"ok": False, "reason": "go test failed"}, False),                               # gate failed: the candidate
    ({"ok": True, "reason": ""}, False),
    ({"direct": [None, 12]}, True),                                                   # direct after a gate infra error
    ({"direct": [None, 12], "direct_gated": {"score": None, "infra_error": True, "error": "x"}}, True),
    ({"direct": [None, None]}, False),                                                # no direct fixtures
    ({"direct": [0, 12]}, False),
    ({"direct": [3, 12], "direct_failed": ["g"], "direct_gated": {"score": 0.25, "passed": 3, "total": 12}}, False),
    ({"fullnode": {"score": None, "infra_error": True, "error": "x"}, "rpc": {"score": None, "infra_error": True}}, True),
    ({"fullnode": {"score": 0.5, "n": 2}, "rpc": None}, False),
])
def test_is_infra(v, infra):
    assert is_infra(v) is infra


def test_shared_does_not_store_infra_but_computes_it_once_per_pass():
    st, calls = _state(), []

    async def fail():
        calls.append(1)
        return {"ok": False, "infra_error": True, "reason": "docker"}
    for _ in range(3):   # three plugins of one scoring pass
        assert asyncio.run(shared(st, "gate", fail))["infra_error"]
    assert len(calls) == 1 and store_get(st, "shared:gate") is None    # never in the store (nor the log)

    # a rescore of the log: a fresh state with that store retries the step
    st2 = SimpleNamespace(store=st.store, metadata=st.metadata)

    async def ok():
        calls.append(2)
        return {"ok": True, "reason": ""}
    assert asyncio.run(shared(st2, "gate", ok)) == {"ok": True, "reason": ""}
    assert store_get(st2, "shared:gate") == {"ok": True, "reason": ""}
    assert asyncio.run(shared(st2, "gate", fail)) == {"ok": True, "reason": ""} and calls == [1, 2]   # cached as before


# ---------------------------------------------------------------- item 12: a direct infra error is not a 0

def test_direct_infra_row_is_excluded_from_the_summary():
    totals = {"a": {"direct": 4, "hive": 2}, "b": {"direct": 4, "hive": 2}}
    ok = {"task": "a", "direct": [4, 4], "hive": {"score": 1.0, "passed": 2, "total": 2}}
    bad = {"task": "b", "direct": [None, 4], "hive": {"score": None, "skipped": "direct infra error"},
           "direct_gated": {"score": None, "infra_error": True, "error": "evm build"}}
    assert infra_components(bad) == ["direct"] and infra_components(ok) == []
    assert infra_components({"task": "c", "direct": [None, None]}) == []
    s = summarize([ok, bad], totals)
    assert s["infra_errors"] == ["b"] and s["tests_total"] == 6 and s["solved"] == 1
    # a row the headline already marked (infra_components) is excluded too
    s = summarize([ok, {**ok, "task": "b", "infra_components": ["pair"]}], totals)
    assert s["infra_errors"] == ["b"]


# ---------------------------------------------------------------- items 8, 9: process groups, cancellation, deadlines

FAKE_WORKER = r"""#!/bin/sh
# stands in for `python -m eip_bench.plugins.worker NAME RUN TASK OUT KW`: a child in the worker's group, a "driver"
# in its own session (registered for the sweep), then it waits; on SIGTERM it notes it and exits
d=$(dirname "$6")
sleep 300 & echo $! > "$d/child.pid"
python3 -c 'import os, time; os.setsid(); time.sleep(300)' & echo $! > "$d/driver.pid"
echo "{\"kind\": \"pgid\", \"value\": $(cat "$d/driver.pid")}" >> "$EIPBENCH_SWEEP_FILE"
echo "$EIPBENCH_COMPONENT_ID" > "$d/cid"
echo '{"tag": "eipbench/cand-geth:abc", "id": "sha256:1", "repo_digests": []}' >> "$EIPBENCH_IMAGES_FILE"
trap 'echo term > "$d/termed"; exit 143' TERM
if [ "$MODE" = "done" ]; then echo '{"score": 1.0, "n": 1}' > "$6"; exit 0; fi
while :; do sleep 0.1; done
"""


def _fake_worker(monkeypatch, tmp_path, mode="hang"):
    w = tmp_path / "fake-worker"
    w.write_text(FAKE_WORKER)
    w.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(w))
    monkeypatch.setenv("MODE", mode)
    monkeypatch.setattr(P, "WORK", tmp_path / "work")
    import eip_bench.config as cfg
    monkeypatch.setattr(cfg, "WORK", tmp_path / "work")
    monkeypatch.setattr(P, "GRACE_S", 2)
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    return run, tmp_path / "work" / "logs" / "plugins" / "run"


def _pids(logs: Path) -> tuple[int, int]:
    return int((logs / "child.pid").read_text()), int((logs / "driver.pid").read_text())


def _wait_file(f: Path, s: float = 10) -> None:
    end = time.time() + s
    while not f.exists() and time.time() < end:
        time.sleep(0.05)


def test_component_deadline_kills_the_group_sweeps_and_records_infra(monkeypatch, tmp_path):
    run, logs = _fake_worker(monkeypatch, tmp_path)
    t0 = time.time()
    r = asyncio.run(P.run_component("hive", run, "access-list-cap", deadline_s=1.5))
    assert r["score"] is None and r["infra_error"] and "deadline" in r["error"]
    assert time.time() - t0 < 15
    child, driver = _pids(logs)
    assert (logs / "termed").exists()                       # SIGTERM first: the worker's own cleanup runs
    assert _wait_gone(child) and _wait_gone(driver)          # its group, and the driver of its own session (sweep)
    assert (logs / "cid").read_text().strip().startswith("hive-")


def test_cancelled_component_stops_its_group_before_the_slot_is_released(monkeypatch, tmp_path):
    run, logs = _fake_worker(monkeypatch, tmp_path)

    async def main():
        t = asyncio.create_task(P.run_component("cl", run, "access-list-cap"))
        await asyncio.to_thread(_wait_file, logs / "cid")
        await asyncio.sleep(0.3)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    asyncio.run(main())
    child, driver = _pids(logs)
    assert (logs / "termed").exists() and _wait_gone(child) and _wait_gone(driver)


def test_normal_exit_returns_the_result_and_sweeps(monkeypatch, tmp_path):
    run, logs = _fake_worker(monkeypatch, tmp_path, mode="done")
    st = _state()
    r = asyncio.run(P.run_component("resource", run, "access-list-cap", state=st))
    assert r == {"score": 1.0, "n": 1}
    child, driver = _pids(logs)
    assert _wait_gone(child) and _wait_gone(driver)   # left running by the worker: killed with its session / swept
    # the images the worker recorded (lifecycle.image_used) are the sample's scoring pass's: its provenance lists them
    assert P.pass_images(st) == {"eipbench/cand-geth:abc": {"id": "sha256:1", "repo_digests": []}}
    assert [f.suffix for f in logs.glob("resource-*.images")] == [".images"]


# ---------------------------------------------------------------- L5 (#363): the images a component used

def test_image_used_records_each_image_once_with_its_id(monkeypatch, tmp_path):
    from eip_bench.runtime import provenance
    f = tmp_path / "c.images"
    asked = []

    def docker(*a):
        asked.append(a[2])
        if a[2] == "gone:1":
            return subprocess.CompletedProcess(["docker", *a], 1, "[]", "Error: No such image: gone:1")
        return subprocess.CompletedProcess(["docker", *a], 0, json.dumps([{"Id": "sha256:a", "RepoDigests": []}]), "")
    monkeypatch.setattr(provenance, "_docker", docker)
    monkeypatch.delenv(lifecycle.ENV_IMAGES, raising=False)
    lifecycle.image_used("a:1")                           # outside a component: nothing to record, nothing asked
    assert asked == [] and not f.exists()
    monkeypatch.setenv(lifecycle.ENV_IMAGES, str(f))
    for _ in range(2):
        lifecycle.image_used("a:1")
    for _ in range(lifecycle._IMAGES_TRIES + 2):          # a failed inspection is tried again, a bounded number of times
        lifecycle.image_used("gone:1")
    assert asked == ["a:1"] + ["gone:1"] * lifecycle._IMAGES_TRIES
    with open(f, "a") as fh:                              # a later error never replaces an id
        fh.write(json.dumps({"tag": "a:1", "error": "later"}) + "\n" + "not json\n" + "3\n")
    assert lifecycle.read_images(f) == {"a:1": {"id": "sha256:a", "repo_digests": []},
                                        "gone:1": {"error": "Error: No such image: gone:1"}}
    assert lifecycle.read_images(tmp_path / "missing.images") == {}
    monkeypatch.setattr(provenance, "image", make_raising(RuntimeError("boom")))
    lifecycle.image_used("b:1")                           # never raises: provenance never stops a component
    assert lifecycle.read_images(f)["b:1"] == {"error": "RuntimeError: boom"}


def test_shared_keeps_the_images_of_its_step_for_the_passes_that_reuse_it():
    st, calls = _state(), []
    img = {"eipbench/cand-geth:abc": {"id": "sha256:1", "repo_digests": []}}

    async def step():
        calls.append(1)
        P.note_images(st, img)                            # what run_component notes for the step's component
        return {"ok": True, "reason": ""}
    asyncio.run(shared(st, "gate", step))
    assert P.pass_images(st) == img and store_get(st, "shared:gate:images") == img
    st2 = SimpleNamespace(store=st.store, metadata=st.metadata)   # a rescore of the log: a new pass, the same store
    assert P.pass_images(st2) == {}
    assert asyncio.run(shared(st2, "gate", step)) == {"ok": True, "reason": ""} and calls == [1]
    assert P.pass_images(st2) == img                      # reused: its images are this pass's too


def test_deadline_defaults_are_generous_and_overridable(monkeypatch):
    assert P.component_deadline("pair") >= 3 * 3600 and P.component_deadline("hive") >= 3 * 3600
    assert P.component_deadline("something-new") == P.DEFAULT_DEADLINE_S
    monkeypatch.setenv("EIPBENCH_DEADLINE_PAIR", "42")
    assert P.component_deadline("pair") == 42


def test_sigterm_becomes_systemexit_so_cleanup_runs(tmp_path):
    flag = tmp_path / "cleaned"
    code = textwrap.dedent(f"""
        import time
        from eip_bench.runtime.lifecycle import exit_on_sigterm
        exit_on_sigterm()
        try:
            print("ready", flush=True)   # inside the try: the SIGTERM sent on "ready" must land where finally runs
            time.sleep(60)
        finally:
            open({str(flag)!r}, "w").write("1")
    """)
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "ready"
    p.send_signal(signal.SIGTERM)
    assert p.wait(10) == 143 and flag.exists()


def test_run_group_timeout_kills_the_whole_group(tmp_path):
    pidf = tmp_path / "gc"
    with pytest.raises(subprocess.TimeoutExpired):
        lifecycle.run_group(["sh", "-c", f"sleep 300 & echo $! > {pidf}; wait"], timeout=1, grace=1)
    assert _wait_gone(int(pidf.read_text()))


def test_sweep_removes_labelled_and_registered_docker_objects(monkeypatch, tmp_path):
    f = tmp_path / "x.sweep"
    monkeypatch.setenv(lifecycle.ENV_SWEEP, str(f))
    monkeypatch.setenv(lifecycle.ENV_ID, "cid1")
    assert lifecycle.docker_labels() == ["--label", "eipbench.component=cid1"]
    lifecycle.register("name_filter", "hive-client-go-ethereum_att-1")
    lifecycle.register("image", "hive/clients/go-ethereum_att-1:latest")
    lifecycle.register("container", "hive-proxy-1")
    calls = []

    def docker(*a, timeout=None):
        calls.append(a)
        if a[:2] == ("ps", "-aq") and "label=eipbench.component=cid1" in a:
            return "c1\n"
        if a[:2] == ("ps", "-aq"):
            return "hc1\n"
        if a[:2] == ("network", "ls"):
            return "n1\n"
        if a[:2] == ("image", "inspect"):
            return "sha256:x\n"
        return ""
    monkeypatch.setattr(lifecycle, "_docker", docker)
    gone = lifecycle.sweep("cid1", f)
    assert ("rm", "-f", "hive-proxy-1", "hc1", "c1") in calls and ("network", "rm", "n1") in calls
    assert ("rmi", "-f", "hive/clients/go-ethereum_att-1:latest") in calls and len(gone) == 5


def test_sweep_without_docker_use_never_calls_docker(monkeypatch, tmp_path):
    monkeypatch.setattr(lifecycle, "_docker", lambda *a, **k: pytest.fail("docker called"))
    assert lifecycle.sweep("cid", tmp_path / "missing.sweep") == []


def test_labels_reach_the_scoring_containers(monkeypatch, tmp_path):
    monkeypatch.setenv(lifecycle.ENV_ID, "cid9")
    monkeypatch.delenv(lifecycle.ENV_SWEEP, raising=False)
    from eip_bench.fullnode import node
    monkeypatch.setenv("EIPBENCH_FULLNODE_RUN", "r1")
    assert node.docker_labels() == ["--label", "eipbench.fullnode=1", "--label", "eipbench.fullnode.run=r1",
                                    "--label", "eipbench.component=cid9"]
    from eip_bench.scorers import container as box
    seen = []

    async def run(*a, **k):
        seen.append(a)
        return box.Result(0, "", "")
    monkeypatch.setattr(box, "_run", run)

    async def main():
        async with box.Box():
            pass
    asyncio.run(main())
    assert "eipbench.component=cid9" in seen[0]


def test_fullnode_driver_timeout_removes_its_nodes(monkeypatch, tmp_path):
    from eip_bench.scorers import fullnode as fn
    monkeypatch.setattr(fn, "eels_src", lambda b: tmp_path)

    def hang(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 1)
    monkeypatch.setattr(fn.lifecycle, "run_group", hang)
    removed = []
    monkeypatch.setattr(fn, "remove_nodes", removed.append)
    with pytest.raises(HarnessError, match="exceeded"):
        fn.run_driver("img", "access-list-cap", ["a"], "br", 1)
    assert len(removed) == 1 and len(removed[0]) == 12


# ---------------------------------------------------------------- item 9: bounded docker calls

def test_devnet_docker_call_timeout_is_infra(monkeypatch):
    from eip_bench.devnet import cluster as dv

    def slow(*a, **k):
        raise subprocess.TimeoutExpired(a, 1)
    monkeypatch.setattr(dv.subprocess, "run", slow)
    with pytest.raises(dv.DevnetInfraError, match="timed out"):
        dv.sh("docker", "ps")
    assert dv.sh("docker", "rm", "-f", "x", check=False).returncode == 124    # cleanup paths go on
    assert dv.sh.__kwdefaults__["timeout"] == dv.SH_TIMEOUT    # every docker call of the devnet is bounded


def test_flock_wait_is_bounded(tmp_path):
    import fcntl
    f1, f2 = open(tmp_path / "l", "w"), open(tmp_path / "l", "w")
    fcntl.flock(f1, fcntl.LOCK_EX)
    with pytest.raises(TimeoutError):
        lifecycle.flock_wait(f2, 0.3, poll=0.05)
    f1.close()
    lifecycle.flock_wait(f2, 1, poll=0.05)


# ---------------------------------------------------------------- item 11: timeouts & build failure classification

def test_evm_build_failure_classification(monkeypatch, tmp_path):
    from eip_bench.devnet.image_build import CandidateBuildError
    from eip_bench.scorers import resource as rs
    monkeypatch.setattr(rs, "CACHE", tmp_path / "cache")
    # OOM / killed compiler -> HarnessError (infra)
    tree = SimpleNamespace(key="gated-abc", path=tmp_path)
    monkeypatch.setattr(rs, "_sh", lambda cmd, timeout=None: subprocess.CompletedProcess(cmd, 2, "", "compile: signal: killed"))
    with pytest.raises(HarnessError, match="was cut"):
        rs.build_evm(tree)

    # Candidate Go compile error -> CandidateBuildError (score 0)
    monkeypatch.setattr(rs, "_sh", lambda cmd, timeout=None: subprocess.CompletedProcess(
        cmd, 1, "", "core/vm/x.go:12:2: undefined: foo"))
    with pytest.raises(CandidateBuildError, match="undefined: foo"):
        rs.build_evm(SimpleNamespace(key="gated-comp", path=tmp_path))

    # Build timeout -> HarnessError (infra)
    def slow(cmd, timeout=None):
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd, 1)
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(rs, "_sh", slow)
    with pytest.raises(HarnessError, match="exceeded"):
        rs.build_evm(SimpleNamespace(key="gated-def", path=tmp_path))


def test_oom_killed_image_build_is_infra():
    from eip_bench.devnet.image_build import DOCKER_INFRA_RE
    assert DOCKER_INFRA_RE.search("/usr/local/go/pkg/tool/linux_arm64/compile: signal: killed")
    assert not DOCKER_INFRA_RE.search("core/vm/x.go:12:2: undefined: foo")


def test_fullnode_image_build_failure_classification(monkeypatch, tmp_path):
    from eip_bench.devnet import image_build as build
    from eip_bench.scorers import fullnode as fn
    monkeypatch.setattr(fn, "fullnode_cases", lambda eip: (["a"], "br"))

    def compile_fail(kind, src):
        raise build.CandidateBuildError("build of x failed: compile: exit status 1")
    monkeypatch.setattr(build, "ensure_image", compile_fail)
    with pytest.raises(build.CandidateBuildError):
        fn.score_fullnode(tmp_path, "access-list-cap")

    def infra_fail(kind, src):
        raise HarnessError("build of x failed: docker daemon EOF")
    monkeypatch.setattr(build, "ensure_image", infra_fail)
    with pytest.raises(HarnessError, match="docker daemon EOF"):
        fn.score_fullnode(tmp_path, "access-list-cap")


# ---------------------------------------------------------------- item 15: run dirs, checkpoints, API failures

def test_new_run_dir_is_created_unique_and_named(monkeypatch, tmp_path):
    monkeypatch.setattr(at, "WORK", tmp_path)
    monkeypatch.setattr(at.time, "time", lambda: 1000)
    a = at.new_run_dir("access-list-cap", "claude", "1", "claude-haiku-5-5", "run 3/x")
    b = at.new_run_dir("access-list-cap", "claude", "1", "claude-haiku-5-5", "run 3/x")
    assert a.is_dir() and b.is_dir() and a != b
    assert a.name == "access-list-cap-claude-claude-haiku-5-5-run-3-x-split1-1000" and b.name.endswith("-1001")
    assert at.new_run_dir("access-list-cap", "codex", "1").name == "access-list-cap-codex-split1-1000"


def test_workspace_refuses_a_non_empty_run_dir(tmp_path):
    (tmp_path / "x").write_text("planted")
    with pytest.raises(HarnessError, match="not empty"):
        at._workspace("access-list-cap", tmp_path, False)


def test_checkpoint_updates_from_two_processes_are_merged(tmp_path):
    f = tmp_path / "q.state.json"
    a, b = at.State(f), at.State(f)          # e.g. a restarted run next to one still finishing
    a.update(lambda d: d["done"].__setitem__("t1", "/r1"))
    b.update(lambda d: d["done"].__setitem__("t2", "/r2"))
    a.update(lambda d: d["abandoned"].append({"task": "t3", "run": "/r3", "reason": "infra: x"}))
    d = json.loads(f.read_text())
    assert d["done"] == {"t1": "/r1", "t2": "/r2"} and len(d["abandoned"]) == 1
    assert at.State(f).refresh()["done"]["t2"] == "/r2" and a.refresh()["done"]["t2"] == "/r2"


def test_cancelled_attempt_stops_its_group_and_removes_the_agent_container(monkeypatch, tmp_path):
    monkeypatch.setattr(at, "WORK", tmp_path / "work")
    monkeypatch.setattr(at, "ATTEMPT_GRACE_S", 1)
    removed, pidf = [], tmp_path / "gc"
    monkeypatch.setattr(at.agent_sandbox, "remove_run", removed.append)
    real = asyncio.create_subprocess_exec

    async def fake_exec(*args, **kw):
        assert kw.get("start_new_session") is True
        return await real("sh", "-c", f"sleep 300 & echo $! > {pidf}; wait", start_new_session=True)
    monkeypatch.setattr(at.asyncio, "create_subprocess_exec", fake_exec)

    async def main():
        t = asyncio.create_task(at.run_attempt("access-list-cap", harness="claude", model="m", sandbox="docker"))
        await asyncio.to_thread(_wait_file, pidf)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    asyncio.run(main())
    assert _wait_gone(int(pidf.read_text())) and len(removed) == 1 and removed[0].startswith("access-list-cap-claude-m-")


# ---------------------------------------------------------------- item 16: shared caches

def test_build_once_never_replaces_a_complete_dir(tmp_path):
    d = tmp_path / "c"
    built = []

    def build(t):
        built.append(t)
        (t / "ok").write_text(str(len(built)))
    complete = lambda x: (x / "ok").is_file()   # noqa: E731
    assert cachedir.build_once(d, complete, build) == d and (d / "ok").read_text() == "1"
    assert cachedir.build_once(d, complete, build) == d and len(built) == 1
    shutil_leftover = tmp_path / "e"
    shutil_leftover.mkdir()                          # an incomplete leftover of a crashed builder: replaced
    (shutil_leftover / "partial").write_text("x")
    cachedir.build_once(shutil_leftover, complete, build)
    assert (shutil_leftover / "ok").is_file() and not (shutil_leftover / "partial").exists()

    def boom(t):
        (t / "half").write_text("x")
        raise HarnessError("archive failed")
    with pytest.raises(HarnessError):
        cachedir.build_once(tmp_path / "f", complete, boom)
    assert not (tmp_path / "f").exists() and not [p for p in tmp_path.iterdir() if p.name.startswith(".f.tmp")]


def test_engine_proxy_binary_is_keyed_by_source_content(monkeypatch, tmp_path):
    from eip_bench.devnet import cluster as dv
    monkeypatch.setattr(dv, "CACHE", tmp_path / "cache")
    src = tmp_path / "src"
    src.mkdir()
    (src / "main.go").write_text("package main // v1\n")
    (src / "go.mod").write_text("module x\n")
    builds = []

    def go_build(cmd, **kw):
        builds.append(cmd)
        Path(cmd[cmd.index("-o") + 1]).write_text("bin")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(dv.subprocess, "run", go_build)
    b1 = dv.engine_proxy_binary("arm64", src)
    assert dv.engine_proxy_binary("arm64", src) == b1 and len(builds) == 1
    (src / "main.go").write_text("package main // v2\n")   # another worktree's sources: another binary, b1 untouched
    b2 = dv.engine_proxy_binary("arm64", src)
    assert b2 != b1 and b1.is_file() and len(builds) == 2


def test_consume_volumes_are_keyed_by_the_specs_pin(monkeypatch, tmp_path):
    from eip_bench.hive import runner as R
    monkeypatch.setattr(R, "WORK", tmp_path)
    monkeypatch.setattr(R, "SPECS_PIN", "0123456789abcdef")
    monkeypatch.setattr(R, "_VOL_BASE", ("eipbench-consume-s-br", "eipbench-consume-venv-br"))
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "0123456789abcdef\n", "")
    monkeypatch.setattr(R, "_run", run)
    R.ensure_consume_env()
    assert (R.VOL_S, R.VOL_VENV) == ("eipbench-consume-s-br-0123456789ab", "eipbench-consume-venv-br-0123456789ab")
    assert len(seen) == 1 and "eipbench-consume-s-br-0123456789ab:/s" in seen[0]    # probe only: pin matches


def test_consume_env_probe_checks_the_venv_and_rebuilds_labelled_volumes(monkeypatch, tmp_path):
    # a host prune (docker volume prune -a) removed the venv volume while /s kept its pin: rebuild, never trust /s alone
    from eip_bench.hive import runner as R
    monkeypatch.setattr(R, "WORK", tmp_path)
    monkeypatch.setattr(R, "SPECS_PIN", "0123456789abcdef")
    monkeypatch.setattr(R, "_VOL_BASE", ("eipbench-consume-s-br", "eipbench-consume-venv-br"))
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        if "test -x /venv/bin/consume" in cmd[-1]:   # the probe: pin printed, venv missing
            return subprocess.CompletedProcess(cmd, 1, "0123456789abcdef\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(R, "_run", run)
    R.ensure_consume_env()
    vols = ("eipbench-consume-s-br-0123456789ab", "eipbench-consume-venv-br-0123456789ab")
    assert f"{vols[0]}:/s" in seen[0] and f"{vols[1]}:/venv" in seen[0]
    creates = [c for c in seen if c[:3] == ["docker", "volume", "create"]]
    assert [c[-1] for c in creates] == list(vols) and all(R.VOL_LABEL in c for c in creates)
    assert "uv sync" in seen[-1][-1]                                   # rebuilt


def test_consume_reruns_once_after_the_venv_volume_vanished(monkeypatch, tmp_path):
    from eip_bench.hive import runner as R
    ensured, runs = [], []
    monkeypatch.setattr(R, "ensure_consume_env", lambda: ensured.append(1))
    monkeypatch.setattr(R.time, "sleep", lambda s: None)

    def run(cmd, **kw):
        runs.append(cmd)
        out = (R.NO_VENV_MARK + "\n", 127) if len(runs) == 1 else ("1 passed\n", 0)
        return subprocess.CompletedProcess(cmd, out[1], out[0], "")
    monkeypatch.setattr(R, "_run", run)
    c = R.CandidateClient("t", "img", 1234, tmp_path / "st", tmp_path / "res")
    (tmp_path / "res").mkdir()
    r = R.run_consume(c, "rlp", tmp_path, test_timeout=60)
    assert len(runs) == 2 and len(ensured) == 2 and r.rc == 0 and r.extra["tail"] == "1 passed\n"
