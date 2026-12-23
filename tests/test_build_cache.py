"""Build-once artifact cache (eip_bench.workspace.build_cache) and fixture runner readiness (offline)."""
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from eip_bench.workspace import build_cache as bc

# ------------------------------------------------------------------ publish / touch

def _write(text: str):
    def fill(tmp: Path) -> None:
        tmp.write_text(text)
    return fill


def test_publish_builds_once_and_keeps_the_first(tmp_path):
    e = tmp_path / "gated-abc"
    p = bc.publish(e, "evm", _write("one"), note="first")
    assert p == e / "evm" and p.read_text() == "one"
    assert bc.publish(e, "evm", _write("two")).read_text() == "one"      # present: fill not called
    assert (e / "src.txt").read_text() == "first\n" and (e / bc.USED).exists()
    assert sorted(x.name for x in e.iterdir()) == [".lock", ".used", "evm", "src.txt"]   # no temporaries left


def test_publish_failure_leaves_nothing(tmp_path):
    e = tmp_path / "k"

    def fill(tmp: Path) -> None:
        tmp.write_text("partial")
        raise RuntimeError("docker cp failed")
    with pytest.raises(RuntimeError):
        bc.publish(e, "evm", fill)
    assert not (e / "evm").exists() and [x.name for x in e.iterdir()] == [".lock"]


def test_publish_directory_and_incomplete_leftover(tmp_path):
    e = tmp_path / "k"
    (e / "nethtest").mkdir(parents=True)            # an incomplete leftover: no nethtest/nethtest
    ready = lambda p: (p / "nethtest").is_file()    # noqa: E731

    def fill(tmp: Path) -> None:
        tmp.mkdir()
        (tmp / "nethtest").write_text("bin")
    d = bc.publish(e, "nethtest", fill, ready=ready)
    assert (d / "nethtest").read_text() == "bin"


def test_publish_is_serialised_across_processes(tmp_path):
    """Two processes publishing one entry: exactly one fill runs, the other waits on the lock and reuses it."""
    e, log = tmp_path / "k", tmp_path / "fills"
    code = (f"import sys,time; sys.path.insert(0, {str(Path(bc.__file__).parents[2])!r})\n"
            "from pathlib import Path\nfrom eip_bench.workspace import build_cache as bc\n"
            f"def fill(t):\n    open({str(log)!r}, 'a').write('x'); time.sleep(1.5); t.write_text('v')\n"
            f"print(bc.publish(Path({str(e)!r}), 'evm', fill).read_text())\n")
    ps = [subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True) for _ in range(2)]
    outs = [p.communicate(timeout=60)[0].strip() for p in ps]
    assert outs == ["v", "v"] and log.read_text() == "x"


def test_touch_updates_last_used(tmp_path):
    e = tmp_path / "k"
    e.mkdir()
    os.utime(e, (1000, 1000))
    assert bc.last_used(e) == 1000
    bc.touch(e)
    assert bc.last_used(e) > time.time() - 60
    bc.touch(tmp_path / "gone")                     # never raises


# ------------------------------------------------------------------ prune

def _entry(root: Path, name: str, used: float, size: int = 1000) -> Path:
    e = root / name
    e.mkdir(parents=True)
    (e / "evm").write_bytes(b"\0" * size)
    (e / bc.USED).touch()
    os.utime(e / bc.USED, (used, used))
    return e


def test_prune_by_age_spares_recent_entries(tmp_path):
    now = 1_000_000.0
    old = _entry(tmp_path, "old", now - 72 * 3600)
    mid = _entry(tmp_path, "mid", now - 24 * 3600)
    new = _entry(tmp_path, "new", now - 60)
    res = bc.prune([tmp_path], max_age_s=48 * 3600, now=now)
    assert res["evicted"] == [str(old)] and not old.exists() and mid.exists() and new.exists()
    assert not any(p.name.startswith(".evicted-") for p in tmp_path.iterdir())


def test_prune_budget_is_lru_and_never_touches_entries_in_use(tmp_path):
    now = 1_000_000.0
    a = _entry(tmp_path, "a", now - 30 * 3600, 4000)
    b = _entry(tmp_path, "b", now - 20 * 3600, 4000)
    c = _entry(tmp_path, "c", now - 10 * 3600, 4000)
    busy = _entry(tmp_path, "busy", now - 60, 10_000)      # used a minute ago: may be mounted in a container
    res = bc.prune([tmp_path], budget_bytes=15_000, now=now)
    assert res["evicted"] == [str(a), str(b)]              # oldest first, until under budget
    assert c.exists() and busy.exists()
    res = bc.prune([tmp_path], budget_bytes=0, now=now)    # even an impossible budget spares the busy entry
    assert busy.exists() and not c.exists()


def test_prune_skips_an_entry_whose_lock_is_held(tmp_path):
    now = 1_000_000.0
    e = _entry(tmp_path, "k", now - 99 * 3600)
    with open(e / ".lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert bc.prune([tmp_path], max_age_s=3600, now=now)["evicted"] == []
    assert e.exists()
    assert bc.prune([tmp_path], max_age_s=3600, now=now)["evicted"] == [str(e)]


def test_prune_sibling_lock_layout_and_dry_run(tmp_path):
    """reth/bins: <root>/<key>/ with the lock beside it (<root>/<key>.lock)."""
    now = 1_000_000.0
    e = _entry(tmp_path, "reth-k", now - 99 * 3600)
    (tmp_path / "reth-k.lock").touch()
    assert bc.prune([tmp_path], max_age_s=3600, now=now, dry_run=True)["evicted"] == [str(e)] and e.exists()
    bc.prune([tmp_path], max_age_s=3600, now=now)
    assert not e.exists() and not (tmp_path / "reth-k.lock").exists()


def test_prune_cli(tmp_path, monkeypatch, capsys):
    _entry(tmp_path, "k", 1000.0)
    monkeypatch.setattr(bc, "roots", lambda: [tmp_path])
    assert bc.main(["prune", "--max-age-h", "1"]) == 0
    assert "evicted 1 entries" in capsys.readouterr().out and not (tmp_path / "k").exists()
    assert bc.main(["du"]) == 0


# ------------------------------------------------------------------ cached fixture runners


def test_build_evm_reuses_the_published_evm(tmp_path, monkeypatch):
    from eip_bench.scorers import resource
    monkeypatch.setattr(resource, "CACHE", tmp_path)
    (tmp_path / "gated-x").mkdir()
    (tmp_path / "gated-x" / "evm").write_bytes(b"EVM")
    tree = type("ST", (), {"key": "gated-x", "path": property(lambda s: pytest.fail("tree materialised"))})()
    monkeypatch.setattr(resource, "_sh", lambda *a, **k: pytest.fail("evm rebuilt"))
    assert resource.build_evm(tree) == tmp_path / "gated-x" / "evm"
    assert (tmp_path / "gated-x" / bc.USED).exists()


def test_build_nethtest_reuses_cached_directory(tmp_path, monkeypatch):
    from eip_bench.clients import nethermind as N
    monkeypatch.setattr(N, "NETHTEST_CACHE", tmp_path)
    st = type("ST", (), {"key": "gated-nethermind-k"})()
    d = tmp_path / N.nethtest_key(st) / "nethtest"
    d.mkdir(parents=True)
    (d / "nethtest").write_text("bin")
    monkeypatch.setattr(N, "_docker", lambda *a, **k: pytest.fail("nethtest rebuilt"))
    assert N.build_nethtest(st) == d


# ------------------------------------------------------------------ fixture runners wait for the daemon first

def test_wait_container_ready_is_harness_only(monkeypatch, tmp_path):
    from eip_bench.workspace import scored_tree as S
    evm = tmp_path / "evm"
    evm.write_text("x")
    want = S._manifest(evm)
    calls, seen = [], iter(["", "1 . stale", want])      # an incomplete view first, then the host's file

    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, next(seen) + "\n", "")
    monkeypatch.setattr(S.subprocess, "run", run)
    monkeypatch.setattr(S.time, "sleep", lambda s: None)
    assert S.wait_container_ready("img", evm, "/cand/evm") >= 0 and len(calls) == 3
    cmd = calls[0]
    assert cmd[cmd.index("--entrypoint") + 1] == "sh"
    assert f"{evm.resolve()}:/cand/evm:ro" in cmd and "none" in cmd    # the candidate binary is never executed

    monkeypatch.setattr(S.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "0 . x", ""))
    with pytest.raises(S.ScoredTreeError, match="differs inside a container"):
        S.wait_container_ready("img", evm, "/cand/evm", tries=2)

    def stalled(cmd, **kw):
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(S.subprocess, "run", stalled)
    with pytest.raises(S.ScoredTreeError, match="docker daemon"):
        S.wait_container_ready("img", evm, "/cand/evm", timeout=1)
    monkeypatch.setattr(S.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 125, "", "daemon"))
    with pytest.raises(S.ScoredTreeError, match="rc=125"):
        S.wait_container_ready("img", evm, "/cand/evm")


def test_manifest_of_a_directory(tmp_path):
    from eip_bench.workspace import scored_tree as S
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "B").write_text("y")
    (tmp_path / "a").write_text("xx")
    (tmp_path / "link").symlink_to(tmp_path / "a")      # find -type f skips symlinks too
    assert S._manifest(tmp_path) == "1 sub/B\n2 a"


def test_score_direct_waits_for_a_container_before_the_fixtures(monkeypatch, tmp_path):
    from eip_bench import config
    from eip_bench.workspace import scored_tree as S
    order = []
    (tmp_path / "hidden" / "state").mkdir(parents=True)
    (tmp_path / "hidden" / "state" / "a.json").write_text("{}")
    (tmp_path / "fixtures-visible").mkdir()
    monkeypatch.setattr(config, "fixtures_dir", lambda t: tmp_path / "nowhere")    # no host fixtures: the run's copy
    st = type("ST", (), {"run": tmp_path, "task": "t", "key": "k", "dropped": [], "linux_evm": lambda self: tmp_path / "evm"})()
    monkeypatch.setattr(S, "wait_container_ready", lambda image, b, mount: order.append(("ready", image, mount)))
    monkeypatch.setattr(S, "run_hidden", lambda evm, hid, image=None: order.append(("run", image)) or {"hidden_pass": 0})
    S.score_direct(st, image="img")
    assert order == [("ready", "img", "/cand/evm"), ("run", "img")]
