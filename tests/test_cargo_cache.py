"""Cargo build slot concurrency and Lighthouse warmed scoring image cache (eip_bench.scorers.cargo_cache)."""
import asyncio
import contextlib
import hashlib
import os
import subprocess

import pytest

import eip_bench.clients.lighthouse as LH
import eip_bench.clients.lighthouse_spectest as LHCL
import eip_bench.clients.reth as R
import eip_bench.config as cfg
import eip_bench.scorers.cargo_cache as GC
from eip_bench.devnet import image_build as PB
from eip_bench.errors import HarnessError

# ------------------------------------------------------------------ reth


def test_cargo_slots(monkeypatch):
    monkeypatch.setenv("EIPBENCH_RETH_CARGO_SLOTS", "1")
    assert R.cargo_slots() == 1
    monkeypatch.delenv("EIPBENCH_RETH_CARGO_SLOTS")
    for (ncpu, mem), want in {(12, 86.0): 1, (28, 128.0): 2, (34, 200.0): 3, (64, 40.0): 2, (64, 30.0): 1, (8, 8.0): 1}.items():
        monkeypatch.setattr(R, "_docker_resources", lambda image=None, ncpu=ncpu, mem=mem: (ncpu, mem))
        assert R.cargo_slots() == want, (ncpu, mem)


def test_cargo_slot_lock_files(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "CARGO_LOCK", tmp_path / "reth-cargo.lock")
    monkeypatch.setenv("EIPBENCH_RETH_CARGO_SLOTS", "2")
    with R._CargoSlot() as a, R._CargoSlot() as b:
        assert {a.f.name, b.f.name} == {str(tmp_path / "reth-cargo.lock"), str(tmp_path / "reth-cargo.lock.1")}


# ------------------------------------------------------------------ lighthouse


def test_lighthouse_warmed_commands_are_the_steps_commands():
    """The warm-up runs exactly the strings the scoring steps run: the two ef_tests builds and the devnet build."""
    assert LH.DEVNET_BUILD == "CARGO_NET_OFFLINE=true cargo build --release --locked -j 8 -p lighthouse --features spec-minimal"
    assert LHCL.ef_build("ef_tests,spec-minimal") == (
        "CARGO_NET_OFFLINE=true cargo test --release --locked -j 8 -p "
        "ef_tests --features ef_tests,spec-minimal --test tests --no-run"
    )
    assert GC.lighthouse_warm_commands() == [
        LHCL.ef_build("ef_tests,spec-minimal"),
        LHCL.ef_build("ef_tests,spec-minimal,fake_crypto"),
        LH.DEVNET_BUILD,
    ]


def test_lighthouse_image_only_when_on(monkeypatch):
    monkeypatch.setattr(GC, "lighthouse_warm_key", lambda: "k")
    monkeypatch.setattr(GC, "_image_id", lambda image: "sha256:x")
    monkeypatch.delenv("EIPBENCH_WARM_CACHE", raising=False)
    assert GC.lighthouse_image() == f"{GC.LH_WARM_REPO}:k"                 # default: on
    monkeypatch.setenv("EIPBENCH_WARM_CACHE", "on")
    assert GC.lighthouse_image() == f"{GC.LH_WARM_REPO}:k"
    monkeypatch.setenv("EIPBENCH_WARM_CACHE", "off")
    assert GC.lighthouse_image() == LH.IMAGE
    monkeypatch.setenv("EIPBENCH_WARM_CACHE", "on")
    monkeypatch.setattr(GC, "_image_id", lambda image: None)      # not built on this host: the scoring image
    assert GC.lighthouse_image() == LH.IMAGE


def test_lighthouse_warm_key_follows_image_and_overlay(monkeypatch, tmp_path):
    ov = tmp_path / "overlay.patch"
    ov.write_text("a")
    monkeypatch.setattr(LH, "OVERLAY", ov)
    monkeypatch.setattr(GC, "_image_id", lambda image: "sha256:one")
    k1 = GC.lighthouse_warm_key()
    assert k1 == GC.lighthouse_warm_key() and len(k1) == 16
    ov.write_text("b")                                             # the cl scorer's runner overlay changed
    k2 = GC.lighthouse_warm_key()
    monkeypatch.setattr(GC, "_image_id", lambda image: "sha256:two")    # the scoring image was rebuilt
    assert len({k1, k2, GC.lighthouse_warm_key()}) == 3
    monkeypatch.setattr(GC, "_image_id", lambda image: None)
    assert GC.lighthouse_warm_key() is None


def test_whole_seconds_keeps_the_second(tmp_path):
    """The warm-up's mtime normalisation: every file and directory keeps its second, loses the nanoseconds (what
    `docker commit` keeps of an mtime), so cargo's records match in every container of the committed image."""
    (tmp_path / "d").mkdir()
    f = tmp_path / "d" / "genesis.ssz"
    f.write_text("x")
    os.utime(f, ns=(1_794_773_813_671_788_123, 1_794_773_813_671_788_123))
    os.utime(tmp_path / "d", ns=(1_794_000_000_500_000_000, 1_794_000_000_500_000_000))
    subprocess.run(["bash", "-c", GC.WHOLE_SECONDS.replace("/lighthouse", str(tmp_path))], check=True)
    assert f.stat().st_mtime_ns == 1_794_773_813_000_000_000
    assert (tmp_path / "d").stat().st_mtime_ns == 1_794_000_000_000_000_000


def test_build_lighthouse_warm_image_rounds_and_check(monkeypatch, tmp_path):
    """Rounds of the warmed commands until one compiles nothing (whole-second mtimes before each round), then a commit
    that keeps the scoring image's entrypoint; a fresh container that still compiles fails the build and removes it."""
    from eip_bench.clients import source
    runs, docker = [], []
    n_cmds = len(GC.lighthouse_warm_commands())
    compiled = iter([3, 1] + [0] * (n_cmds - 2) + [1] + [0] * (n_cmds - 1) + [0] * n_cmds + [0] * 200)

    def dx(name, script, timeout):
        runs.append(script)
        if script.startswith(f"cd {LH.WORKDIR} && "):
            return "   Compiling store v0.2.0 (/lighthouse/beacon_node/store)\n" * next(compiled)
        return ""

    def run(args, **k):
        docker.append(args)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(GC, "_dx", dx)
    monkeypatch.setattr(GC, "_lh_container", lambda image, mounts, cpus, memory="48g": "c")
    monkeypatch.setattr(GC.subprocess, "run", run)
    monkeypatch.setattr(GC, "lighthouse_warm_key", lambda: "k")
    monkeypatch.setattr(GC, "_image_id", lambda image: None)
    monkeypatch.setattr(LH, "ef_tree", lambda repo: contextlib.nullcontext(tmp_path))
    monkeypatch.setattr(source, "export_repo", lambda repo, patches: tmp_path)
    monkeypatch.setattr(GC, "lighthouse_warm_check", lambda tag, tree, base: {c: [] for c in GC.lighthouse_warm_commands()})
    assert GC.build_lighthouse_warm_image() == f"{GC.LH_WARM_REPO}:k"
    rounds = [i for i, s in enumerate(runs) if s == GC.WHOLE_SECONDS]
    assert len(rounds) == 3 and runs[0].startswith("set -e; ") and "rsync -rc" in runs[0]   # sync, then 3 rounds
    assert all(runs[i + 1:i + 1 + n_cmds] == [f"cd {LH.WORKDIR} && {c} 2>&1" for c in GC.lighthouse_warm_commands()]
               for i in rounds)
    commit = [a for a in docker if a[:2] == ["docker", "commit"]][0]
    assert 'ENTRYPOINT ["/usr/bin/env"]' in commit and 'CMD ["bash"]' in commit and commit[-1] == f"{GC.LH_WARM_REPO}:k"
    # a fresh container of the committed image still recompiles: the image is removed and the build fails
    docker.clear()
    monkeypatch.setattr(GC, "lighthouse_warm_check", lambda tag, tree, base: {LH.DEVNET_BUILD: ["lighthouse"]})
    with pytest.raises(SystemExit, match="still recompiles"):
        GC.build_lighthouse_warm_image()
    assert ["docker", "rmi", f"{GC.LH_WARM_REPO}:k"] in docker
    # the check itself fails: the unverified image is removed too
    docker.clear()

    def broken_check(tag, tree, base):
        raise SystemExit("cannot start a container")
    monkeypatch.setattr(GC, "lighthouse_warm_check", broken_check)
    with pytest.raises(SystemExit, match="cannot start"):
        GC.build_lighthouse_warm_image()
    assert ["docker", "rmi", f"{GC.LH_WARM_REPO}:k"] in docker
    # never converges: fails without committing
    docker.clear()
    compiled = iter([1] * 100)
    with pytest.raises(SystemExit, match="still recompiles after"):
        GC.build_lighthouse_warm_image()
    assert not [a for a in docker if a[:2] == ["docker", "commit"]]


def test_lighthouse_cargo_slots(monkeypatch):
    monkeypatch.setenv("EIPBENCH_LIGHTHOUSE_CARGO_SLOTS", "0")
    assert LH.cargo_slots() == 0
    monkeypatch.setenv("EIPBENCH_LIGHTHOUSE_CARGO_SLOTS", "3")
    assert LH.cargo_slots() == 3
    monkeypatch.delenv("EIPBENCH_LIGHTHOUSE_CARGO_SLOTS")
    for (ncpu, mem), want in {(12, 86.0): 1, (28, 128.0): 2, (34, 200.0): 3, (64, 40.0): 2, (64, 30.0): 1,
                              (8, 8.0): 1}.items():
        monkeypatch.setattr(GC, "docker_resources", lambda image=None, ncpu=ncpu, mem=mem: (ncpu, mem))
        assert LH.cargo_slots() == want, (ncpu, mem)


def test_lighthouse_cargo_slot_lock_files(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "WORK", tmp_path)
    monkeypatch.setenv("EIPBENCH_LIGHTHOUSE_CARGO_SLOTS", "2")
    with LH.CargoSlot() as a, LH.CargoSlot() as b:
        assert {a.f.name, b.f.name} == {str(tmp_path / "locks" / f"lighthouse-cargo.lock.{k}") for k in (0, 1)}
        monkeypatch.setattr(LH, "SLOT_WAIT", 0)
        with pytest.raises(HarnessError, match="Lighthouse cargo slot"):
            with LH.CargoSlot():
                pass

        async def third():
            async with LH.CargoSlot():
                pass
        with pytest.raises(HarnessError, match="Lighthouse cargo slot"):
            asyncio.run(third())
    with LH.CargoSlot() as c:
        assert c.f is not None and c.waited < 1
    monkeypatch.setenv("EIPBENCH_LIGHTHOUSE_CARGO_SLOTS", "0")
    with LH.CargoSlot() as d:
        assert d.f is None


def test_devnet_image_key_unchanged_in_the_scoring_image(monkeypatch, tmp_path):
    """A devnet image built in the scoring image keeps its old tag; one built in the warmed image is keyed apart."""
    monkeypatch.setattr(cfg, "WORK", tmp_path)
    monkeypatch.setattr(PB, "tree_hash", lambda tree: "t")
    monkeypatch.setattr(PB, "image_exists", lambda tag: True)
    monkeypatch.setattr(LH, "scoring_image", lambda: LH.IMAGE)
    old = "eipbench/cand-lighthouse:" + hashlib.sha256(("t" + LH.IMAGE + "spec-minimal").encode()).hexdigest()[:16]
    assert LH.devnet_image(tmp_path)[0] == old
    monkeypatch.setattr(LH, "scoring_image", lambda: "eipbench/lighthouse-warm:k")
    assert LH.devnet_image(tmp_path)[0] != old


def test_lighthouse_overlay_staleness_is_a_warning_never_an_error(monkeypatch, tmp_path, capsys):
    ov = tmp_path / "overlay.patch"
    ov.write_bytes(b"new overlay\n")
    monkeypatch.setattr(LH, "OVERLAY", ov)
    held = {"out": b"old overlay\n", "rc": 0}

    def run(args, **k):
        if args[:2] == ["docker", "run"]:
            return subprocess.CompletedProcess(args, held["rc"], held["out"], b"")
        return subprocess.CompletedProcess(args, 0, b"sha256:x", b"")
    monkeypatch.setattr(GC.subprocess, "run", run)
    assert GC.lighthouse_overlay_stale("img") is True
    held["out"] = b"new overlay\n"
    assert GC.lighthouse_overlay_stale("img") is False
    held["rc"] = 1
    assert GC.lighthouse_overlay_stale("img") is None
    held.update(out=b"old overlay\n", rc=0)
    monkeypatch.setattr(GC, "lighthouse_image", lambda: LH.IMAGE)
    monkeypatch.setenv("EIPBENCH_WARM_CACHE", "on")
    w = GC.lighthouse_warnings()
    assert len(w) == 2 and "no warmed image" in w[0] and "older runner overlay" in w[1]
    monkeypatch.setattr(LH.subprocess, "run", run)
    assert LH.LighthouseAdapter.__new__(LH.LighthouseAdapter).preflight() == []
    assert "older runner overlay" in capsys.readouterr().err
    monkeypatch.setattr(GC, "lighthouse_image", lambda: "eipbench/lighthouse-warm:k")
    assert GC.lighthouse_warnings() == []


def test_docker_resources_counts_the_cpus_a_container_gets(monkeypatch):
    calls = []

    def run(args, **k):
        calls.append(args[:2])
        if args[:2] == ["docker", "info"]:
            return subprocess.CompletedProcess(args, 0, "20 269895614464\n", "")
        return subprocess.CompletedProcess(args, 0 if probe["ok"] else 125, "48\n" if probe["ok"] else "", "")
    probe = {"ok": True}
    monkeypatch.setattr(GC.subprocess, "run", run)
    monkeypatch.setattr(GC, "_RESOURCES", {})
    ncpu, mem = GC.docker_resources("img")
    assert ncpu == 48 and round(mem) == 251
    assert GC.docker_resources("img") == (ncpu, mem) and len(calls) == 2          # cached
    probe["ok"] = False
    assert GC.docker_resources("other")[0] == 20                                   # no probe: docker info
    assert GC.docker_resources()[0] == 20                                          # no image: docker info
    monkeypatch.delenv("EIPBENCH_LIGHTHOUSE_CARGO_SLOTS", raising=False)
    monkeypatch.setattr(GC, "_RESOURCES", {LH.IMAGE: (48, 251.0)})
    assert LH.cargo_slots() == 4
