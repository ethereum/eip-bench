"""Scoring-environment preflight (src/eip_bench/preflight.py): a temp dir Docker cannot see, or a specs venv whose
interpreter points to another machine, must stop the benchmark before anything runs instead of zeroing components."""
import subprocess
from pathlib import Path

from eip_bench.runtime import preflight as pf


def fake(stdout="", rc=0):
    return lambda *a, **k: subprocess.CompletedProcess(a, rc, stdout=stdout, stderr="")


CAT_ERROR = "cat: can't open '/w/probe': No such file or directory"   # the probe's own error on an empty bind mount


def docker(*probes, image=True, pull=("docker.io/library/alpine:latest\n", "", 0), calls=None):
    """A fake subprocess.run for docker_sees_tempdir. `docker image inspect` finds the probe image when `image`,
    `docker pull` answers `pull`, and the probe `docker run`s answer `probes` in turn (the last one repeats). An
    answer is (stdout, stderr, rc) or an exception to raise. `calls` collects (argv, timeout)."""
    probes = list(probes) or [("ok\n", "", 0)]

    def run(cmd, **kw):
        if calls is not None:
            calls.append((cmd, kw["timeout"]))
        if cmd[1:3] == ["image", "inspect"]:
            what = ("[{}]\n", "", 0) if image else ("[]\n", "Error response from daemon: No such image: alpine:latest\n", 1)
        elif cmd[1] == "pull":
            what = pull
        else:
            assert cmd[1] == "run", cmd
            what = probes.pop(0) if len(probes) > 1 else probes[0]
        if isinstance(what, BaseException):
            raise what
        out, err, rc = what
        return subprocess.CompletedProcess(cmd, rc, stdout=out, stderr=err)
    return run


def test_tempdir_visible():
    assert pf.docker_sees_tempdir(run=fake("ok\n")) is None
    calls = []
    assert pf.docker_sees_tempdir(run=docker(calls=calls)) is None
    assert [c[1] for c, _ in calls] == ["image", "run"]   # the image is there: no pull


def test_tempdir_invisible_is_reported():
    # Colima without the TMPDIR path shared: the mount is an empty dir, cat fails, and the message quotes cat's error
    e = pf.docker_sees_tempdir(run=docker(("", CAT_ERROR + "\n", 1)))
    assert e and "TMPDIR" in e and "sandbox/colima.yaml" in e and e.endswith(f"The probe said: {CAT_ERROR}")


def test_missing_probe_image_is_pulled_quietly_before_the_probe():
    """A fresh Docker VM has no alpine yet. The image is pulled on its own, quietly, and the probe runs with
    --pull=never, so its message quotes the probe's own error. 2026-12-14, studio2: on a fresh Colima VM that shared
    nothing, the message quoted docker's image pull ("Unable to find image 'alpine:latest' locally", the pull progress)
    instead of the missing file."""
    calls = []
    e = pf.docker_sees_tempdir(run=docker(("", CAT_ERROR + "\n", 1), image=False, calls=calls))
    assert [c[:2] for c, _ in calls] == [["docker", "image"], ["docker", "pull"], ["docker", "run"]]
    assert calls[1][0] == ["docker", "pull", "--quiet", pf.PROBE_IMAGE]
    assert "--pull=never" in calls[2][0] and calls[2][0][-3:] == [pf.PROBE_IMAGE, "cat", "/w/probe"]
    assert e and e.endswith(f"The probe said: {CAT_ERROR}") and "alpine:latest" not in e


def test_failed_pull_is_reported_as_such():
    # no registry: a pull error, never the invisible-temp-dir advice
    err = 'Error response from daemon: Get "https://registry-1.docker.io/v2/": dial tcp: lookup registry-1.docker.io: no such host'
    calls = []
    e = pf.docker_sees_tempdir(run=docker(image=False, pull=("", err + "\n", 1), calls=calls))
    assert e == f"cannot pull {pf.PROBE_IMAGE}, the image of the temp-dir probe: {err}"
    assert [c[1] for c, _ in calls] == ["image", "pull"]                 # no probe without its image


def test_slow_docker_is_waited_for():
    # a loaded Docker VM answers late: the first probe times out, the longer second one gets the answer
    calls = []
    run = docker(subprocess.TimeoutExpired("docker run", pf.PROBE_TIMEOUTS[0]), ("ok\n", "", 0), calls=calls)
    assert pf.docker_sees_tempdir(run=run) is None
    assert [t for c, t in calls if c[1] == "run"] == list(pf.PROBE_TIMEOUTS)


def test_stalled_docker_is_reported_as_overloaded():
    def run(*a, **k):
        raise subprocess.TimeoutExpired(a[0], k["timeout"])
    for e in (pf.docker_sees_tempdir(run=run),   # not even the image check answers
              pf.docker_sees_tempdir(run=docker(subprocess.TimeoutExpired("docker run", 900)))):
        assert e and "overloaded" in e and "Set TMPDIR" not in e   # not the invisible-temp-dir advice


def test_reference_colima_config_mounts_what_a_scoring_host_shares():
    """sandbox/colima.yaml: a vz VM with virtiofs and explicit writable mounts of the work
    dir, the pair cache and the checkout under the /Users/<you> placeholder, none inside another (Colima refuses
    overlapping mounts and would not start)."""
    import yaml

    from eip_bench.config import CACHE
    cfg = yaml.safe_load((pf.REPO / "sandbox" / "colima.yaml").read_text())
    assert (cfg["vmType"], cfg["mountType"], cfg["runtime"]) == ("vz", "virtiofs", "docker")
    home = Path("/Users/<you>")
    want = [home / "eip-bench-work", home / CACHE.relative_to(Path.home()), home / "eip-bench"]
    assert {m["location"]: m["writable"] for m in cfg["mounts"]} == {str(p): True for p in want}
    locs = [m["location"].rstrip("/") + "/" for m in cfg["mounts"]]
    assert not [(a, b) for i, a in enumerate(locs) for b in locs[i + 1:] if a.startswith(b) or b.startswith(a)]


def test_broken_venv_symlink(tmp_path):
    py = tmp_path / "venv" / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.symlink_to("/Users/someone-else/.local/share/uv/python/cpython-3.12/bin/python3.12")
    e = pf.specs_python_ok(py)
    assert e and "uv sync --frozen" in e


def test_venv_without_eest(tmp_path):
    py = tmp_path / "python"
    py.write_text("#!/bin/sh\nexit 1\n")
    py.chmod(0o755)
    assert "cannot import" in pf.specs_python_ok(py, run=fake("", 1))


def test_go_pin_default_and_check(monkeypatch):
    monkeypatch.delenv("GOTOOLCHAIN", raising=False)
    pf.pin_go()
    import os
    assert os.environ["GOTOOLCHAIN"] == pf.GO_PIN == "go1.26.10"
    assert pf.go_toolchain_ok(run=fake("go version go1.26.10 darwin/arm64\n")) is None
    e = pf.go_toolchain_ok(run=fake("go version go1.27.3 darwin/arm64\n"))   # M5 default: breaks geth deps
    assert e and "go1.26.10" in e


def test_go_pin_respects_explicit_override(monkeypatch):
    monkeypatch.setenv("GOTOOLCHAIN", "go1.26.5")
    pf.pin_go()
    import os
    assert os.environ["GOTOOLCHAIN"] == "go1.26.5"


def test_benchmark_attempt_and_worker_pin_go():
    root = Path(__file__).resolve().parents[1] / "src" / "eip_bench"
    for f in ("runtime/attempt.py", "runtime/benchmark.py", "plugins/worker.py"):
        assert "pin_go()" in (root / f).read_text(), f


def test_toolchain_linked_on_path(tmp_path, monkeypatch):
    """The pinned toolchain is linked as go1.26.10 so it resolves when GOMODCACHE is moved (Codex sandbox)."""
    monkeypatch.setenv("GOTOOLCHAIN", "go1.26.10")
    tc = tmp_path / "mod" / "golang.org" / "toolchain@v0.0.1-go1.26.10.darwin-arm64" / "bin" / "go"
    tc.parent.mkdir(parents=True)
    tc.write_text("#!/bin/sh\n")
    tc.chmod(0o755)
    def run(cmd, **kw):
        out = {"GOMODCACHE": str(tmp_path / "mod"), "GOOS": "darwin", "GOARCH": "arm64"}.get(cmd[-1], "")
        return subprocess.CompletedProcess(cmd, 0, stdout=out + "\n", stderr="")
    link = pf.ensure_toolchain_on_path(tmp_path / "bin", run=run)
    assert link == tmp_path / "bin" / "go1.26.10" and link.resolve() == tc.resolve()
    assert pf.ensure_toolchain_on_path(tmp_path / "bin", run=run) == link   # idempotent


def test_toolchain_without_modcache_check():
    def ok(*a, **k):
        return subprocess.CompletedProcess(a, 0, stdout="go version go1.26.10 darwin/arm64\n", stderr="")
    def bad(*a, **k):
        return subprocess.CompletedProcess(a, 1, stdout="", stderr="go: download go1.26.10: toolchain not available")
    assert pf.toolchain_without_modcache_ok(run=ok) is None
    assert "must be on PATH" in pf.toolchain_without_modcache_ok(run=bad)
