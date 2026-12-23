"""devnet.image_build.build_failure: a failed candidate image build is the candidate's only when its own output shows the
source failing to build (2026-12-02: `docker build -q` hid the step output and 11 transient failures on one host were
scored as compile errors). The same classifier judges the Nethermind image (dotnet) and the Lighthouse devnet binary
(cargo): 12 published Nethermind rows lost hive / fullnode / rpc to an apt-get exit 100 or a frontend pull (H4, #315)."""
import contextlib
import subprocess

import pytest

from eip_bench.devnet import image_build as ib
from eip_bench.errors import HarnessError

STEP = "#11 [builder 6/6] RUN --mount=type=cache,target=/go/pkg/mod GOPROXY=off go build -buildvcs=false -o /geth ./cmd/geth\n"
END = ('#11 ERROR: process "/bin/sh -c GOPROXY=off go build -buildvcs=false -o /geth ./cmd/geth" did not complete '
       "successfully: exit code: 1\nERROR: failed to build: failed to solve: process \"/bin/sh -c GOPROXY=off go build\" "
       "did not complete successfully: exit code: 1\n")


@pytest.fixture(autouse=True)
def _work(tmp_path, monkeypatch):
    monkeypatch.setattr(ib, "WORK", tmp_path)


def test_a_go_compile_error_is_the_candidates():
    log = STEP + "#11 3.214 # github.com/ethereum/go-ethereum/core/vm\n#11 3.214 core/vm/x.go:12:2: undefined: foo\n" + END
    e = ib.build_failure("eipbench/cand-geth:abc", log)
    assert isinstance(e, ib.CandidateBuildError) and "core/vm/x.go:12:2: undefined: foo" in str(e)


def test_a_failed_step_without_a_compile_error_is_the_machines():
    e = ib.build_failure("eipbench/cand-geth:abc", STEP + END)
    assert isinstance(e, HarnessError) and not isinstance(e, ib.CandidateBuildError)


def test_a_killed_compiler_is_the_machines():
    log = STEP + "#11 41.0 go build github.com/ethereum/go-ethereum/core: /usr/local/go/pkg/tool/linux_arm64/compile: signal: killed\n" + END
    assert isinstance(ib.build_failure("eipbench/cand-geth:abc", log), HarnessError)


def test_the_full_log_is_kept(tmp_path):
    ib.build_failure("eipbench/cand-geth:abc", STEP + END)
    assert (tmp_path / "logs" / "image-builds" / "eipbench_cand-geth_abc.log").read_text() == STEP + END


# The Nethermind image (sandbox/nethermind/Dockerfile.cand) as the published rows' logs had it: the runtime stage's
# apt-get exited 100 (11 rows), BuildKit lost its dockerfile frontend (1 row). Then the same failures with
# --progress=plain, and a frontend that cannot be pulled.
APT = ("Dockerfile.cand:14\n--------------------\n"
       "  14 | >>> RUN apt-get update && apt-get install -y --no-install-recommends jq curl && rm -rf /var/lib/apt/lists/*\n"
       "--------------------\nERROR: failed to build: failed to solve: process \"/bin/sh -c apt-get update && apt-get "
       "install -y --no-install-recommends jq curl && rm -rf /var/lib/apt/lists/*\" did not complete successfully: "
       "exit code: 100\n")
FRONTEND = ("Dockerfile.cand:1\n--------------------\n   1 | >>> # syntax=docker/dockerfile:1\n--------------------\n"
            "ERROR: failed to build: failed to solve: frontend grpc server closed unexpectedly\n")
APT_PLAIN = ("#9 [stage-1 2/3] RUN apt-get update && apt-get install -y --no-install-recommends jq curl\n"
             "#9 0.412 Err:1 http://archive.ubuntu.com/ubuntu resolute InRelease\n"
             "#9 0.412   Temporary failure resolving 'archive.ubuntu.com'\n"
             "#9 2.871 E: Unable to locate package jq\n"
             "#9 ERROR: process \"/bin/sh -c apt-get update && apt-get install -y --no-install-recommends jq curl\" did "
             "not complete successfully: exit code: 100\n")
FRONTEND_PULL = ("#2 resolve image config for docker-image://docker.io/docker/dockerfile:1\n"
                 "#2 ERROR: failed to resolve source metadata for docker.io/docker/dockerfile:1: unexpected status 503\n"
                 "ERROR: failed to build: failed to solve: docker.io/docker/dockerfile:1: unexpected status 503\n")
CS_ERROR = ("#8 [build 2/2] RUN --network=none rsync -rc --delete /tmp/cand/ /work/nethermind/ && dotnet publish -c Release\n"
            "#8 95.31 /work/nethermind/src/Nethermind/Nethermind.Evm/Instructions/EvmInstructions.cs(41,13): error CS1002: "
            "; expected [/work/nethermind/src/Nethermind/Nethermind.Evm/Nethermind.Evm.csproj]\n"
            "#8 ERROR: process \"/bin/sh -c rsync -rc --delete /tmp/cand/ /work/nethermind/ && dotnet publish\" did not "
            "complete successfully: exit code: 1\n")
# The Lighthouse devnet build's output (`cargo build ... 2>&1 | tail -60` in the scoring container)
RS_ERROR = ("   Compiling beacon_chain v0.2.0 (/lighthouse/beacon_node/beacon_chain)\n"
            "error[E0425]: cannot find value `slot` in this scope\n"
            "   --> beacon_node/beacon_chain/src/block_verification.rs:812:9\n    |\n812 |         slot\n"
            "    |         ^^^^ not found in this scope\n\n"
            "error: could not compile `beacon_chain` (lib) due to 1 previous error\n")
RS_KILLED = ("   Compiling lighthouse_network v0.2.0 (/lighthouse/beacon_node/lighthouse_network)\n"
             "error: could not compile `lighthouse_network` (lib)\n\nCaused by:\n  process didn't exit successfully: "
             "`/usr/local/cargo/bin/rustc --crate-name lighthouse_network --edition=2021` (signal: 9, SIGKILL: kill)\n")


@pytest.mark.parametrize("log", [APT, FRONTEND, APT_PLAIN, FRONTEND_PULL])
def test_a_nethermind_image_step_that_fails_for_the_machine_is_infra(log):
    e = ib.build_failure("eipbench/cand-nethermind:abc", log, "dotnet")
    assert isinstance(e, HarnessError) and "not on the source" in str(e)


def test_a_csharp_compile_error_is_the_candidates():
    e = ib.build_failure("eipbench/cand-nethermind:abc", CS_ERROR, "dotnet")
    assert isinstance(e, ib.CandidateBuildError) and "EvmInstructions.cs(41,13): error CS1002" in str(e)


def test_a_rust_compile_error_is_the_candidates_and_a_killed_rustc_is_not():
    e = ib.build_failure("eipbench/cand-lighthouse:abc", RS_ERROR, "cargo")
    assert isinstance(e, ib.CandidateBuildError)
    assert "error[E0425]" in str(e) and "block_verification.rs:812:9" in str(e)
    e = ib.build_failure("eipbench/cand-lighthouse:abc", RS_KILLED, "cargo")
    assert isinstance(e, HarnessError) and "SIGKILL" in str(e)


def test_the_nethermind_image_build_keeps_its_step_output_and_is_classified(tmp_path, monkeypatch):
    """clients/nethermind.ensure_image builds with --progress=plain (not -q) and hands the log to build_failure: before,
    any failure without a Docker-error pattern was the candidate's."""
    from eip_bench.clients import nethermind as N
    monkeypatch.setattr(N, "WORK", tmp_path)
    monkeypatch.setattr(N, "image_id", lambda: "sha256:img")
    monkeypatch.setattr(ib, "image_exists", lambda tag: False)
    seen: dict = {}
    real = subprocess.run

    def run(cmd, **kw):
        if cmd[0] != "docker":
            return real(cmd, **kw)              # the build context's rsync
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 1, "", seen["log"])
    monkeypatch.setattr(N.subprocess, "run", run)
    src = tmp_path / "tree"
    src.mkdir()
    (src / "A.cs").write_text("class A {}\n")
    for log, exc in ((APT, HarnessError), (FRONTEND, HarnessError), (CS_ERROR, ib.CandidateBuildError)):
        seen["log"] = log
        with pytest.raises(exc):
            N.ensure_image(src)
    assert "--progress=plain" in seen["cmd"] and "-q" not in seen["cmd"]


def test_the_lighthouse_devnet_build_is_classified_like_the_images(tmp_path, monkeypatch):
    """clients/lighthouse.devnet_image: a compile error is the candidate's, a killed rustc or a failed sync before
    cargo is the machine's (before, any non-zero exit was the candidate's)."""
    from eip_bench import config as cfg
    from eip_bench.clients import lighthouse as LH
    monkeypatch.setattr(cfg, "WORK", tmp_path)
    monkeypatch.setattr(ib, "tree_hash", lambda tree: "t")
    monkeypatch.setattr(ib, "image_exists", lambda tag: False)
    monkeypatch.setattr(LH, "scoring_image", lambda: LH.IMAGE)
    monkeypatch.setattr(LH, "CargoSlot", contextlib.nullcontext)
    build: dict = {}

    def run(cmd, **kw):
        if cmd[:2] == ["docker", "exec"]:
            return subprocess.CompletedProcess(cmd, build["rc"], build["out"], build["err"])
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(LH.subprocess, "run", run)
    build.update(rc=101, out=RS_ERROR, err="")
    with pytest.raises(ib.CandidateBuildError, match=r"error\[E0425\]"):
        LH.devnet_image(tmp_path)
    build.update(rc=101, out=RS_KILLED, err="")
    with pytest.raises(HarnessError, match="SIGKILL"):
        LH.devnet_image(tmp_path)
    build.update(rc=23, out="", err="rsync error: some files/attrs were not transferred (see previous errors) (code 23)\n")
    with pytest.raises(HarnessError, match="not on the source"):
        LH.devnet_image(tmp_path)
