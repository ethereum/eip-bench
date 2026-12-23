"""Candidate images build the same whatever the machine's caches and network (hive/Dockerfile.cand for geth,
devnet/Dockerfile.prysm, sandbox/nethermind/Dockerfile.cand).

- Go modules are downloaded in the RUN step that builds. A cached `go mod download` step says nothing about the
  module cache mount the build step gets: BuildKit can start a new instance of a shared cache mount, and a download
  step replayed from the layer cache never fills it. On studio2 (2026-12-15) every geth candidate build after such a
  fork failed at "module lookup disabled by GOPROXY=off" on the untouched base tree, and Hive, fullnode, rpc and
  byzantine_security were scored 0 as the candidate's build failure. 7 published rows have the same failure.
- No `# syntax=` line: it made every build resolve docker/dockerfile:1 on Docker Hub, and a failed lookup made the
  row infra.
- Every base image a per-row build pulls is pinned by the digest of its multi-arch index, tag kept for readability
  (L5, #363): a tag such as golang:1.26.10-bookworm or debian:bookworm-slim is published again (Debian point releases,
  security fixes), which changed the scored binaries and the image they run in between rows."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GO_DOCKERFILES = [ROOT / "src/eip_bench/hive/Dockerfile.cand", ROOT / "src/eip_bench/devnet/Dockerfile.prysm"]
CANDIDATE_DOCKERFILES = [*GO_DOCKERFILES, ROOT / "sandbox/nethermind/Dockerfile.cand"]
# what Hive builds per attempt on top of a candidate image (hive.runner.build_candidate, `dockerfile: local`)
HIVE_LOCAL_DOCKERFILES = [ROOT / "src/eip_bench/hive/Dockerfile.local", ROOT / "sandbox/reth/hive.Dockerfile.local",
                          ROOT / "sandbox/nethermind/hive.Dockerfile.local"]
PINNED = re.compile(r"^[a-z0-9./_-]+:[\w.-]+@sha256:[0-9a-f]{64}$")   # name:tag@sha256:<index digest>


def run_steps(path: Path) -> list[str]:
    text = re.sub(r"\\\n", " ", path.read_text())          # join continuation lines
    return [line for line in text.splitlines() if line.startswith("RUN ")]


def test_every_go_build_downloads_its_modules_in_the_same_step():
    for path in GO_DOCKERFILES:
        builds = [r for r in run_steps(path) if "go build" in r]
        assert builds, path
        for r in builds:
            assert "go mod download" in r and r.index("go mod download") < r.index("go build"), (path, r)


def test_no_go_dockerfile_has_a_download_only_step():
    for path in GO_DOCKERFILES:
        assert not [r for r in run_steps(path) if "go mod download" in r and "go build" not in r], path


def test_candidate_dockerfiles_use_the_builtin_frontend():
    for path in CANDIDATE_DOCKERFILES:
        assert not re.search(r"(?m)^#\s*syntax\s*=", path.read_text()), path


def from_images(lines: list[str]) -> list[str]:
    """The image of each FROM line (its flags, such as --platform, skipped)."""
    return [next(w for w in ln.split()[1:] if not w.startswith("--")) for ln in lines if ln.split()[:1] == ["FROM"]]


def test_every_base_image_a_per_row_build_pulls_is_pinned_by_digest():
    """The other FROMs are local images: the candidate image Hive's Dockerfile.local starts from (__CAND_IMAGE__), a
    host's scoring image passed as a build arg (eipbench/..., recorded by id in each row) and an earlier stage."""
    for path in [*CANDIDATE_DOCKERFILES, *HIVE_LOCAL_DOCKERFILES]:
        text = path.read_text()
        stages = set(re.findall(r"(?mi)^FROM\s.*\sAS\s+(\S+)\s*$", text))
        args = dict(re.findall(r"(?m)^ARG\s+(\w+)=(\S+)", text))
        images = [re.sub(r"\$\{(\w+)\}", lambda m: args.get(m.group(1), m.group(0)), i)
                  for i in from_images(text.splitlines())]
        assert images, path
        for image in images:
            assert (PINNED.match(image) or image == "__CAND_IMAGE__" or image.startswith("eipbench/")
                    or image in stages), (path, image)


def test_the_proxy_image_hive_builds_at_every_start_is_pinned_too():
    """Hive builds hiveproxy/Dockerfile (embedded in the hive binary) at every dev-server start: upstream's
    golang:1-alpine and alpine:latest are pinned by patches/hive/eip-bench.patch, whose post-image is checked here
    (vendor/hive is not checked out in CI)."""
    patch = (ROOT / "patches/hive/eip-bench.patch").read_text()
    diff = patch.split("diff --git a/hiveproxy/Dockerfile b/hiveproxy/Dockerfile\n", 1)[1].split("\ndiff --git ", 1)[0]
    post, removed, in_hunk = [], [], False
    for ln in diff.splitlines():
        if ln.startswith("@@"):
            in_hunk = True
        elif in_hunk and ln[:1] in (" ", "+"):
            post.append(ln[1:])
        elif in_hunk and ln[:1] == "-":
            removed.append(ln[1:])
    assert sorted(from_images(removed)) == ["alpine:latest", "golang:1-alpine"]   # every FROM of the upstream file
    images = from_images(post)
    assert len(images) == 2 and all(PINNED.match(i) for i in images), images
