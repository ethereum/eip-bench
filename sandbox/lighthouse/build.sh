#!/usr/bin/env bash
# Build the Lighthouse scoring image eipbench/lighthouse:<pin12> (also tagged :pinned): the toolchain image
# (sandbox/lighthouse/Dockerfile) + the stock BenchFork tree (pin + patches/lighthouse/benchfork.patch, the harness's own
# export) with the scorer's ef_tests runner overlay (src/eip_bench/clients/lighthouse_ef_runners.patch) at /lighthouse,
# every crate fetched (the only networked step; scoring runs with CARGO_NET_OFFLINE and --network none), and a warm
# /target for exactly what the gate and the cl scorer build (eip_bench.clients.lighthouse: GATE_BUILD, CORE_CRATES,
# EF_FEATURES; keep them in sync):
#   cargo build --release -p lighthouse
#   cargo test  --release --no-run -p types -p state_processing -p fork_choice -p proto_array
#   cargo test  --release --no-run -p ef_tests --features ef_tests,spec-minimal --test tests
#   cargo test  --release --no-run -p ef_tests --features ef_tests,spec-minimal,fake_crypto --test tests   (ssz_static)
#   cargo build --release -p lighthouse --features spec-minimal          (the pair devnet image, devnet_image)
#
#   sandbox/lighthouse/build.sh [tag]     env: SEED_TARGET / SEED_CARGO = docker volumes with a target/ and a cargo
#                                         registry to start from (optional; cold builds take ~30 min on 8 CPUs)
#                                         JOBS (default 8), PYTHON (default: uv run --project . python)
# Then the agent image: docker build -f sandbox/lighthouse/Dockerfile.agent -t eipbench/agent-lighthouse:latest sandbox/lighthouse
# and the Nethermind + Lighthouse pair image on top of it: PAIR=lighthouse sandbox/nethermind/build-agent.sh
# On a scoring host, then the warmed scoring image (`docker commit` keeps whole-second mtimes, so this image's warm target
# still recompiles some crates in every container; eip_bench.scorers.cargo_cache):
#   uv run python -m eip_bench.scorers.cargo_cache build lighthouse
set -euo pipefail
cd "$(dirname "$0")/../.."
source sandbox/_common.sh
JOBS="${JOBS:-8}"
PY="${PYTHON:-uv run --project . python}"
PIN="$($PY -c 'from eip_bench.clients import CLIENTS; print(CLIENTS["lighthouse"].repo.commit)')"
TAG="${1:-eipbench/lighthouse:${PIN:0:12}}"
TC="eipbench/lighthouse-toolchain:1.91.0"
detect_platform
TREE="$($PY -c 'from eip_bench.clients import CLIENTS; from eip_bench.clients.source import export_repo; r = CLIENTS["lighthouse"].repo; print(export_repo(r, r.patch_files))')"
OVERLAY="$PWD/src/eip_bench/clients/lighthouse_ef_runners.patch"
echo "lighthouse: sigp/lighthouse $PIN + benchfork ($TREE) -> $TAG"
docker build --platform "$PLATFORM" -t "$TC" -f sandbox/lighthouse/Dockerfile sandbox/lighthouse

NAME="eipbench-lh-warm-$$"
trap 'docker rm -f "$NAME" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$NAME" --label eipbench.component=lighthouse-image --cpus "$JOBS" --memory 48g \
  -v "$TREE:/src:ro" -v "$OVERLAY:/overlay.patch:ro" \
  ${SEED_TARGET:+-v "$SEED_TARGET:/seed-target:ro"} ${SEED_CARGO:+-v "$SEED_CARGO:/seed-cargo:ro"} \
  --entrypoint sleep "$TC" infinity >/dev/null
x() { docker exec "$NAME" bash -c "$1"; }
# --no-owner --no-group: /lighthouse is root's on every host. On Linux, rsync -a kept the export's uid (1000), and the
# scorer's container (root without capabilities) could not sync a candidate into the tree.
x 'set -e; rsync -a --no-owner --no-group --exclude=/.exported /src/ /lighthouse/ && cd /lighthouse && git apply /overlay.patch'
# the dependencies the overlay adds to ef_tests, in Cargo.lock (every build is --locked; eip_bench.clients.lighthouse
# apply_overlay, as the scorer applies the overlay)
LOCK="$(mktemp)"
docker cp "$NAME:/lighthouse/Cargo.lock" "$LOCK"
$PY -c 'import sys; from pathlib import Path; from eip_bench.clients.lighthouse import lock_overlay_deps; lock_overlay_deps(Path(sys.argv[1]))' "$LOCK"
chmod 644 "$LOCK" && docker cp "$LOCK" "$NAME:/lighthouse/Cargo.lock" && rm -f "$LOCK"
x 'set -e; cd /lighthouse
   if [ -d /seed-target ]; then echo "seeding /target"; cp -a /seed-target/. /target/; fi
   if [ -d /seed-cargo ]; then echo "seeding the cargo registry"; cp -a /seed-cargo/. /usr/local/cargo/registry/; fi
   cargo fetch --locked && du -sh /usr/local/cargo/registry /usr/local/cargo/git'
w() { echo "== $1"; x "set -o pipefail; cd /lighthouse && s=\$(date +%s) && CARGO_NET_OFFLINE=true $1 -j $JOBS 2>&1 | tail -3 && echo \"   \$(( \$(date +%s)-s ))s\""; }
w "cargo build --release --locked -p lighthouse"
w "cargo test --release --locked --no-run -p types -p state_processing -p fork_choice -p proto_array"
w "cargo test --release --locked --no-run -p ef_tests --features ef_tests,spec-minimal --test tests"
w "cargo test --release --locked --no-run -p ef_tests --features ef_tests,spec-minimal,fake_crypto --test tests"
w "cargo build --release --locked -p lighthouse --features spec-minimal"
x 'du -sh /target; echo "'"$PIN"'" > /opt/LIGHTHOUSE_PIN; cp /overlay.patch /opt/lighthouse_ef_runners.patch'
docker commit --change 'ENTRYPOINT ["/usr/bin/env"]' --change 'CMD ["bash"]' --change 'ENV CARGO_NET_OFFLINE=true' \
  --change "LABEL eipbench.lighthouse.pin=$PIN" "$NAME" "$TAG" >/dev/null
docker tag "$TAG" eipbench/lighthouse:pinned
docker image inspect --format "$TAG {{.Id}} {{.Size}}" "$TAG"
