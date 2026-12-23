#!/usr/bin/env bash
# Build the Reth images (native platform of the Docker host):
#   eipbench/reth:alloy-<hash12>    scoring image (sandbox/reth/Dockerfile; the tag is eip_bench.clients.reth.IMAGE): the
#                                   gate, the fixture runner, the node
#   eipbench/reth-runtime:bookworm  debian:bookworm-slim + bash/curl/jq: base of the candidate reth (Hive) images
#   eipbench/agent-reth:<tag>       agent sandbox (sandbox/reth/Dockerfile.agent, FROM the harness's agent image
#                                   agent_sandbox.IMAGE, or AGENT_BASE=<image>; build it where the agents run, it does not
#                                   need the scoring image): Rust 1.96, the offline cargo registry and a warm target dir
#                                   of the base trees; default tag: the registry's (eip_bench.clients, Client.agent_image)
#   PAIR=<cl client> (agent): the agent image of Reth + <cl> (clients.PAIR_AGENT_IMAGES), the same Reth layers on top of
#                                   <cl>'s agent image (build that first), plus (Dockerfile.agent-pair) a cargo that builds
#                                   the <cl> checkout with <cl>'s own toolchain, cargo home and warm target, as read off
#                                   <cl>'s image:
#                                     PAIR=lighthouse sandbox/reth/build.sh agent  -> eipbench/agent-reth-lighthouse:alloy
# usage: sandbox/reth/build.sh [scoring|agent|all] [agent image tag]
# The base trees are the registry's (eip_bench.clients: reth pin + patches/reth/*.patch, evm2, alloy-hardforks, alloy,
# reth-core), exported by the harness itself, so the images hold exactly the trees every task without a
# reth-base.patch starts from, and the cargo config next to them is eip_bench.clients.reth.CARGO_CONFIG.
set -euo pipefail
cd "$(dirname "$0")/../.."
source sandbox/_common.sh
WHAT="${1:-all}"
detect_platform
# PY: the harness python (default: uv run in this checkout; e.g. PY=~/eb2/harness/.venv/bin/python on a scoring host)
CFG="$(mktemp -d)"
trap 'rm -f "$CFG/config.toml"; rmdir "$CFG"' EXIT
read -r RETH EVM2 HF ALLOY CORE IMAGE AGENT < <(PYTHONPATH=src ${PY:-uv run --quiet --project . python} -c '
import sys
from eip_bench.clients import get
from eip_bench.clients.source import export_repo
from eip_bench.clients.reth import CARGO_CONFIG, IMAGE
c = get("reth")
open(sys.argv[1] + "/config.toml", "w").write(CARGO_CONFIG)
print(*[export_repo(r, r.patch_files) for r in c.repos], IMAGE, c.agent_image)' "$CFG")
TAG="${2:-${AGENT##*:}}"
echo "reth: $RETH"; echo "evm2: $EVM2"; echo "alloy-hardforks: $HF"; echo "alloy: $ALLOY"; echo "reth-core: $CORE"
ctx=(--build-context "reth=$RETH" --build-context "evm2=$EVM2" --build-context "alloy-hardforks=$HF"
     --build-context "alloy=$ALLOY" --build-context "reth-core=$CORE" --build-context "cargo-config=$CFG")
if [ "$WHAT" = scoring ] || [ "$WHAT" = all ]; then
  # the base of every candidate reth image (Hive client): bash, curl, jq for clients/reth/reth.sh. Built only where it
  # is missing: the candidate images of the runs scored so far are built on the one this host has.
  docker image inspect eipbench/reth-runtime:bookworm >/dev/null 2>&1 || \
  docker build --platform "$PLATFORM" -t eipbench/reth-runtime:bookworm - <<'DOCKERFILE'
FROM debian:bookworm-slim
RUN apt-get update -qq && apt-get install -y --no-install-recommends bash curl jq ca-certificates \
 && rm -rf /var/lib/apt/lists/*
DOCKERFILE
  docker build --platform "$PLATFORM" "${ctx[@]}" ${BUILD_ARGS:-} \
    --label eipbench.reth.base="$(cat "$RETH/.exported")" \
    -t "$IMAGE" -f sandbox/reth/Dockerfile sandbox/reth
fi
if [ "$WHAT" = agent ] || [ "$WHAT" = all ]; then
  resolve_pair_agent_images reth "eipbench/agent-reth:$TAG" ${PY:-uv run --quiet --project . python}
  CHECKOUT="$PAIR_CHECKOUT"
  STAGE="${PAIR:+$OUT-stage}"
  STAGE="${STAGE:-$OUT}"
  docker build --platform "$PLATFORM" "${ctx[@]}" ${BUILD_ARGS:-} \
    --build-arg AGENT_BASE="$BASE" \
    --label eipbench.reth.base="$(cat "$RETH/.exported")" \
    -t "$STAGE" -f sandbox/reth/Dockerfile.agent sandbox/reth
  if [ -n "${PAIR:-}" ]; then
    # <cl>'s own setup, as its image has it: the toolchain rustup defaults to, cargo home, target dir, incremental
    read -r TC CH TD INC < <(docker run --rm --entrypoint sh "$BASE" -c \
      'printf "%s %s %s %s\n" "$(rustup default | cut -d" " -f1)" "$CARGO_HOME" "$CARGO_TARGET_DIR" "${CARGO_INCREMENTAL:-}"')
    echo "$OUT: Reth on $BASE; $CHECKOUT/ builds with $TC, CARGO_HOME=$CH, CARGO_TARGET_DIR=$TD, CARGO_INCREMENTAL=$INC"
    docker build --platform "$PLATFORM" ${BUILD_ARGS:-} --build-arg STAGE="$STAGE" \
      --build-arg PAIR_CHECKOUT="$CHECKOUT" --build-arg PAIR_TOOLCHAIN="$TC" --build-arg PAIR_CARGO_HOME="$CH" \
      --build-arg PAIR_TARGET_DIR="$TD" --build-arg PAIR_INCREMENTAL="${INC:-}" \
      --label eipbench.reth.base="$(cat "$RETH/.exported")" \
      -t "$OUT" -f sandbox/reth/Dockerfile.agent-pair sandbox/reth
    docker image rm "$STAGE" >/dev/null   # the tag only: its layers are the image's
  fi
  docker image inspect --format "$OUT {{.Id}} {{.Size}}" "$OUT"
fi
