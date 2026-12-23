#!/usr/bin/env bash
# Build the Nethermind agent sandbox image eipbench/agent-nethermind:<tag> on top of the harness's agent image
# (agent_sandbox.IMAGE, eipbench/agent:v2: sandbox/build-agent.sh first; AGENT_BASE=<image> overrides it). The NuGet
# packages come from the client's generic base tree (eip_bench.clients).
#   sandbox/nethermind/build-agent.sh [tag]
# PAIR=<cl client>: the same Nethermind layers on top of that client's agent image (build it first), i.e. the agent
# image of Nethermind + <cl> (clients.PAIR_AGENT_IMAGES), with both toolchains:
#   PAIR=lighthouse sandbox/nethermind/build-agent.sh    -> eipbench/agent-nethermind-lighthouse:latest
set -euo pipefail
cd "$(dirname "$0")/../.."
source sandbox/_common.sh
TAG="${1:-latest}"
PY="${PYTHON:-.venv/bin/python}"
TREE="$("$PY" -c 'from eip_bench.clients.nethermind import generic_base; print(generic_base())')"
detect_platform
resolve_pair_agent_images nethermind "eipbench/agent-nethermind:$TAG" "$PY"
mk_ctx
mkdir "$CTX/src"
rsync -a --exclude=.git --exclude=/.exported "$TREE/" "$CTX/src/"
echo "$OUT: $BASE + Nethermind $(basename "$TREE") ($PLATFORM)"
docker build --platform "$PLATFORM" --build-context nethermind="$CTX" --build-arg AGENT_BASE="$BASE" \
  ${BUILD_ARGS:-} -t "$OUT" -f sandbox/nethermind/Dockerfile.agent sandbox/nethermind
docker image inspect --format "$OUT {{.Id}} {{.Size}}" "$OUT"
