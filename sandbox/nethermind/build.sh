#!/usr/bin/env bash
# Build the Nethermind scoring image eipbench/nethermind:<pin12>-<recipe12> (sandbox/nethermind/Dockerfile) from the
# client's generic base tree: the registry pin + patches/nethermind/*.patch, exported by the harness itself
# (eip_bench.clients.base_tree), so the image's tree is byte-identical to what tasks start from. The tag is the harness's
# own (clients.nethermind.SCORE_IMAGE: a hash of that base, the Dockerfile and offline-nuget.sh), so a host must build
# the image of the tree it runs before it scores Nethermind; the image it replaces can be removed afterwards.
#   sandbox/nethermind/build.sh [tag]
set -euo pipefail
cd "$(dirname "$0")/../.."
source sandbox/_common.sh
PY="${PYTHON:-.venv/bin/python}"
TREE="$("$PY" -c 'from eip_bench.clients.nethermind import generic_base; print(generic_base())')"
TAG="${1:-$("$PY" -c 'from eip_bench.clients.nethermind import SCORE_IMAGE; print(SCORE_IMAGE)')}"
detect_platform
mk_ctx
mkdir "$CTX/src"
rsync -a --exclude=.git --exclude=/.exported "$TREE/" "$CTX/src/"
cp "$TREE/.exported" "$CTX/BASE_EXPORTED"
echo "nethermind: $(cat "$CTX/BASE_EXPORTED") -> $TAG ($PLATFORM)"
docker build --platform "$PLATFORM" --build-context nethermind="$CTX" ${BUILD_ARGS:-} -t "$TAG" \
  -f sandbox/nethermind/Dockerfile sandbox/nethermind
docker image inspect --format "$TAG {{.Id}} {{.Size}}" "$TAG"
