#!/usr/bin/env bash
# Build the scoring image from the pinned upstream commit. Keep geth files under src/ so the upstream .dockerignore cannot exclude tests.
set -euo pipefail
cd "$(dirname "$0")/.."
source sandbox/_common.sh
detect_platform
mk_ctx
PIN="$(export_client_source geth "$CTX/src")"
TAG="${1:-eipbench/geth:${PIN:0:12}}"
echo "geth: upstream ethereum/go-ethereum $PIN -> $TAG"
docker build --platform "$PLATFORM" --build-context geth="$CTX" \
  ${BUILD_ARGS:-} -t "$TAG" -f sandbox/Dockerfile sandbox
