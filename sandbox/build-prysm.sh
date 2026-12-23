#!/usr/bin/env bash
# Build the scoring image from the pinned upstream commit. Set WARM=1 to compile the gate packages into the image.
set -euo pipefail
cd "$(dirname "$0")/.."
source sandbox/_common.sh
detect_platform
mk_ctx
PIN="$(export_client_source prysm "$CTX/src")"
TAG="${1:-eipbench/prysm:${PIN:0:12}}"
GOV="$(awk '/^go [0-9]/{print $2; exit}' "$CTX/src/go.mod")"
echo "prysm: upstream OffchainLabs/prysm $PIN, go $GOV -> $TAG"
docker build --platform "$PLATFORM" --build-context prysm="$CTX" --build-arg GO_VERSION="$GOV" --build-arg WARM="${WARM:-0}" \
  ${BUILD_ARGS:-} -t "$TAG" -f sandbox/Dockerfile.prysm sandbox
