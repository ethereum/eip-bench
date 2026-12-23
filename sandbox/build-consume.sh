#!/usr/bin/env bash
# Build eipbench/consume-dev (hive_runner.runner.CONSUME_IMAGE): uv + git, the image the Hive scorer runs EEST
# `consume` in (the execution-specs tree and its venv are mounted at run time). The Dockerfile copies nothing, so it
# is built without a build context.
set -euo pipefail
cd "$(dirname "$0")/.."
source sandbox/_common.sh
TAG="${1:-eipbench/consume-dev}"
detect_platform
docker build --platform "$PLATFORM" ${BUILD_ARGS:-} -t "$TAG" - < sandbox/consume-dev.Dockerfile
