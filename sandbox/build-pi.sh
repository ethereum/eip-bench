#!/usr/bin/env bash
# The pi coding agent (harness `pi`) for the agent sandbox: the exact dependency tree of sandbox/pi/package-lock.json,
# installed by the agent image's own node/npm (Linux, the Docker host's architecture) into DEST, which every pi attempt
# mounts read-only (src/eip_bench/runtime/agent_sandbox.py: EIPBENCH_PI_DIR, default ~/.config/eip-bench/pi/<version>).
# Network is needed only here (the npm registry); nothing is added to the agent images.
#   sandbox/build-pi.sh [DEST]        env: EIPBENCH_AGENT_IMAGE (default eipbench/agent:v2)
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION="$(python3 -c 'import json; print(json.load(open("sandbox/pi/package.json"))["dependencies"]["@mariozechner/pi-coding-agent"])')"
DEST="${1:-$HOME/.config/eip-bench/pi/$VERSION}"   # under $HOME: Colima shares it with the Docker VM
IMG="${EIPBENCH_AGENT_IMAGE:-eipbench/agent:v2}"
mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd)"
cp sandbox/pi/package.json sandbox/pi/package-lock.json "$DEST/"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e npm_config_cache=/tmp/npm-cache -e npm_config_update_notifier=false \
  --mount "type=bind,source=$DEST,target=/pi" -w /pi "$IMG" npm ci --omit=dev --no-audit --no-fund
# the CLI the harness runs starts offline, from the read-only mount
got="$(docker run --rm --network none --mount "type=bind,source=$DEST,target=/opt/eipbench-pi,readonly" "$IMG" \
  /opt/eipbench-pi/node_modules/.bin/pi --offline --version 2>&1)"   # pi prints its version on stderr
[ "$got" = "$VERSION" ] || { echo "pi --version printed '$got', expected $VERSION" >&2; exit 1; }
echo "pi $VERSION in $DEST"
