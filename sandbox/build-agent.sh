#!/usr/bin/env bash
# Build the agent sandbox images: eipbench/agent:<tag> (one container per agent attempt) and eipbench/agent-proxy:<tag>
# (the allowlist egress proxy). Native platform of the Docker host; the agent user gets the host's uid/gid.
#   sandbox/build-agent.sh [tag]        env: WARM=0 (skip build-cache warm-up), CLAUDE_CODE_VERSION / CODEX_VERSION
#                                       (default: the host's `claude` / `codex`)
set -euo pipefail
cd "$(dirname "$0")/.."
source sandbox/_common.sh
TAG="${1:-v2}"
detect_platform
CLAUDE_CODE_VERSION="${CLAUDE_CODE_VERSION:-$(claude --version | awk '{print $1}')}"
CODEX_VERSION="${CODEX_VERSION:-$( (codex --version 2>/dev/null || true) | awk '{print $NF}')}"
[ -n "$CLAUDE_CODE_VERSION" ] || { echo "no claude on PATH: set CLAUDE_CODE_VERSION" >&2; exit 1; }
mk_ctx
uv run --frozen python sandbox/agent/build-context.py "$CTX"
echo "claude-code $CLAUDE_CODE_VERSION, codex ${CODEX_VERSION:-none}, uid $(id -u) gid $(id -g), $PLATFORM"
PROXY_TAGS=(-t "eipbench/agent-proxy:$TAG")
[ "$TAG" = "latest" ] || PROXY_TAGS+=(-t "eipbench/agent-proxy:latest")
docker build --platform "$PLATFORM" "${PROXY_TAGS[@]}" sandbox/agent-proxy
docker build --platform "$PLATFORM" --build-context mods="$CTX/mods" --build-context warm="$CTX/warm" \
  --build-arg AGENT_UID="$(id -u)" --build-arg AGENT_GID="$(id -g)" \
  --build-arg CLAUDE_CODE_VERSION="$CLAUDE_CODE_VERSION" --build-arg CODEX_VERSION="$CODEX_VERSION" \
  --build-arg WARM="${WARM:-1}" \
  --label eipbench.agent.uid="$(id -u)" --label eipbench.agent.gid="$(id -g)" \
  --label eipbench.agent.claude-code="$CLAUDE_CODE_VERSION" --label eipbench.agent.codex="$CODEX_VERSION" \
  ${BUILD_ARGS:-} -t "eipbench/agent:$TAG" -f sandbox/agent/Dockerfile sandbox/agent
docker image inspect --format 'eipbench/agent:'"$TAG"' {{.Id}} {{.Size}}' "eipbench/agent:$TAG"
