# Shared helpers sourced by sandbox/**/build*.sh scripts (after `cd` to repo root):
#   source sandbox/_common.sh

# Native platform of the Docker host (arm64 on Apple silicon / Colima, amd64 on x86_64 Linux workers).
detect_platform() {
  PLATFORM="${PLATFORM:-linux/$(docker info --format '{{.Architecture}}' | sed -e s/x86_64/amd64/ -e s/aarch64/arm64/)}"
  export PLATFORM
}

# Create a temporary build-context directory in $CTX with automatic cleanup on EXIT.
mk_ctx() {
  CTX="$(mktemp -d)"
  trap 'rm -rf "$CTX"' EXIT
}

# Resolve BASE, OUT (and optional PAIR_CHECKOUT) for an EL client agent image (standalone or PAIR=<cl>),
# and assert that BASE exists locally.
# Usage: resolve_pair_agent_images <el_client> <default_out> <python_cmd...>
resolve_pair_agent_images() {
  local el="$1" default_out="$2"; shift 2
  if [ -n "${PAIR:-}" ]; then
    local info
    info="$(PYTHONPATH=src "$@" -c '
import sys
from eip_bench.clients import CLIENTS, PAIR_AGENT_IMAGES as P
el, cl = sys.argv[1], sys.argv[2]
c = CLIENTS[cl]
print(c.agent_image, P[el, c.name], c.checkouts[0])' "$el" "$PAIR" 2>/dev/null)" \
      || { echo "no $el + $PAIR pair image in clients.PAIR_AGENT_IMAGES" >&2; exit 1; }
    read -r BASE OUT PAIR_CHECKOUT <<< "$info"
  else
    BASE="${AGENT_BASE:-$(PYTHONPATH=src "$@" -c 'from eip_bench.runtime.agent_sandbox import IMAGE; print(IMAGE)')}"
    OUT="$default_out"
    PAIR_CHECKOUT=""
  fi
  docker image inspect "$BASE" >/dev/null \
    || { echo "build $BASE first (sandbox/build-agent.sh, or the client's agent image)" >&2; exit 1; }
}

# Put pristine client sources in a Docker build context and return the pin for the image tag.
export_client_source() {
  uv run --frozen python - "$1" "$2" <<'PY'
import sys
from pathlib import Path

from eip_bench.clients import repo_of
from eip_bench.clients.source import archive_commit, ensure_commit, repo_url

repo = repo_of(sys.argv[1])
archive_commit(ensure_commit(repo_url(repo), repo.commit), repo.commit, Path(sys.argv[2]))
print(repo.commit)
PY
}
