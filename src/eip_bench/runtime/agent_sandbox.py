"""Agent sandbox (Terminal-Bench style): every agent attempt runs in its own Docker container.

Why: agents used to run directly on the host. One agent's `pkill -f "go test ./core/"` SIGTERMed 8 others (Haiku 5.5,
2026-11-11), and an agent could read other runs' hidden fixtures (~/eip-bench-work/private, fixtures-*, cl-vectors-*)
or fetch the public reference branches from GitHub.

Per attempt (`AgentContainer`):
  * container `eipbench-agent-<run>-<rand>` from `eipbench/agent:<tag>` (sandbox/build-agent.sh): Go 1.26.10 with warm
    module/build caches for every task base (GOPROXY=off), git, tmux, python3, Claude Code and Codex at the host's
    versions, a non-root user with the host's uid/gid;
  * mounts: ONLY the run's workspace (runs/<run>: geth/, prysm/, spec.md, fixtures-visible), at the same absolute path
    as on the host (prompts and workspace paths are unchanged); Codex also gets the run's session dir (`codex_sessions`:
    private/codex-sessions/<run>, outside the run dir, so never shipped with it), linked as ~/.codex/sessions so that a
    later container can continue the session (`codex exec resume`, eip_bench.runtime.attempt);
  * limits: --cpus / --memory (= --memory-swap) / --pids-limit: the repo's, one for every agent (config.AGENT_LIMITS,
    attempt_limits: an EIPBENCH_AGENT_CPUS / _MEMORY override is refused in strict mode and recorded otherwise), pids
    4096, cargo's jobs at the CPUs (CARGO_BUILD_JOBS), no core dumps, all
    capabilities dropped, no-new-privileges, an init process, and a lifetime (sleep) that ends the container even if the
    harness dies;
  * network: its own `--internal` Docker network whose only other member is its harness's allowlist proxy (tinyproxy;
    `harness_proxy`: one per harness, `eipbench-agent-proxy-<harness>-<hash>`, with that harness's list
    sandbox/agent-proxy/allowlist.<harness> mounted): only the model API hosts of its own CLI are reachable, through
    HTTPS_PROXY. No GitHub, no Go proxy, no host, no other agent, no other harness's hosts or proxy;
  * auth: CLAUDE_CODE_OAUTH_TOKEN from ~/.config/eip-bench/claude-oauth-token (`claude setup-token`), else
    ANTHROPIC_API_KEY; Codex: ~/.codex/auth.json mounted read-only (copied into the container's CODEX_HOME), else
    OPENAI_API_KEY; Antigravity: the `agy` sign-in (its OAuth token file) mounted read-only and copied into the
    container's ~/.gemini/antigravity-cli; Pi: the EF LiteLLM key (EF_API_KEY, else ~/.config/ef/env). Secrets are
    read-only mounted files (/run/eipbench/secrets/<VAR>: the token file itself, or a 0600 file under
    ~/.cache/eipbench-agent-secrets removed with the container) that EXPORT_SECRETS exports into the processes started
    with `docker exec`: never in `docker inspect`, on a command line, or in a file of the run. The EF key is such a
    file too, but mounted at its own path (SECRET_TARGETS) and read by pi's provider config, never exported into the
    agent's environment (where an `env` in a tool call would print it into the transcript).
    No credentials: fail fast (`SandboxError`), no fallback to the host;
  * agent CLIs: Claude Code and Codex are installed in the image; `agy` (a static binary, EIPBENCH_AGY_BIN) and pi (a
    pinned node_modules tree, sandbox/build-pi.sh, EIPBENCH_PI_DIR) are mounted read-only from the host.
The container is removed as soon as the agent ends (before the hidden fixtures are moved into the run dir); the
patch is then taken from the mounted workspace on the host.

A container that is gone or stopped when the harness removes it (Docker VM restart, daemon crash, a killed
container) means the agent was cut from outside: `AgentContainer.died` says why, and the attempt is an infra result
(retried, never scored: issue #27).

A pilot can run beside a campaign without sharing its proxies or being counted as one of its agents:
EIPBENCH_AGENT_PROXY / EIPBENCH_AGENT_PROXY_IMAGE name another base name for the proxy containers / their image and
EIPBENCH_AGENT_PREFIX another container name prefix. Unset, nothing changes.

Per-harness proxies: each harness gets its own proxy, started from the one proxy image with its own list
(allowlist.<harness>, written to PROXY_DIR) mounted over the image's empty one: an agent's network holds only its
harness's proxy, so it cannot reach another harness's hosts or pick another proxy. The proxy's name carries a hash of
the image and the list, so a changed list starts a new proxy for new attempts while the old one keeps serving the
attempts started before (no proxy is ever restarted or removed here).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import secrets
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..config import AGENT_LIMITS, limit_value
from ..errors import HarnessError


def safe_write(dest: Path, data, mode: int = 0o644) -> None:
    """Write `data` (str or bytes) to `dest`, never following a symlink. The run dir is agent-writable (a bind mount),
    so a host write into it could otherwise clobber another file through a symlink the agent planted (issue #15 item 4).
    Any existing symlink at `dest` is removed first, and O_NOFOLLOW refuses one that reappears in a race."""
    dest = Path(dest)
    if dest.is_symlink():
        dest.unlink()
    b = data if isinstance(data, (bytes, bytearray)) else str(data).encode()
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, mode)
    with os.fdopen(fd, "wb") as fh:
        fh.write(b)


# Variables of an enclosing Claude Code session (e.g. a coordinator that launched the harness). Inherited in host mode,
# they make the agent a "child session" or leak the coordinator's effort level (CLAUDE_EFFORT) and messaging
# credentials. Configuration / auth variables the agent may need are kept.
KEEP_CLAUDE_VARS = {"CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN"}


def claude_host_env(env=None) -> dict[str, str]:
    src = os.environ if env is None else env
    return {k: v for k, v in src.items()
            if k in KEEP_CLAUDE_VARS or not (k.startswith("CLAUDE") or k in ("TMUX", "TMUX_PANE"))}


MODES = ("docker", "host")
DEFAULT_MODE = "docker"
MODE_ENV = "EIPBENCH_AGENT_SANDBOX"
PREFIX = "eipbench-agent-"
PREFIX_ENV = "EIPBENCH_AGENT_PREFIX"
LABEL = "eipbench.agent"
PROXY_NAME = "eipbench-agent-proxy"
PROXY_ENV = "EIPBENCH_AGENT_PROXY"
PROXY_IMAGE_ENV = "EIPBENCH_AGENT_PROXY_IMAGE"
PROXY_ALIAS = "agent-proxy"
PROXY_PORT = 8888
EGRESS_NET = "eipbench-agent-egress"
CONFIG_DIR = Path("~/.config/eip-bench").expanduser()
TOKEN_FILE = CONFIG_DIR / "claude-oauth-token"
# several setup tokens per host (user 2026-12-05: "feel free to use more than a sub per host"): <id>.token files, an
# optional <id>.no (the models that token cannot run, one per line); every attempt takes the least recently used one
# that may run its model (pick_claude_token), so a host's agents spread over the subs; TOKEN_FILE when the pool is empty
TOKEN_POOL = CONFIG_DIR / "claude-tokens"
CODEX_AUTH = Path(os.environ.get("CODEX_HOME", "~/.codex")).expanduser() / "auth.json"
CODEX_AUTH_IN = "/run/eipbench/codex-auth.json"
SECRETS_IN = "/run/eipbench/secrets"     # read-only mounted files, one per variable; exported only into `docker exec` processes
SECRETS_DIR = Path("~/.cache/eipbench-agent-secrets").expanduser()   # under $HOME (Colima)
# Every process the harness runs in the container starts through this: it exports the mounted secrets, then execs the
# command. The values never appear in `docker inspect` (no -e), on a command line, or in a file of the run.
EXPORT_SECRETS = ('for f in ' + SECRETS_IN + '/*; do [ -f "$f" ] && export "${f##*/}=$(cat "$f")"; done; exec "$@"')
SANDBOX = Path(__file__).resolve().parents[3] / "sandbox"
PROXY_DIR = Path("~/.cache/eipbench-agent-proxy").expanduser()   # under $HOME (Colima): the lists the proxies mount
PROXY_ALLOWLIST_IN = "/etc/tinyproxy/allowlist"                 # the list the image's tinyproxy.conf filters with
GRACE_S = 900      # container lifetime beyond the agent's time limit (self-destruct if the harness is gone)
START_TIMEOUT_S = 600   # per Docker call of AgentContainer.start (network create/connect, run): a loaded daemon is slow
START_TRIES = 3

# Antigravity (harness `antigravity`): Google's `agy` CLI, a Linux binary of the release AGY_VERSION (as Google's updater
# manifest names it, SHA-512 checked when downloaded) mounted read-only at AGY_BIN_IN. Default host path:
# ~/.config/eip-bench/agy/<AGY_VERSION>/linux_<arm64|amd64>/agy (EIPBENCH_AGY_BIN overrides). Its login is the user's
# `agy` sign-in, the OAuth token file ~/AGY_HOME_TOKEN (EIPBENCH_AGY_TOKEN overrides), mounted read-only at AGY_TOKEN_IN
# and copied into the container's home at start (agy refreshes the copy; the host file is never written).
AGY_VERSION = "1.5.24"
AGY_BIN_ENV = "EIPBENCH_AGY_BIN"
AGY_TOKEN_ENV = "EIPBENCH_AGY_TOKEN"
AGY_HOME_TOKEN = ".gemini/antigravity-cli/antigravity-oauth-token"   # under $HOME, on the host and in the container
AGY_BIN_IN = "/usr/local/bin/agy"
AGY_TOKEN_IN = "/run/eipbench/agy-oauth-token"
# Pi (harness `pi`): the pinned node_modules tree sandbox/build-pi.sh installs (default ~/.config/eip-bench/pi/<version>,
# EIPBENCH_PI_DIR overrides) mounted read-only at PI_IN, run with the image's node. Its providers (sandbox/pi/models.json,
# copied to ~/.pi/agent/models.json): the EF LiteLLM endpoint (default), OpenRouter, a local oMLX server. The EF key: EF_API_KEY, else the EF_API_KEY=
# line of EIPBENCH_EF_ENV (default ~/.config/ef/env); in the container a read-only file at EF_KEY_IN, which
# models.json reads (`"apiKey": "!cat <EF_KEY_IN>"`).
PI_PACKAGE = SANDBOX / "pi" / "package.json"
PI_DIR_ENV = "EIPBENCH_PI_DIR"
PI_IN = "/opt/eipbench-pi"
PI_BIN_IN = f"{PI_IN}/node_modules/.bin/pi"
PI_MODELS = SANDBOX / "pi" / "models.json"
PI_MODELS_IN = "/run/eipbench/pi-models.json"
EF_KEY = "EF_API_KEY"
EF_ENV_FILE_ENV = "EIPBENCH_EF_ENV"
EF_ENV_FILE = "~/.config/ef/env"
EF_KEY_IN = "/run/eipbench/ef-api-key"
# OpenRouter (pi provider `openrouter`, 2026-12-05: Qwen4-35B-A3B): OPENROUTER_API_KEY, else the key file
# EIPBENCH_OPENROUTER_KEY_FILE (default ~/.config/eip-bench/openrouter.key, mode 600); in the container a read-only file
# at OPENROUTER_KEY_IN that models.json reads, like the EF key
OPENROUTER_KEY = "OPENROUTER_API_KEY"
OPENROUTER_KEY_FILE_ENV = "EIPBENCH_OPENROUTER_KEY_FILE"
OPENROUTER_KEY_FILE = CONFIG_DIR / "openrouter.key"
OPENROUTER_KEY_IN = "/run/eipbench/openrouter-api-key"
SECRET_TARGETS = {EF_KEY: EF_KEY_IN, OPENROUTER_KEY: OPENROUTER_KEY_IN}   # mounted at their own path: not exported
# What a harness's container gets before the agent starts (after the read-only mounts above).
HARNESS_SETUP = {
    "antigravity": (f"mkdir -p ~/.gemini/antigravity-cli && cp {AGY_TOKEN_IN} ~/{AGY_HOME_TOKEN} && "
                    f"chmod 600 ~/{AGY_HOME_TOKEN}"),
    "pi": f"mkdir -p ~/.pi/agent && cp {PI_MODELS_IN} ~/.pi/agent/models.json",
}
# result.json `auth` of a harness whose login is a mounted file. Any other harness without a credential variable (pi on a
# keyless local provider) records "none": until L1 (#328) it fell back to codex's file, so 19 Qwen rows on the local oMLX
# server read as if a Codex login had served them.
AUTH_FILES = {"antigravity": "agy oauth token (ro)", "codex": "codex auth.json (ro)"}
# Transcript lines left out (prefixes of the raw JSON line). pi --mode json streams every delta as a `message_update`
# (or `tool_execution_update`) event that repeats the whole message (tool output) so far: quadratic in its length,
# hundreds of MB over a long attempt. The complete messages are in the message_end / tool_execution_end events, as
# Claude Code's stream-json (without partial messages) and codex's item.completed events record them.
TRANSCRIPT_DROP = {"pi": (b'{"type":"message_update"', b'{"type":"tool_execution_update"')}


class SandboxError(HarnessError):
    pass


class AgentTimeout(subprocess.TimeoutExpired):
    """The agent's wall limit ended it in its container (run_in_container): a TimeoutExpired that carries the
    container's record (`agent_sandbox`: its allowlist, proxy, auth and limits), so a timed-out attempt records its
    sandbox as any other does. Before L1 (#328) the record went down with the exception and a timeout recorded the
    image alone: 191 rows of the results backup name no allowlist, every one of them a timeout."""

    def __init__(self, e: subprocess.TimeoutExpired, agent_sandbox: dict):
        super().__init__(e.cmd, e.timeout, e.output, e.stderr)
        self.agent_sandbox = agent_sandbox


def prefix() -> str:
    return os.environ.get(PREFIX_ENV) or PREFIX


def proxy_name() -> str:
    return os.environ.get(PROXY_ENV) or PROXY_NAME


def _arch() -> str:
    m = platform.machine().lower()
    return {"aarch64": "arm64", "x86_64": "amd64"}.get(m, m)


def agy_bin() -> Path:
    return Path(os.environ.get(AGY_BIN_ENV) or CONFIG_DIR / "agy" / AGY_VERSION / f"linux_{_arch()}" / "agy").expanduser()


def agy_token() -> Path:
    return Path(os.environ.get(AGY_TOKEN_ENV) or Path.home() / AGY_HOME_TOKEN).expanduser()


def pi_version() -> str:
    return json.loads(PI_PACKAGE.read_text())["dependencies"]["@mariozechner/pi-coding-agent"]


def pi_dir() -> Path:
    return Path(os.environ.get(PI_DIR_ENV) or CONFIG_DIR / "pi" / pi_version()).expanduser()


def openrouter_api_key(environ=None) -> str | None:
    """The OpenRouter key: OPENROUTER_API_KEY, else the first line of EIPBENCH_OPENROUTER_KEY_FILE (default
    ~/.config/eip-bench/openrouter.key)."""
    environ = os.environ if environ is None else environ
    if (environ.get(OPENROUTER_KEY) or "").strip():
        return environ[OPENROUTER_KEY].strip()
    try:
        lines = Path(environ.get(OPENROUTER_KEY_FILE_ENV) or OPENROUTER_KEY_FILE).expanduser().read_text().splitlines()
    except OSError:
        return None
    return (lines[0].strip() if lines else "") or None


def ef_api_key(environ=None) -> str | None:
    """The EF LiteLLM key: EF_API_KEY, else the EF_API_KEY= line of EIPBENCH_EF_ENV (default ~/.config/ef/env)."""
    environ = os.environ if environ is None else environ
    if (environ.get(EF_KEY) or "").strip():
        return environ[EF_KEY].strip()
    try:
        lines = Path(environ.get(EF_ENV_FILE_ENV) or EF_ENV_FILE).expanduser().read_text().splitlines()
    except OSError:
        return None
    for ln in lines:
        k, sep, v = ln.strip().removeprefix("export ").partition("=")
        if sep and k.strip() == EF_KEY:
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                v = v[1:-1]
            return v or None
    return None


def harness_mounts(harness: str) -> dict[str, str]:
    """Read-only mounts (host path -> container path) a harness's agent CLI needs beyond the image (Claude Code and
    Codex are installed in it). Raises SandboxError when one is missing: fail before anything is created."""
    if harness == "antigravity":
        b = agy_bin()
        if not b.is_file():
            raise SandboxError(f"agent sandbox: no agy binary at {b}: put the Linux `agy` {AGY_VERSION} there (from "
                               f"Google's updater manifest) or point {AGY_BIN_ENV} at it")
        return {str(b.resolve()): AGY_BIN_IN, str(agy_token().resolve()): AGY_TOKEN_IN}
    if harness == "pi":
        d = pi_dir()
        if not (d / "node_modules" / ".bin" / "pi").exists():
            raise SandboxError(f"agent sandbox: no pi package at {d}: run sandbox/build-pi.sh (or point {PI_DIR_ENV} "
                               "at its output)")
        return {str(d.resolve()): PI_IN, str(PI_MODELS): PI_MODELS_IN}
    return {}


def agent_cli(harness: str) -> dict:
    """Provenance of a mounted agent CLI (result.json `agent_sandbox.agent_cli`); {} for the CLIs in the image."""
    if harness == "antigravity":   # the version: manifest.json next to the binary (as downloaded), else the default's
        b, h = agy_bin(), hashlib.sha256()
        try:
            version = json.loads((b.parent / "manifest.json").read_text()).get("version")
        except (OSError, ValueError, AttributeError):
            version = None if os.environ.get(AGY_BIN_ENV) else AGY_VERSION
        try:
            with open(b, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        except OSError:
            return {"name": "agy", "version": version, "path": str(b)}
        return {"name": "agy", "version": version, "path": str(b), "sha256": h.hexdigest()}
    if harness == "pi":
        d = pi_dir()
        try:
            v = json.loads((d / "node_modules" / "@mariozechner" / "pi-coding-agent" / "package.json").read_text())["version"]
        except (OSError, ValueError, KeyError):
            v = None
        return {"name": "pi", "version": v, "path": str(d)}
    return {}


def mode() -> str:
    m = os.environ.get(MODE_ENV, DEFAULT_MODE).strip().lower() or DEFAULT_MODE
    if m not in MODES:
        raise SystemExit(f"{MODE_ENV}={m!r}: expected one of {MODES}")
    return m


IMAGE = "eipbench/agent:v2"   # v2: + offline Prysm codegen (prysm-gen, sandbox/agent/Dockerfile)
IMAGE_ENV = "EIPBENCH_AGENT_IMAGE"   # set by the attempt for a client with its own toolchain image (Client.agent_image)
PROXY_IMAGE = "eipbench/agent-proxy:latest"
DOCKER = "docker"


def image() -> str:
    return os.environ.get(IMAGE_ENV) or IMAGE


def proxy_image() -> str:
    return os.environ.get(PROXY_IMAGE_ENV) or PROXY_IMAGE


CPUS_ENV = "EIPBENCH_AGENT_CPUS"
MEMORY_ENV = "EIPBENCH_AGENT_MEMORY"


@dataclass(frozen=True)
class Limits:
    """An agent container's CPUs (docker --cpus), memory (--memory, and --memory-swap: no swap) and pids, recorded in
    result.json `agent_sandbox` (`record`): by default config.AGENT_LIMITS, one for every agent. `env`: the
    EIPBENCH_AGENT_CPUS / _MEMORY values that replaced the repo's (attempt_limits, strict mode off)."""
    cpus: str = AGENT_LIMITS["cpus"]
    memory: str = AGENT_LIMITS["memory"]
    pids: int = 4096
    env: dict | None = None

    @property
    def jobs(self) -> int:
        """The build jobs the CPUs run at once (CARGO_BUILD_JOBS in the container)."""
        return max(1, math.ceil(limit_value("cpus", self.cpus) or 1))

    def record(self) -> dict:
        """result.json `agent_sandbox`: the limits that applied, the repo's (`limits_repo`), and the environment
        values that replaced the repo's (`limits_env`, only when some did)."""
        return {"cpus": self.cpus, "memory": self.memory, "pids": self.pids, "limits_repo": dict(AGENT_LIMITS),
                **({"limits_env": self.env} if self.env else {})}


def attempt_limits() -> Limits:
    """The container limits of an agent: the repo's (config.AGENT_LIMITS), the same for every client, task and model.
    EIPBENCH_AGENT_CPUS / EIPBENCH_AGENT_MEMORY replace a repo value only with strict mode off (provenance.strict,
    EIPBENCH_REQUIRE_CLEAN=0, development only), and result.json then records the value that replaced it
    (`limits_env`). In strict mode, the default, one that differs from the repo's value is a SandboxError, raised before
    anything starts. One equal to the repo's value changes nothing, and one docker would not take is a SandboxError in
    any mode. Issue #322: the retired ops scripts set 2 to 8 CPUs and 8g to 32g through these variables, by bucket and
    by model."""
    env = {}
    for key, var in (("cpus", CPUS_ENV), ("memory", MEMORY_ENV)):
        v = os.environ.get(var, "").strip()
        if not v:
            continue
        if limit_value(key, v) is None:
            raise SandboxError(f"{var}={v!r}: an agent's {key} must be a positive CPU count or a memory size of at "
                               "least 1g (config.limit_value)")
        if limit_value(key, v) != limit_value(key, AGENT_LIMITS[key]):
            env[key] = v
    if env:
        from .provenance import STRICT_OFF_HINT, strict
        if strict():
            over = " and ".join(f"{CPUS_ENV if k == 'cpus' else MEMORY_ENV}={v}" for k, v in env.items())
            raise SandboxError(f"strict mode: refusing {over}: every agent gets {AGENT_LIMITS['cpus']} CPUs and "
                               f"{AGENT_LIMITS['memory']} (config.AGENT_LIMITS), the same for every client, task and "
                               f"model. Unset the variable ({STRICT_OFF_HINT}).")
    return Limits(env.get("cpus", AGENT_LIMITS["cpus"]), env.get("memory", AGENT_LIMITS["memory"]), env=env or None)


def docker_capacity() -> tuple[float, int] | None:
    """(CPUs, memory bytes) of the Docker daemon's VM (`docker info`), None when Docker does not say."""
    try:
        n, mem = _docker("info", "--format", "{{.NCPU}} {{.MemTotal}}", timeout=60).stdout.split()
        return float(n), int(mem)
    except (SandboxError, OSError, ValueError):
        return None


def check_limits() -> list[str]:
    """Problems with the agents' container limits (benchmark preflight: fail before any agent): an environment override
    that strict mode refuses (attempt_limits), and limits the Docker VM cannot give one agent (docker refuses more CPUs
    than the VM has, and a memory limit above the VM's is none: the VM, not the container, runs out). Agents that run in
    parallel need more than that, which no check can tell from here. An override with strict mode off goes through with
    a note on stderr: each attempt's result.json records it."""
    try:
        lim = attempt_limits()
    except SandboxError as e:
        return [str(e)]
    errs = []
    if cap := docker_capacity():
        if limit_value("cpus", lim.cpus) > cap[0]:
            errs.append(f"agent sandbox: an agent gets {lim.cpus} CPUs but the Docker VM has {cap[0]:g}: give the VM "
                        "more CPUs (config.AGENT_LIMITS)")
        if limit_value("memory", lim.memory) > cap[1]:
            errs.append(f"agent sandbox: an agent gets {lim.memory} of memory but the Docker VM has "
                        f"{cap[1] / 2**30:.1f} GiB: give the VM more memory (config.AGENT_LIMITS)")
    if lim.env:
        print(f"[agent limits] {CPUS_ENV} / {MEMORY_ENV} replace the repo's limits {AGENT_LIMITS} with {lim.env} for "
              "every agent of this run: each attempt's result.json records it (limits_env)",
              file=sys.stderr, flush=True)
    return errs


def allowlist_file(harness: str) -> Path:
    return SANDBOX / "agent-proxy" / f"allowlist.{harness}"


def allowlist(harness: str) -> list[str]:
    """The hosts a harness's agent containers may reach (anchored EREs on the host name, tinyproxy's filter):
    sandbox/agent-proxy/allowlist.<harness>; [] when it has none."""
    if not re.fullmatch(r"[a-z][a-z0-9]*", harness or ""):
        return []
    try:
        lines = allowlist_file(harness).read_text().splitlines()
    except OSError:
        return []
    return [x.strip() for x in lines if x.strip() and not x.strip().startswith("#")]


@dataclass(frozen=True)
class Proxy:
    """The allowlist proxy of one harness's agent containers (harness_proxy): container `name`, from `image`, with
    `hosts` mounted as its list."""
    harness: str
    hosts: tuple[str, ...]
    image: str
    name: str

    @property
    def text(self) -> str:
        return "".join(h + "\n" for h in self.hosts)


def harness_proxy(harness: str) -> Proxy:
    """The proxy of `harness`'s agent containers: <proxy_name()>-<harness>-<hash of the image and the list>. A changed
    list (or image) is a new proxy for new attempts; the old one keeps serving the attempts started before. Raises
    SandboxError when the harness has no list (its agents would reach nothing): fail before anything is created."""
    hosts = tuple(allowlist(harness))
    if not hosts:
        raise SandboxError(f"agent sandbox: no allowlist for harness {harness!r} ({allowlist_file(harness)})")
    img = proxy_image()
    h = hashlib.sha256((img + "\n" + "".join(x + "\n" for x in hosts)).encode()).hexdigest()[:10]
    return Proxy(harness, hosts, img, f"{proxy_name()}-{harness}-{h}")


TOKEN_EXCLUDE_ENV = "EIPBENCH_CLAUDE_TOKEN_EXCLUDE"   # pool token ids (comma list) an attempt must not use: the sub
#                                                       whose limit ended the segment a resumed attempt continues


def _pool_tokens(model: str | None = None, pool: Path | None = None) -> list[tuple[float, str, Path]]:
    """(last use, name, file) of the pool tokens that may run `model` (less those in EIPBENCH_CLAUDE_TOKEN_EXCLUDE)."""
    pool = TOKEN_POOL if pool is None else pool
    out = []
    if not pool.is_dir():
        return out
    exclude = {x.strip() for x in os.environ.get(TOKEN_EXCLUDE_ENV, "").split(",") if x.strip()}
    for t in sorted(pool.glob("*.token")):
        try:
            if t.stem in exclude or t.stem[:8] in exclude or not t.read_text().strip():
                continue
            no = t.with_suffix(".no")
            if model and no.is_file() and model in no.read_text().split():
                continue
            used = t.with_suffix(".used")
            out.append((used.stat().st_mtime if used.exists() else 0.0, t.name, t))
        except OSError:
            continue
    return out


def pick_claude_token(model: str | None = None, pool: Path | None = None) -> Path | None:
    """The pool token a new attempt uses: the least recently used one that may run `model` (its .used marker is
    touched); None when the pool has none."""
    c = _pool_tokens(model, pool)
    if not c:
        return None
    t = min(c)[2]
    try:
        t.with_suffix(".used").touch()
    except OSError:
        pass
    return t


# Codex's model API follows its login: a ChatGPT login is served by the ChatGPT backend, an API key by the OpenAI API
# (both hosts are on allowlist.codex). attempt.provider_record records the route.
CODEX_BASE_URLS = {"chatgpt": "https://chatgpt.com/backend-api/codex", "api_key": "https://api.openai.com/v1"}
# auth.json `auth_mode` (codex's AuthMode, lower-cased) -> codex_login
CODEX_LOGINS = {"chatgpt": "chatgpt", "chatgptauthtokens": "chatgpt", "apikey": "api_key", "api_key": "api_key"}


def codex_login(environ=None) -> str | None:
    """How the agent's codex logs in (auth_env: ~/.codex/auth.json, mounted, else OPENAI_API_KEY): "chatgpt" or
    "api_key" from auth.json's `auth_mode` (another mode by its own name), else from which credential it holds
    (account tokens: "chatgpt", a key: "api_key"). OPENAI_API_KEY alone is "api_key". None without credentials. Reads
    which fields are set and the mode's name, never a credential."""
    environ = os.environ if environ is None else environ
    if not CODEX_AUTH.is_file():
        return "api_key" if environ.get("OPENAI_API_KEY") else None
    try:
        d = json.loads(CODEX_AUTH.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict):
        return None
    mode = d.get("auth_mode")
    if isinstance(mode, str) and re.fullmatch(r"[A-Za-z_]{1,40}", mode):
        return CODEX_LOGINS.get(mode.lower(), mode)
    return "chatgpt" if d.get("tokens") else "api_key" if d.get("OPENAI_API_KEY") else None


def auth_env(harness: str, environ=None, model: str | None = None) -> dict[str, str]:
    """Credentials to pass into the container (name -> value). Raises SandboxError when there are none."""
    environ = os.environ if environ is None else environ
    if harness == "claude":
        if pt := _pool_tokens(model):
            return {"CLAUDE_CODE_OAUTH_TOKEN": min(pt)[2].read_text().strip()}
        tf = TOKEN_FILE
        if tf.is_file() and tf.read_text().strip():
            return {"CLAUDE_CODE_OAUTH_TOKEN": tf.read_text().strip()}
        if environ.get("ANTHROPIC_API_KEY"):
            return {"ANTHROPIC_API_KEY": environ["ANTHROPIC_API_KEY"]}
        raise SandboxError(f"agent sandbox (docker): no Claude credentials. Put a long-lived token from `claude setup-token` in "
                           f"{tf} (chmod 600), or set ANTHROPIC_API_KEY; or run with --agent-sandbox host.")
    if harness == "codex":
        if CODEX_AUTH.is_file():
            return {}
        if environ.get("OPENAI_API_KEY"):
            return {"OPENAI_API_KEY": environ["OPENAI_API_KEY"]}
        raise SandboxError(f"agent sandbox (docker): no Codex credentials ({CODEX_AUTH} or OPENAI_API_KEY); "
                           "or run with --agent-sandbox host.")
    if harness == "antigravity":    # a file, mounted (harness_mounts): no variable
        tf = agy_token()
        if tf.is_file() and tf.stat().st_size:
            return {}
        raise SandboxError(f"agent sandbox (docker): no Antigravity login at {tf}: sign in with `agy` (it writes "
                           f"~/{AGY_HOME_TOKEN}) or point {AGY_TOKEN_ENV} at that file.")
    if harness == "pi":
        from .effort import pi_provider
        prov = pi_provider(model) if model else None
        if prov == "openrouter":
            if key := openrouter_api_key(environ):
                return {OPENROUTER_KEY: key}
            raise SandboxError(f"agent sandbox (docker): no OpenRouter key for pi model {model}: set {OPENROUTER_KEY}, "
                               f"or put the key in {environ.get(OPENROUTER_KEY_FILE_ENV) or OPENROUTER_KEY_FILE} "
                               f"({OPENROUTER_KEY_FILE_ENV}, chmod 600).")
        if prov not in (None, "ef"):   # a local provider (oMLX, 2026-12-04): no key
            return {}
        if key := ef_api_key(environ):
            return {EF_KEY: key}
        raise SandboxError(f"agent sandbox (docker): no EF API key for pi: set {EF_KEY}, or put {EF_KEY}=... in "
                           f"{environ.get(EF_ENV_FILE_ENV) or EF_ENV_FILE} ({EF_ENV_FILE_ENV}).")
    raise SandboxError(f"agent sandbox: unknown harness {harness!r}")


# Read-only / idempotent docker calls that are safe to repeat when the daemon stalls (Docker Desktop under heavy load
# stopped answering `inspect` / `rm` for minutes while big agent containers were removed: v2 run, 2026-11-17).
_RETRY_SAFE = {"inspect", "image", "rm", "network", "ps", "version"}
DOCKER_TRIES = 4


def _docker(*a: str, check: bool = False, env: dict | None = None, timeout: float = 120) -> subprocess.CompletedProcess:
    """A docker CLI call. A call that does not answer within `timeout` is repeated (idempotent subcommands only, up to
    DOCKER_TRIES times) and then raises SandboxError (infra), never subprocess.TimeoutExpired: callers read that one
    as the AGENT's timeout (run_agent), which turned a stalled daemon into a lost attempt."""
    tries = DOCKER_TRIES if a and a[0] in _RETRY_SAFE else 1
    for i in range(tries):
        try:
            return subprocess.run([DOCKER, *a], capture_output=True, text=True,
                                  check=check, env=env, timeout=timeout)
        except subprocess.TimeoutExpired:
            if i + 1 < tries:
                time.sleep(10)
    raise SandboxError(f"docker {' '.join(a[:2])} did not answer within {timeout:.0f}s ({tries} tries): Docker daemon stalled")


def image_info(img: str | None = None) -> dict:
    img = img or image()
    try:
        r = _docker("image", "inspect", img)
    except SandboxError:   # provenance only: a stalled daemon must not cost the attempt its result.json
        return {}
    if r.returncode:
        return {}
    d = json.loads(r.stdout)[0]
    return {"image": img, "image_id": d.get("Id"), "repo_digests": d.get("RepoDigests") or [],
            "labels": {k: v for k, v in ((d.get("Config") or {}).get("Labels") or {}).items() if k.startswith(LABEL)}}


def check_image(img: str) -> list[str]:
    """Problems with agent image `img`: missing, or built for another uid than this harness user's."""
    info = image_info(img)
    if not info:
        return [f"agent sandbox: image {img} missing: build it (sandbox/build-agent.sh, a client's sandbox/<client>/ "
                "build script)"]
    uid = info["labels"].get(f"{LABEL}.uid")
    if uid is not None and uid != str(os.getuid()):
        return [f"agent sandbox: {img} was built for uid {uid}, this user is {os.getuid()}: rebuild it here so the "
                "agent's files stay owned by the harness user"]
    return []


def check_ready(harness: str, model: str | None = None) -> list[str]:
    """Problems that would stop a sandboxed agent from starting (benchmark preflight: fail before any agent)."""
    errs = []
    try:
        auth_env(harness, model=model)
    except SandboxError as e:
        errs.append(str(e))
    try:
        harness_mounts(harness)
    except SandboxError as e:
        errs.append(str(e))
    try:
        harness_proxy(harness)
    except SandboxError as e:
        errs.append(str(e))
    if _docker("version", "--format", "{{.Server.Version}}").returncode:
        return errs + ["agent sandbox (docker): Docker is not reachable"]
    errs += check_image(image())
    if not image_info(proxy_image()):
        errs.append(f"agent sandbox: proxy image {proxy_image()} missing: run sandbox/build-agent.sh")
    # every attempt needs its own network: check that Docker can still allocate one (and has headroom for a run)
    cleanup_stale(max_age_s=0)
    probe = [f"eipbench-agent-probe-{os.getpid()}-{i}" for i in range(24)]
    made = []
    try:
        for n in probe:
            if _docker("network", "create", "--internal", n).returncode:
                errs.append(f"agent sandbox: Docker could create only {len(made)} of {len(probe)} networks (address "
                            "pools exhausted?): remove unused networks or set daemon default-address-pools "
                            "(e.g. base 10.128.0.0/9, size 24)")
                break
            made.append(n)
    finally:
        for n in made:
            _docker("network", "rm", n)
    return errs


def _proxy_list_file(p: Proxy) -> Path:
    """The list proxy `p` mounts: PROXY_DIR/<its name>.allowlist (the name holds the hash of the content), world-
    readable (the image's tinyproxy user reads it) and kept: Docker mounts it again whenever it restarts the proxy."""
    f = PROXY_DIR / f"{p.name}.allowlist"
    try:
        if f.read_text() == p.text:
            return f
    except OSError:
        pass
    PROXY_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PROXY_DIR / f".{p.name}.{os.getpid()}.tmp"
    tmp.write_text(p.text)
    tmp.chmod(0o644)
    tmp.replace(f)
    return f


def ensure_proxy(p: Proxy) -> None:
    """Proxy `p` (harness_proxy) running on the egress network, its harness's list mounted over the image's empty one
    (idempotent; safe against concurrent harness processes). Proxies of other lists are left alone: they keep serving
    the attempts started before."""
    if _docker("network", "inspect", EGRESS_NET).returncode:
        _docker("network", "create", "--label", LABEL, EGRESS_NET)
    r = _docker("inspect", "-f", "{{.State.Running}}", p.name)
    if r.returncode == 0 and r.stdout.strip() == "true":
        return
    if r.returncode == 0:
        _docker("rm", "-f", p.name)
    src = _proxy_list_file(p)
    c = _docker("run", "-d", "--name", p.name, "--label", LABEL, "--label", f"{LABEL}.harness={p.harness}",
                "--restart", "unless-stopped", "--network", EGRESS_NET,
                "--memory", "512m", "--cpus", "1", "--pids-limit", "1024", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges",
                "--mount", f"type=bind,source={src},target={PROXY_ALLOWLIST_IN},readonly", p.image)
    if c.returncode and "already in use" not in c.stderr:
        raise SandboxError(f"agent proxy {p.name} failed to start: {c.stderr.strip()[-300:]}")
    for _ in range(50):
        r = _docker("inspect", "-f", "{{.State.Running}}", p.name)
        if r.stdout.strip() == "true":
            return
        time.sleep(0.2)
    raise SandboxError(f"agent proxy {p.name} is not running")


def _network_proxies(d: dict) -> list[str]:
    """The proxies to disconnect from attempt network `d` (its `docker network inspect`) before it is removed: the one
    its label names and every container still attached to it."""
    names = [(d.get("Labels") or {}).get(f"{LABEL}.proxy")]
    names += [c.get("Name") for c in (d.get("Containers") or {}).values() if isinstance(c, dict)]
    return [n for n in dict.fromkeys(names) if n]


def _parse_docker_timestamp(ts: str) -> float:
    """Parse Docker's RFC3339 UTC timestamp (with optional nanoseconds) to POSIX seconds without DST skew."""
    cleaned = re.sub(r"(\.\d{6})\d+", r"\1", ts.strip()).replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _cleanup_secret_files(prefix: str) -> None:
    if not prefix or not SECRETS_DIR.is_dir():
        return
    for f in SECRETS_DIR.glob(f"{prefix}-*"):
        try:
            f.unlink(missing_ok=True)
        except OSError:
            pass


def cleanup_stale(max_age_s: float = 600) -> list[str]:
    """Remove per-attempt networks (and their containers) left by a harness that died: label LABEL, older than
    max_age_s, no running agent container."""
    gone = []
    r = _docker("network", "ls", "--filter", f"label={LABEL}.attempt", "--format", "{{.Name}}")
    for net in r.stdout.split():
        ins = _docker("network", "inspect", net)
        if ins.returncode:
            continue
        d = json.loads(ins.stdout)[0]
        ctr = (d.get("Labels") or {}).get(f"{LABEL}.container", "")
        try:
            created = _parse_docker_timestamp(d["Created"])
        except (KeyError, ValueError):
            created = 0.0
        alive = _docker("inspect", "-f", "{{.State.Running}}", ctr).stdout.strip() == "true" if ctr else False
        if not alive and time.time() - created > max_age_s:
            if ctr:
                _docker("rm", "-f", ctr)
                _cleanup_secret_files(ctr)
            for p in _network_proxies(d):
                _docker("network", "disconnect", "-f", net, p)
            _docker("network", "rm", net)
            gone.append(net)
    return gone


def _safe(run_name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in run_name)[:40]


def assert_gone(run_name: str) -> None:
    """Called before the hidden fixtures are moved into the run dir: no agent container of this run may still exist
    (the run dir is its bind mount). Raises SandboxError otherwise (a harness failure).

    Matches the per-attempt `LABEL.run` label (the FULL run name), not a container-name prefix: `_safe` truncates
    the name to 40 chars, so two concurrent attempts of the same task that share a 40-char prefix would otherwise let
    one attempt tear down the other's live container (issue #15 item 14)."""
    if mode() != "docker":
        return
    r = _docker("ps", "-a", "--filter", f"label={LABEL}.run={run_name}", "--format", "{{.Names}}")
    if r.returncode or r.stdout.strip():
        for n in r.stdout.split():
            _docker("rm", "-f", n)
        raise SandboxError(f"agent container still present before hidden fixtures were installed: {r.stdout.strip() or r.stderr.strip()}")


def remove_run(run_name: str) -> list[str]:
    """Remove every agent container and network of run `run_name` (label LABEL.run), e.g. after its attempt process
    was killed before its own cleanup. Returns the removed names."""
    gone: list[str] = []
    try:
        r = _docker("ps", "-a", "--filter", f"label={LABEL}.run={run_name}", "--format", "{{.Names}}")
        for c in r.stdout.split():
            _docker("rm", "-f", c)
            _cleanup_secret_files(c)
            gone.append(c)
        r = _docker("network", "ls", "-q", "--filter", f"label={LABEL}.run={run_name}")
        for n in r.stdout.split():
            ins = _docker("network", "inspect", n)
            try:
                d = json.loads(ins.stdout)[0] if ins.returncode == 0 else {}
            except (ValueError, IndexError, TypeError):
                d = {}
            for p in _network_proxies(d if isinstance(d, dict) else {}):
                _docker("network", "disconnect", "-f", n, p)
            _docker("network", "rm", n)
            gone.append(n)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return gone


class AgentContainer:
    """One sandboxed agent attempt. Use as a context manager, or start() / remove()."""

    def __init__(self, run_name: str, mounts: list[Path], harness: str = "claude", lifetime_s: float = 3600 + GRACE_S,
                 limits: Limits | None = None, img: str | None = None, ro_mounts: dict[str, str] | None = None,
                 model: str | None = None, codex_sessions: Path | None = None):
        self.name = f"{prefix()}{_safe(run_name)}-{secrets.token_hex(3)}"
        self.run_name = run_name             # label {LABEL}.run: remove_run() finds the container after a killed attempt
        self.net = f"{self.name}-net"
        # Codex: the run's session dir (mounted at its own path, linked as ~/.codex/sessions): the rollout outlives the
        # container, so a later segment of the attempt continues the session (`codex exec resume`)
        self.codex_sessions = Path(codex_sessions).resolve() if codex_sessions and harness == "codex" else None
        self.mounts = sorted({Path(m).resolve() for m in mounts} | ({self.codex_sessions} if self.codex_sessions else set()))
        self.harness = harness
        self.proxy = harness_proxy(harness)  # its harness's proxy, the only other member of its network
        self.lifetime_s = int(lifetime_s)
        self.limits = limits or Limits()   # the repo's (attempt_limits), passed by run_in_container
        self.image = img or image()
        self.ro_mounts = dict(ro_mounts or {})
        if harness == "codex" and CODEX_AUTH.is_file():
            self.ro_mounts.setdefault(str(CODEX_AUTH), CODEX_AUTH_IN)
        self.pool_token = pick_claude_token(model) if harness == "claude" else None   # several subs per host
        self.auth = ({"CLAUDE_CODE_OAUTH_TOKEN": self.pool_token.read_text().strip()} if self.pool_token
                     else auth_env(harness, model=model))        # fail fast, before anything is created
        for src, dst in harness_mounts(harness).items():
            self.ro_mounts.setdefault(src, dst)
        tf = self.pool_token or TOKEN_FILE
        self._tmp_secrets: list[Path] = []
        self.secret_files: dict[str, Path] = {    # VAR -> host file, mounted read-only at SECRETS_IN/VAR
            k: tf.resolve() if k == "CLAUDE_CODE_OAUTH_TOKEN" and tf.is_file() else SECRETS_DIR / f"{self.name}.{k}"
            for k in self.auth}
        self.started = False
        self.died: str | None = None         # why the container ended before the harness removed it (infra)
        self.events: list[str] = []

    # --- command construction (pure; unit-tested) ---
    def env(self) -> dict[str, str]:
        """Non-secret environment of the container (secrets: self.secret_files)."""
        proxy = f"http://{PROXY_ALIAS}:{PROXY_PORT}"
        no = "localhost,127.0.0.1,::1"
        return {"HTTPS_PROXY": proxy, "HTTP_PROXY": proxy, "https_proxy": proxy, "http_proxy": proxy,
                "NO_PROXY": no, "no_proxy": no, "TERM": "xterm-256color", "DISABLE_AUTOUPDATER": "1",
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "EIPBENCH_SANDBOX": "docker",
                # cargo runs one job per CPU of the container: Reth's agent image pins 4, which would leave half of
                # the CPUs idle (Go, MSBuild and an unpinned cargo size their jobs from the CPU quota themselves)
                "CARGO_BUILD_JOBS": str(self.limits.jobs)}

    def run_argv(self) -> list[str]:
        a = ["run", "-d", "--rm", "--name", self.name, "--hostname", "agent", "--init",
             "--label", LABEL, "--label", f"{LABEL}.attempt={self.name}", "--label", f"{LABEL}.run={self.run_name}",
             "--network", self.net,
             "--cpus", str(self.limits.cpus), "--memory", self.limits.memory, "--memory-swap", self.limits.memory,
             "--pids-limit", str(self.limits.pids),
             # no core dumps: a crashing test process wrote a 14 GB core file into the mounted workspace (2026-12-05,
             # Nethermind.Merge.Plugin.Test in a Qwen attempt), filling the agent host's disk; scoring never reads one
             "--ulimit", "core=0",
             "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
             "--user", f"{os.getuid()}:{os.getgid()}"]
        for m in self.mounts:
            a += ["--mount", f"type=bind,source={m},target={m}"]
        for src, dst in self.ro_mounts.items():
            a += ["--mount", f"type=bind,source={src},target={dst},readonly"]
        for k, v in self.env().items():
            a += ["-e", f"{k}={v}"]
        for k, f in self.secret_files.items():
            a += ["--mount", f"type=bind,source={f},target={SECRET_TARGETS.get(k, f'{SECRETS_IN}/{k}')},readonly"]
        return a + [self.image, "sleep", str(self.lifetime_s)]

    def exec_argv(self, cmd: list[str], cwd: Path | str, env: dict | None = None) -> list[str]:
        a = [DOCKER, "exec", "-i", "-w", str(cwd)]
        for k, v in (env or {}).items():
            a += ["-e", f"{k}={v}"]
        return a + [self.name, "/bin/sh", "-c", EXPORT_SECRETS, "sh", *cmd]

    # --- lifecycle ---
    def start(self) -> "AgentContainer":
        """Create the network and the container. A Docker call that hangs past START_TIMEOUT_S (a daemon busy with
        image builds and scoring) is retried START_TRIES times, then a SandboxError: never a subprocess.TimeoutExpired,
        which the attempt would take for the AGENT's time limit (a 0-minute "timed out" attempt, scored as the model's)."""
        for i in range(START_TRIES):
            try:
                return self._start_once()
            except subprocess.TimeoutExpired as e:
                why = f"docker {' '.join(map(str, e.cmd[1:3]))} took over {e.timeout:.0f} s"
                self.events.append(f"start_timeout: {why}")
                try:
                    self.remove()     # what the daemon may still have created (network, container)
                except subprocess.TimeoutExpired:
                    pass
                if i + 1 == START_TRIES:
                    raise SandboxError(f"agent container did not start ({START_TRIES} tries; last: {why})") from None
                time.sleep(30)
        raise AssertionError("unreachable")

    def _start_once(self) -> "AgentContainer":
        for m in self.mounts:
            if not m.is_dir():
                raise SandboxError(f"mount {m} is not a directory")
        cleanup_stale()
        ensure_proxy(self.proxy)
        net_args = ("network", "create", "--internal", "--label", f"{LABEL}.attempt={self.name}",
                    "--label", f"{LABEL}.container={self.name}", "--label", f"{LABEL}.run={self.run_name}",
                    "--label", f"{LABEL}.proxy={self.proxy.name}", self.net)
        r = _docker(*net_args, timeout=START_TIMEOUT_S)
        if r.returncode and "address pools" in r.stderr:
            # Docker ran out of subnets (Haiku Small run 6: networks of killed attempts piled up on the ~31 default
            # pools). Free dead attempt networks older than 60 s (leaving concurrently starting attempts untouched).
            cleanup_stale(max_age_s=60)
            r = _docker(*net_args, timeout=START_TIMEOUT_S)
        if r.returncode:
            raise SandboxError(f"network create failed: {r.stderr.strip()[-300:]}")
        try:
            r = _docker("network", "connect", "--alias", PROXY_ALIAS, self.net, self.proxy.name, timeout=START_TIMEOUT_S)
            if r.returncode:
                raise SandboxError(f"proxy connect failed: {r.stderr.strip()[-300:]}")
            for k, f in self.secret_files.items():
                if f.parent == SECRETS_DIR:   # a 0600 file the container reads, removed in remove()
                    SECRETS_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
                    fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                    with os.fdopen(fd, "w") as fh:
                        fh.write(self.auth[k])
                    self._tmp_secrets.append(f)
            r = _docker(*self.run_argv(), timeout=START_TIMEOUT_S)
            if r.returncode:
                raise SandboxError(f"agent container failed to start: {r.stderr.strip()[-400:]}")
            self.started = True
            if self.harness == "codex" and CODEX_AUTH_IN in self.ro_mounts.values():
                _docker("exec", self.name, "sh", "-c", f"mkdir -p ~/.codex && cp {CODEX_AUTH_IN} ~/.codex/auth.json && chmod 600 ~/.codex/auth.json")
            if self.codex_sessions:   # no link: the attempt still runs, it just cannot be resumed (the caller checks)
                r = _docker("exec", self.name, "sh", "-c",
                            f"mkdir -p ~/.codex && ln -sfn {shlex.quote(str(self.codex_sessions))} ~/.codex/sessions")
                if r.returncode:
                    self.events.append(f"codex_sessions_link_failed: {r.stderr.strip()[-200:]}")
            if self.harness in HARNESS_SETUP:
                r = _docker("exec", self.name, "sh", "-c", HARNESS_SETUP[self.harness])
                if r.returncode:
                    raise SandboxError(f"{self.harness} setup in the agent container failed: {r.stderr.strip()[-300:]}")
        except BaseException:
            self.remove()
            raise
        return self

    def state(self) -> dict:
        r = _docker("inspect", "-f", "{{json .State}}", self.name)
        try:
            return json.loads(r.stdout) if r.returncode == 0 else {}
        except json.JSONDecodeError:
            return {}

    def remove(self) -> None:
        st = self.state()
        if st.get("OOMKilled"):
            self.events.append("container_oom_killed")
        if self.started and self.died is None and not st.get("Running"):
            # it should still be running (its lifetime outlasts the agent's time limit): Docker lost it
            self.died = (f"agent container stopped before the harness removed it (exit {st.get('ExitCode')}"
                         f"{', OOM-killed' if st.get('OOMKilled') else ''})" if st else
                         "agent container disappeared before the harness removed it (Docker restart or crash?)")
            self.events.append(f"container_died: {self.died}")
        _docker("rm", "-f", self.name)
        _docker("network", "disconnect", "-f", self.net, self.proxy.name)
        _docker("network", "rm", self.net)
        for f in self._tmp_secrets:
            f.unlink(missing_ok=True)
        self.started = False

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.remove()

    def info(self) -> dict:
        """Recorded in result.json (`agent_sandbox`)."""
        ii = image_info(self.image)
        return {"mode": "docker", "image": self.image, "image_id": ii.get("image_id"),
                "repo_digests": ii.get("repo_digests"), "image_labels": ii.get("labels"),
                "container": self.name, **self.limits.record(),
                "network": "internal + allowlist proxy", "allowlist": list(self.proxy.hosts),
                "mounts": [str(m) for m in self.mounts], "auth": sorted(self.auth) or [AUTH_FILES.get(self.harness, "none")],
                **({"token_pool": self.pool_token.stem[:8]} if getattr(self, "pool_token", None) else {}),
                **({"agent_cli": cli} if (cli := agent_cli(self.harness)) else {}),
                "proxy": self.proxy.name,   # its harness's proxy (the list above, mounted)
                **({"events": self.events} if self.events else {})}


def host_info() -> dict:
    return {"mode": "host"}


def run_in_container(harness: str, cmd: list[str], cwd: Path, mounts: list[Path], transcript: Path, timeout: float,
                     run_name: str, model: str | None = None, env: dict | None = None,
                     append: bool = False, codex_sessions: Path | None = None,
                     limits: Limits | None = None) -> tuple[int, dict]:
    """Run a headless agent (`claude -p`, `codex exec`, `agy -p` or `pi -p`) inside a fresh agent container (stdout =
    JSONL transcript, less the TRANSCRIPT_DROP lines of the harness). For Codex, the container is the sandbox, so Codex's
    own (Landlock/seccomp) sandbox is replaced by --dangerously-bypass-approvals-and-sandbox, and `codex_sessions` (a
    host dir outside the run dir) keeps its session for a resume; pi runs from its mounted package (pi_in_container).
    `limits`: the container's (attempt_limits). Raises AgentTimeout (a TimeoutExpired with the container's record,
    limits included) when the wall limit ends the agent."""
    if not any(Path(cwd).resolve().is_relative_to(Path(m).resolve()) for m in mounts):
        raise SandboxError(f"cwd {cwd} must be inside the mounted workspace {mounts}")
    c = AgentContainer(run_name, mounts, harness=harness, lifetime_s=timeout + GRACE_S, model=model,
                       codex_sessions=codex_sessions, limits=limits)
    c.start()
    inner = codex_in_container(cmd) if harness == "codex" else pi_in_container(cmd) if harness == "pi" else cmd
    timed_out: subprocess.TimeoutExpired | None = None
    try:
        # stdin is /dev/null INSIDE the container: `docker exec -i` with a /dev/null stdin on the host side now and then
        # failed to deliver EOF, so the agent waited on stdin until the wall limit without doing anything (6 codex
        # attempts on 2026-11-17..20, 1-3 h each, scored as empty timeouts)
        argv = c.exec_argv(["sh", "-c", 'exec "$@" < /dev/null', harness] + inner, cwd, env)
        transcript = Path(transcript)
        if transcript.is_symlink():
            transcript.unlink()
        # append: a resumed attempt's segment continues the same transcript (usage sums every message by id)
        fd = os.open(transcript, os.O_WRONLY | os.O_CREAT | (os.O_APPEND if append else os.O_TRUNC) | os.O_NOFOLLOW, 0o644)
        dropped = None
        with os.fdopen(fd, "w") as f:
            try:
                if harness in TRANSCRIPT_DROP:
                    rc, *dropped = _run_filtered(argv, f.buffer, timeout, TRANSCRIPT_DROP[harness])
                else:
                    rc = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                        timeout=timeout).returncode
            except subprocess.TimeoutExpired as e:
                timed_out = e
    finally:
        c.remove()   # first: it notes a container that died under the agent (c.died)
        info = c.info()
    if timed_out is not None:   # the wall limit: the tree is scored as it stands, with the sandbox it ran in
        raise AgentTimeout(timed_out, info) from timed_out
    if dropped:
        info["transcript_dropped"] = {"lines": dropped[0], "bytes": dropped[1]}
    extra = {"agent_sandbox": info}
    if why := c.died or exec_failure(rc, _raw_tail(transcript)):
        extra["infra"] = why
    return rc, extra


def _raw_tail(transcript: Path, n: int = 20) -> str:
    """The last non-JSON lines of a headless agent transcript: what `docker exec` itself printed (the agent's own
    output is inside JSON events, so it cannot fake these)."""
    try:
        lines = Path(transcript).read_text(errors="replace").splitlines()[-200:]
    except OSError:
        return ""
    return "\n".join([ln for ln in lines if ln.strip() and not ln.lstrip().startswith("{")][-n:])


def exec_failure(rc: int | None, docker_output: str = "") -> str | None:
    """Why an agent's `docker exec` ended for the machine, not the model: the exec itself or the agent process died by
    a signal (exit 128+N; negative: the CLI was killed), or the Docker CLI reported a daemon error (No such exec
    instance, Cannot connect to the Docker daemon, ...). None for an ordinary exit."""
    from ..infra import docker_error
    if rc is not None and (rc < 0 or 128 < rc < 160):
        return f"agent process ended by signal {-rc if rc < 0 else rc - 128} (exit {rc})"
    if rc != 0 and (hit := docker_error(docker_output)):
        return f"docker error: {hit}"
    return None


def _run_filtered(argv: list[str], out, timeout: float, drop: tuple[bytes, ...]) -> tuple[int, int, int]:
    """subprocess.run(argv, stdout=out, stderr=STDOUT, timeout=timeout).returncode, without the output lines that start
    with one of `drop` (each kept line written and flushed as it arrives); + the lines and bytes left out. On the
    timeout, the process is killed and TimeoutExpired raised, as subprocess.run does."""
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    n = [0, 0]

    def pump():
        for line in p.stdout:
            if line.startswith(drop):
                n[0] += 1
                n[1] += len(line)
            else:
                out.write(line)
                out.flush()
    t = threading.Thread(target=pump, daemon=True)
    t.start()
    try:
        rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        t.join(30)
        raise
    t.join()
    return rc, n[0], n[1]


def pi_in_container(cmd: list[str]) -> list[str]:
    """`pi ...` -> the mounted package's CLI (the image's node runs it)."""
    return [PI_BIN_IN, *cmd[1:]] if cmd and cmd[0] == "pi" else cmd


def codex_in_container(cmd: list[str]) -> list[str]:
    out, skip = [], False
    for i, x in enumerate(cmd):
        if skip:
            skip = False
            continue
        if x in ("-s", "--sandbox"):
            skip = True
            continue
        out.append(x)
    i = out.index("exec") + 1 if "exec" in out else 1
    if out[i:i + 1] == ["resume"]:   # `codex exec resume [OPTIONS] <thread> <prompt>`: an option of resume itself
        i += 1
    return out[:i] + ["--dangerously-bypass-approvals-and-sandbox"] + out[i:]
