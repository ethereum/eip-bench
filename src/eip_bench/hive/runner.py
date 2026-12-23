"""Candidate geth -> Hive client image -> Hive dev server -> consume (in a container) -> Hive result JSON.

The candidate geth image is the shared, content-addressed one (pair.build.ensure_image; kept). Everything else is per
attempt (tag = attempt id): Hive client image, staging dir, results root, port; `cleanup()` removes all of it. No console scraping: per-test verdicts come from the Hive result JSON written by
the dev server (`summaryResult.pass`), keyed by the pytest node id.

macOS note: client containers are unreachable from the host, so `consume` runs inside a container
(volumes `eipbench-consume-s` = execution-specs copy, `eipbench-consume-venv` = its uv venv) and talks
to the dev server on host.docker.internal (native Linux Docker: mapped to the bridge gateway with --add-host).
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..config import REPO, WORK
from ..config import SPECS as _DEFAULT_SPECS
from ..devnet.image_build import ensure_image
from ..errors import HarnessError
from ..runtime.lifecycle import docker_labels, flock_wait, image_used, popen_group, register, stop_group

HERE = Path(__file__).resolve().parent
CONSUME_IMAGE = "eipbench/consume-dev"
HIVEPROXY_IMAGE = "hive/hiveproxy"   # built by Hive at each dev-server start (vendor/hive internal/libdocker/proxy.go)
HIVE_IMAGES = (HIVEPROXY_IMAGE, CONSUME_IMAGE)   # Hive's own images, whatever the client (a row's provenance)
# Native Linux Docker has no host.docker.internal (Docker Desktop / Colima define it; there the host is the Mac, so
# host-gateway, the VM's bridge, would be wrong): map it to the bridge gateway, where the --dev server listens (0.0.0.0).
HOST_GATEWAY = ["--add-host", "host.docker.internal:host-gateway"] if os.uname().sysname == "Linux" else []
# xdist workers per simulator: rlp/engine restart a client per test (dominant cost), enginex shares clients per pre-alloc group
WORKERS = {"rlp": 8, "engine": 8, "enginex": 4}
# The execution-specs tree whose consume/EEST runs, and the two docker volumes holding its copy and venv: base names set
# by use_specs, suffixed with the tree's pin by ensure_consume_env, so a volume is never rebuilt for
# another pin while a consume of its own pin reads it (worktrees and branches with different pins get their own).
_DEFAULT_VOLS = ("eipbench-consume-s", "eipbench-consume-venv")
SPECS, (VOL_S, VOL_VENV) = _DEFAULT_SPECS, _DEFAULT_VOLS
_VOL_BASE = _DEFAULT_VOLS
VOL_LABEL = "eipbench.keep=consume-env"
DOCKER_TIMEOUT = 300   # one docker CLI call (ps / rm / rmi / run of a short helper)
SPECS_PIN: str | None = None   # set by use_specs(): the tree is a plain archive (no .git), its pin is the verified Git tree id


def _run(cmd, **kw) -> subprocess.CompletedProcess:
    kw.setdefault("timeout", DOCKER_TIMEOUT)   # a wedged docker daemon must not hang the component
    return subprocess.run(cmd, text=True, capture_output=True, **kw)


def _quiet(cmd) -> str:
    """A cleanup docker call: never raises (a leftover is removed by the component's sweep)."""
    try:
        return _run(cmd, timeout=120).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


HIVE_STARTS = 5           # dev-server starts when its image build races another process on the Docker daemon
RACE_BACKOFF_S = 15       # x the start number, between those starts
START_LOCK_WAIT_S = 7200  # wait for the host-wide dev-server start lock


def image_build_raced(log: str) -> bool:
    """Hive exited because one of its image builds failed (hive logs "image build failed"): on a passed gate the
    candidate image already built, so this is the Docker daemon (a concurrent prune / build), never the candidate."""
    return "image build failed" in log


def nocache_pattern(client_image: str) -> str:
    """hive --docker.nocache regexp: this dev server's own images (hiveproxy and the attempt's client image)."""
    return "^hive/hiveproxy|^" + re.escape(client_image.rsplit(":", 1)[0])


def hive_bin() -> Path:
    """The hive binary of this checkout: $EIPBENCH_WORK/bin/<name of its Hive base tree>, e.g.
    bin/hive-e1ad81006c63+73cc16259abc, which sandbox/build-hive.sh builds from that tree (upstream at config.HIVE_PIN +
    config.HIVE_PATCHES: HIVE_EIPBENCH_CLIENT_MEMORY support, the hiveproxy image's base images pinned by digest). The
    tree's name holds the pin and the patch hash, so checkouts with other Hive bases on one host each run their own
    binary: with a single bin/hive, a second checkout (a rescore checkout next to a deploy) silently replaced the first
    one's (audit L4, #339)."""
    from ..workspace.base_trees import hive_tree
    return WORK / "bin" / hive_tree().name


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _proxies() -> set[str]:
    r = _run(["docker", "ps", "-a", "--filter", "name=hive-proxy", "--format", "{{.Names}}"], timeout=120)
    if r.returncode:
        raise HarnessError(f"docker ps: {r.stderr[-500:]}")
    return set(r.stdout.split())


@dataclass
class CandidateClient:
    tag: str
    cand_image: str          # the shared, cached candidate geth image (pair.build.ensure_image): never removed here
    port: int
    stage: Path
    results_root: Path
    proc: subprocess.Popen | None = None
    build_seconds: float = 0.0
    log: Path | None = None
    proxies: list[str] = field(default_factory=list)
    client: str = "go-ethereum"   # the Hive client definition (vendor/hive/clients/<client>)

    @property
    def client_image(self) -> str:
        return f"hive/clients/{self.client}_{self.tag}:latest"

    @property
    def client_suffix(self) -> str:
        return f"-{self.client}_{self.tag}"

    def cleanup(self) -> None:
        if self.proc:   # the dev server's whole process group: SIGTERM (Hive removes its containers), then SIGKILL
            stop_group(self.proc, 30)
        for name in self.proxies:
            _quiet(["docker", "rm", "-f", name])
        # client containers Hive left behind (a consume cut by its timeout, setup failures): they used to leak for hours
        # (hive-client-go-ethereum_att-...-s1-t84-..., Haiku Small run 1) and eat the VM's CPU and memory
        left = _quiet(["docker", "ps", "-aq", "--filter", f"name=hive-client-{self.client}_{self.tag}"]).split()
        if left:
            _quiet(["docker", "rm", "-f", *left])
        _quiet(["docker", "rmi", "-f", self.client_image])
        shutil.rmtree(self.stage, ignore_errors=True)
        shutil.rmtree(self.results_root, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.cleanup()


def build_candidate(src: Path, tag: str, *, memory_bytes: int, client: str = "go-ethereum",
                    image=None, dockerfile_local: Path = HERE / "Dockerfile.local",
                    hive_patches: tuple[str, ...] = ()) -> CandidateClient:
    """Build `src` (a client tree, default go-ethereum) into a Hive client image tagged for this attempt and start a Hive
    dev server on a free port using it. Returns once the API answers. Caller must `cleanup()`. Every client container is
    capped at `memory_bytes` (memory = memory+swap) via the hive fork's HIVE_EIPBENCH_CLIENT_MEMORY.
    Another EL client (eip_bench.clients adapters): `client` = its Hive client definition (vendor/hive/clients/<client>,
    with patches/hive/<hive_patches>.patch on top of config.HIVE_PATCHES); its candidate image is `image(src)` when
    given, else pair.build.ensure_image("geth", src); `dockerfile_local` = its Dockerfile.local template
    (`__CAND_IMAGE__` = the candidate image). The defaults are geth's.
    Raises CandidateBuildError when the tree does not compile, HarnessError for every other failure."""
    t0 = time.time()
    tag = re.sub(r"[^a-z0-9_.-]", "-", tag.lower())
    if image is None:
        cand_image, _, _ = ensure_image("geth", src)     # 1. client binary image (shared with the full node and the devnet)
    else:
        cand_image = image(src)
    stage = Path(tempfile.mkdtemp(prefix=f"hive-{tag}-"))
    results = Path(tempfile.mkdtemp(prefix=f"hive-res-{tag}-"))
    c = CandidateClient(tag, cand_image, 0, stage, results, client=client)   # port chosen under the start lock
    # what a killed worker would leave (the component sweep): Hive's client containers and the per-attempt client image
    register("name_filter", f"hive-client-{client}_{tag}")
    register("image", c.client_image)
    try:
        # 2. Hive inventory in the staging dir (Hive reads clients/ + simulators/ from CWD).
        cdir = stage / "clients" / client
        from ..workspace.base_trees import hive_tree, vendor_tree
        if hive_patches:
            from ..config import HIVE_PATCHES, HIVE_PIN
            htree = vendor_tree("hive", HIVE_PIN, (*HIVE_PATCHES, *hive_patches))
        else:
            htree = hive_tree()
        shutil.copytree(htree / "clients" / client, cdir, ignore=shutil.ignore_patterns(client, "Dockerfile.local"))
        (cdir / "Dockerfile.local").write_text(Path(dockerfile_local).read_text().replace("__CAND_IMAGE__", c.cand_image))
        (stage / "simulators").mkdir()
        (stage / "local.yaml").write_text(f"- client: {client}\n  nametag: {tag}\n  dockerfile: local\n")
        # 3. dev server. Port choice, start, readiness and the hive-proxy snapshot run under a host-wide lock: with
        # several scoring processes (parallel workers) the proxy diff used to pick up another process's hive-proxy
        # (and remove it at cleanup, cutting that process's consume off: "Error connecting to hive simulator", Haiku
        # Small run 1, s12), and a port chosen long before hive bound it could be taken by another dev server.
        c.log = stage / "hive.log"
        from ..runtime.preflight import pin_docker_host
        pin_docker_host()   # Hive dials DOCKER_HOST or /var/run/docker.sock, not the docker CLI context (Colima)
        hive = hive_bin()
        if not hive.is_file():
            raise HarnessError(f"no hive binary for this checkout's Hive base tree: {hive} is missing. Build it with "
                               f"sandbox/build-hive.sh in {REPO}")
        env = {**os.environ, "HIVE_EIPBENCH_CLIENT_MEMORY": str(int(memory_bytes))}
        (WORK / "locks").mkdir(parents=True, exist_ok=True)
        with open(WORK / "locks" / "hive-dev-start.lock", "w") as lk:
            try:   # a holder is bounded (HIVE_STARTS starts of <= 600 s each), but on a loaded host many scoring processes
                # queue here one after another: wait for the queue, a timeout is an infra row (two on 2026-11-21)
                flock_wait(lk, START_LOCK_WAIT_S, "the Hive dev-server start lock")
            except TimeoutError as e:
                raise HarnessError(str(e)) from None
            proxies_before = _proxies()
            # Docker image builds can race on a busy shared host: another scoring process (or the host's disk guard)
            # prunes or rebuilds a layer hive's hiveproxy / client build is exporting ("image build failed ... No such
            # image", "failed to get digest", "unknown parent image ID", "lease does not exist"). That is the machine's,
            # never the candidate's: start hive again before giving up as an infra error. A pruned layer can stay
            # referenced by the build cache, so every later start of the same cached build fails the same way (three
            # starts 10-30 s apart all failed on "failed to get digest", 2026-11-22): the restarts rebuild this
            # server's images without the cache (hive --docker.nocache).
            for start in range(HIVE_STARTS):
                c.port = _free_port()
                nocache = ["--docker.nocache", nocache_pattern(c.client_image)] if start else []
                with open(c.log, "w") as logf:   # own session: cancellation stops the server and everything it started
                    c.proc = popen_group(
                        [str(hive), "--config", "local.yaml", "--client", client, "--dev", *nocache,
                         "--dev.addr", f"0.0.0.0:{c.port}", "--results-root", str(results)],
                        cwd=stage, stdout=logf, stderr=subprocess.STDOUT, env=env)
                deadline, up, raced = time.time() + 600, False, False
                while time.time() < deadline:
                    if c.proc.poll() is not None:
                        log = c.log.read_text()
                        if image_build_raced(log) and start < HIVE_STARTS - 1:
                            raced = True
                            break
                        raise HarnessError(f"hive exited:\n{log[-3000:]}")
                    try:
                        socket.create_connection(("127.0.0.1", c.port), 1).close()
                        if c.proc.poll() is None and f":{c.port}" in c.log.read_text():   # our hive answers, not another
                            up = True
                            break
                    except OSError:
                        pass
                    time.sleep(1)
                if up:
                    break
                if not raced:
                    raise HarnessError("hive dev server did not come up")
                time.sleep(RACE_BACKOFF_S * (start + 1))
            c.proxies = sorted(_proxies() - proxies_before)   # hive-proxy container(s) of this server only
            for name in c.proxies:
                register("container", name)
            # the row's provenance (lifecycle.image_used): the client image and the proxy image this server built at
            # its start, inspected before the lock lets another start rebuild the proxy image under the same tag
            image_used(c.client_image)
            image_used(HIVEPROXY_IMAGE)
        c.build_seconds = time.time() - t0
        return c
    except BaseException:
        c.cleanup()
        raise


def use_specs(tree: str) -> None:
    """Consume fixtures with the task's EEST. The Docker volumes are scoped to the verified tree."""
    from ..workspace.specs import EL, spec_tree
    global SPECS, SPECS_PIN
    SPECS, SPECS_PIN = spec_tree(EL, tree), tree


def ensure_consume_env() -> None:
    """Create/refresh the docker volumes holding an execution-specs copy and its uv venv (keyed by the
    specs pin; needs network only when the pin changes).
    Several scoring processes (parallel workers) can reach this together for the same volume: a host file lock per
    volume makes the probe + rebuild atomic, so one process never wipes /s while another is filling or reading it."""
    global VOL_S, VOL_VENV
    head = SPECS_PIN or _run(["git", "-C", str(SPECS), "rev-parse", "HEAD"]).stdout.strip()
    if not head:
        raise HarnessError(f"cannot resolve the execution-specs pin of {SPECS}")
    VOL_S, VOL_VENV = (f"{v}-{head[:12]}" for v in _VOL_BASE)
    (WORK / "locks").mkdir(parents=True, exist_ok=True)
    with open(WORK / "locks" / f"consume-env-{VOL_S}.lock", "w") as lk:
        try:   # a rebuild takes up to 1800 s below
            flock_wait(lk, 2400, f"the consume-env lock of {VOL_S}")
        except TimeoutError as e:
            raise HarnessError(str(e)) from None
        _ensure_consume_env_locked(head)


def _ensure_consume_env_locked(head: str) -> None:
    # Both volumes are probed: a host's disk maintenance (`docker volume prune -a`, studio / m2-max) removes whichever is
    # unused at that moment, e.g. the venv while this very probe holds /s, and `docker run -v` then recreates it empty:
    # the pin still matched and every consume died on "/venv/bin/consume: not found" (Nethermind Hive on m2-max).
    probe = _run(["docker", "run", "--rm", *docker_labels(), "-v", f"{VOL_S}:/s", "-v", f"{VOL_VENV}:/venv", CONSUME_IMAGE,
                  "sh", "-c", "cat /s/.pin && test -x /venv/bin/consume"])
    if probe.returncode == 0 and probe.stdout.strip() == head:
        return
    # (re)create them labelled, so a host's prune can spare them: docker volume prune -af --filter label!=eipbench.keep
    # (a volume in use by a running consume is not removed: rm fails, it keeps its contents and is refilled below)
    for v in (VOL_S, VOL_VENV):
        _quiet(["docker", "volume", "rm", v])
        _quiet(["docker", "volume", "create", "--label", VOL_LABEL, v])
    # --no-same-owner: as root, tar keeps the host owner of the bind-mounted tree (native Linux Docker: uid 1000), and
    # git then refuses /s ("detected dubious ownership"; lemur). Colima presents the mount as root-owned already.
    # Only the project + its `test` group: consume needs ethereum-execution-testing and pytest, not the default `dev`
    # group (lint/actionlint/docs), whose shellcheck-py downloads a binary at build time and failed x19's Hive
    # (Haiku Small run 1). Branches without a `test` group fall back to the plain sync.
    script = (
        "rm -rf /s/* /s/.[a-z]* 2>/dev/null; cd /specs && "
        "tar cf - --exclude=.git --exclude=.venv --exclude=logs --exclude=docs . | tar xf - --no-same-owner -C /s && cd /s && "
        "git init -q && git -c user.email=a@b -c user.name=x commit -q --allow-empty -m x && "
        f"(UV_PROJECT_ENVIRONMENT=/venv uv sync -q --no-default-groups --group test || UV_PROJECT_ENVIRONMENT=/venv uv sync -q) "
        f"&& echo {head} > /s/.pin"
    )
    r = _run(["docker", "run", "--rm", *docker_labels(), "-v", f"{VOL_S}:/s", "-v", f"{VOL_VENV}:/venv", "-v", f"{SPECS}:/specs:ro",
              CONSUME_IMAGE, "sh", "-c", script], timeout=1800)
    if r.returncode:
        raise HarnessError(f"consume env setup failed: {r.stderr[-2000:]}")


@dataclass
class HiveRun:
    sim: str
    verdicts: dict[str, bool]          # pytest node id (client suffix stripped) -> pass
    seconds: float
    rc: int
    extra: dict = field(default_factory=dict)


SETUP_FAILED = "Test setup failed"
# Hive's answer to a client start (internal/libhive/api.go): it logs `API: could not start client ... container=<id[:8]>
# error="<reason>"` and answers the simulator "client did not start: <reason>". EEST's consume does not pass that on
# (its setup text is "Unable to connect to the client container ... via Hive during test setup"), so the reason is read
# from the dev server's log, by container. Reasons (libdocker StartContainer): "terminated unexpectedly" (the container
# started and its process exited before the client's port went live), "timed out waiting for container startup",
# "container has no IP address ...", or a Docker create/start error.
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_LOG_START_ERR = re.compile(r'could not start client\b.*?\bcontainer=([0-9a-f]+)\b.*?\berror="?([^"\n]*)')
_START_ERR = re.compile(r"client did not start: ([^\n\"'\\]+)")


def start_errors(hive_log: str) -> dict[str, str]:
    """{container id prefix (8 hex): Hive's reason} for every client start Hive reported as failed in its log."""
    return {m.group(1)[:8]: m.group(2).strip() for m in _LOG_START_ERR.finditer(_ANSI.sub("", hive_log))}


def _client_log(c: CandidateClient, t: dict) -> str:
    """The client output of a test's client(s): the tail of each client log file Hive recorded for the test
    (clientInfo.logFile, relative to the results root; never a path outside it). The whole file, not the per-test
    offsets: Hive takes the begin offset when the start returns, so a client that died starting up has all of its
    output before it (and its container, hence its file, served this one start only). Empty without a recorded file."""
    parts = []
    root = c.results_root.resolve()
    for ci in (t.get("clientInfo") or {}).values():
        lf = (ci or {}).get("logFile")
        if not lf:
            continue
        p = (root / lf).resolve()
        if not p.is_relative_to(root) or not p.is_file():
            continue
        try:
            with open(p, "rb") as f:
                f.seek(max(0, p.stat().st_size - 8192))
                parts.append(f.read().decode(errors="replace"))
        except OSError:
            continue
    return "\n".join(parts)[-3000:]


def _read_results(c: CandidateClient, suites_before: set[str], failures: dict[str, str],
                  setup: dict[str, dict] | None = None) -> dict[str, bool]:
    """Verdicts per test; `failures` collects the Hive details text of each failed test. `setup` collects, for each
    test that failed at setup, Hive's client start error (`start_error`, "" when the setup failed elsewhere) and the
    client's own log output (`client_log`): what scorers.hive needs to tell a client that exited on its own from a
    host / simulator problem."""
    out: dict[str, bool] = {}
    hive_log = getattr(c, "log", None)
    starts = None   # read on the first setup failure only
    for p in sorted(c.results_root.glob("*.json")):
        if p.name in suites_before:
            continue
        d = json.loads(p.read_text())
        for t in d.get("testCases", {}).values():
            name = t["name"]
            if name.endswith(c.client_suffix):
                name = name[: -len(c.client_suffix)]
            out[name] = bool(t["summaryResult"]["pass"])
            if not out[name]:
                sr = t["summaryResult"]
                text = sr.get("details") or ""
                lg = sr.get("log") or {}
                if not text and d.get("testDetailsLog") and lg.get("end"):
                    # newer Hive keeps the details in the suite's details log, at byte offsets
                    try:
                        with open(c.results_root / d["testDetailsLog"], "rb") as f:
                            f.seek(lg["begin"])
                            text = f.read(lg["end"] - lg["begin"]).decode(errors="replace")
                    except OSError:
                        pass
                errs = [ln for ln in text.splitlines()
                        if re.search(r"(?i)error|exception|assert|mismatch|invalid|expected|fail", ln)]
                failures[name] = ("\n".join(errs[-12:]) or text)[-1500:]
                if setup is not None and SETUP_FAILED in text:
                    if starts is None:
                        try:
                            starts = start_errors(Path(hive_log).read_text(errors="replace")) if hive_log else {}
                        except OSError:
                            starts = {}
                    m = _START_ERR.search(text)
                    why = [starts[k[:8]] for k in (t.get("clientInfo") or {}) if k[:8] in starts]
                    setup[name] = {"start_error": (m.group(1).strip() if m else "") or "; ".join(why),
                                   "client_log": _client_log(c, t)}
    return out


def consume_timeout(n_tests: int, sim: str, test_timeout: int) -> int:
    """Wall budget of one consume: twice what every test hitting its own per-test limit would take on WORKERS[sim]
    workers, plus start-up, and at least an hour. No client behaviour can reach it (each test is cut at test_timeout),
    so a consume that does is the harness (a wedged dev server or docker)."""
    return max(3600, 2 * -(-max(n_tests, 1) // WORKERS[sim]) * int(test_timeout) + 900)


NO_VENV_MARK = "eipbench: no /venv/bin/consume in the consume venv volume"


def hive_client_name(c: CandidateClient) -> str:
    """The client's name in Hive, `<client>_<nametag>` (Hive's ClientDesignator.Name; the suffix of its test names)."""
    return c.client_suffix[1:]


def consume_command(c: CandidateClient, sim: str) -> str:
    """The consume command line. Only failure in general is scored (generic_failure): EEST's own
    --disable-strict-exception-matching for the client under test turns exception matching off, and the generic_failure
    plugin accepts any refusal of a payload the fixture expects to fail (any JSON-RPC error code, INVALID with or
    without a validationError)."""
    return (f"/venv/bin/consume {sim} --input /fixtures --no-html -p generic_failure -p test_timeout -n {WORKERS[sim]} "
            f"--disable-strict-exception-matching={shlex.quote(hive_client_name(c))}")


def run_consume(c: CandidateClient, sim: str, fixtures: Path, *, test_timeout: int, timeout: int = 3600) -> HiveRun:
    """sim in {rlp, engine, enginex}. Only `fixtures` is mounted (read-only). Verdicts come from the Hive result JSON of
    this run, never from console text. Exception wording and error codes are never compared (consume_command).
    `test_timeout` (s): per-test limit on setup+call (test_timeout plugin); a test over it fails. `timeout`: the wall
    budget (consume_timeout); a consume over it is killed and its container removed (`extra["timed_out"]`)."""
    import uuid
    seen = {p.name for p in c.results_root.glob("*.json")}
    # the venv's presence is checked in the same container: exit 127 + NO_VENV_MARK when a prune emptied it (see
    # _ensure_consume_env_locked); the env is then rebuilt and the consume run once more
    inner = (f"[ -x /venv/bin/consume ] || {{ echo \"{NO_VENV_MARK}\"; exit 127; }}; "
             f"tmp=$(mktemp); {consume_command(c, sim)} >\"$tmp\" 2>&1; rc=$?; tail -15 \"$tmp\"; rm -f \"$tmp\"; exit $rc")
    for _ in range(2):
        # right before the consume, not only at the start of the component: a client build (Nethermind's dotnet
        # publish: many minutes) leaves the volumes unused long enough for a host prune to remove them
        ensure_consume_env()
        name = f"eipbench-consume-{c.tag}-{sim}-{uuid.uuid4().hex[:6]}"
        t0 = time.time()
        try:
            r = _run(["docker", "run", "--rm", "--name", name, *docker_labels(), *HOST_GATEWAY,
                      "-e", f"HIVE_SIMULATOR=http://host.docker.internal:{c.port}",
                      "-v", f"{VOL_S}:/s:ro", "-v", f"{VOL_VENV}:/venv:ro", "-v", f"{fixtures}:/fixtures:ro",
                      "-v", f"{HERE}/generic_failure.py:/plug/generic_failure.py:ro",
                      "-v", f"{HERE}/test_timeout.py:/plug/test_timeout.py:ro",
                      "-e", "PYTHONPATH=/plug", "-e", f"EIPBENCH_TEST_TIMEOUT={int(test_timeout)}",
                      "-w", "/tmp", CONSUME_IMAGE, "sh", "-c", inner], timeout=timeout)
            rc, tail, to = r.returncode, r.stdout, False
        except subprocess.TimeoutExpired:   # killing the docker CLI leaves the container running: remove it
            _quiet(["docker", "rm", "-f", name])
            rc, tail, to = -1, "", True
        if not (rc == 127 and NO_VENV_MARK in tail):
            break
    secs = time.time() - t0
    time.sleep(1)   # let the dev server flush the suite file
    failures: dict[str, str] = {}
    setup: dict[str, dict] = {}
    verdicts = _read_results(c, seen, failures, setup)
    return HiveRun(sim, verdicts, secs, rc, {"tail": tail, "timed_out": to, "failures": failures, "setup": setup})
