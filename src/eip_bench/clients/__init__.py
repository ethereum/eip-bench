"""The clients a task can be attempted and scored on: the registry, and which client pair a run uses.

Every client is one `Client` entry of CLIENTS:

    layer        "el" or "cl"
    repo         the upstream repo it is built from: URL, pinned commit, the BenchFork scaffold patches
                 (patches/<patch_dir>/<name>.patch, applied in order) and the workspace checkout name (run/<name>/,
                 final.<name>.diff)
    extra        further repos the build needs, each its own checkout next to the main one (Reth: evm2,
                 alloy-hardforks, referenced as ../evm2 and ../alloy-hardforks by reth/benchfork.patch; alloy and
                 reth-core, which the harness's cargo config next to the checkouts patches in: clients.reth)
    language, toolchain
    hive_client, hive_patches   the Hive client definition (vendor/hive/clients/<name>) and patches/hive/<name>.patch
    adapter      "module:Class" of its Adapter (eip_bench.clients.adapter): one hook per thing the harness does with a
                 client (prompt, protected paths, gate, direct, hive, resource, fullnode, attacks, cl, pair devnet).
                 A hook the adapter does not implement raises ClientNotSupported: that component is an infra result
                 ("<component> is not supported on <client> yet"), never a 0.

geth and prysm are the defaults and the only clients whose base is read from task.yaml `bases:` (`base_key`). Any other
client starts each checkout from its own pin + its scaffold patches + the task's `<checkout>-base.patch` if the task dir
has one (`task_scaffold`: `<client>-base.patch` for the main checkout; a client with several checkouts can have one per
checkout, as Reth's BenchFork2 scaffold has reth-, evm2- and alloy-hardforks-base.patch: the fork is wired in all three);
a task whose default-client base carries a task-specific scaffold (Prysm's prysm-base.patch, geth's benchfork2) is
skipped on that client unless the task dir has a `<client>-base.patch` (`task_unsupported`), which stands in for it
(`default_scaffolds`); the prompt names what it gives as it does for the default client's scaffold
(`PromptFacts.scaffolds`).

A run picks one EL and one CL client (`select`, run options el_client / cl_client). A task uses the EL client only
when it is EL-only, else both (a CL task's agent gets both checkouts and its devnet runs both). Sample ids, run dir
names and checkpoint keys carry the client tag (`Selection.tag`) whenever a client the task uses is not the default,
so results of different clients never mix. A finished attempt records its clients in result.json (`clients`, only
when not the default) and every scoring step reads them back from the run dir (`of_run`). An EL-only task's attempt,
sample and report row name the default CL client whatever the run chose (`Selection.for_task`), so it has one task
and client pair per EL client, never one per CL client too (L2, #329).
"""
from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from ..config import GETH_PIN, PATCHES, PRYSM_PIN, task_dir, task_layers
from ..errors import HarnessError

LAYERS = ("el", "cl")
DEFAULT_EL, DEFAULT_CL = "geth", "prysm"


class ClientNotSupported(HarnessError):
    """A component (or the attempt workspace of a task) has no implementation for a client yet. A harness failure,
    never a candidate 0: the component's result is infra with `not_supported` naming the client."""

    def __init__(self, client: str, what: str, why: str = ""):
        self.client, self.what = client, what
        super().__init__(f"{what} is not supported on {client} yet" + (f": {why}" if why else ""))


@dataclass(frozen=True)
class Repo:
    name: str                          # checkout dir (run/<name>/), diff (final.<name>.diff), base cache key
    url: str                           # upstream; override with env EIPBENCH_CLIENT_URL_<NAME> (a mirror, a local clone)
    commit: str                        # full sha
    patches: tuple[str, ...] = ()      # patches/<patch_dir>/<p>.patch, in order: the client's generic BenchFork base
    patch_dir: str = ""                # default: name
    submodules: tuple[str, ...] = ()   # gitlink paths exported with the tree ("*": every one, recursively)

    def patch_file(self, name: str) -> Path:
        return PATCHES / (self.patch_dir or self.name) / f"{name}.patch"

    @property
    def patch_files(self) -> list[Path]:
        return [self.patch_file(p) for p in self.patches]


@dataclass(frozen=True)
class Client:
    name: str
    layer: str
    display: str                       # how prompts and reports name it ("geth", "Prysm", "Nethermind")
    repo: Repo
    language: str
    toolchain: str
    adapter_ref: str = "eip_bench.clients.adapter:Adapter"
    extra: tuple[Repo, ...] = ()
    hive_client: str | None = None     # vendor/hive/clients/<hive_client> (EL)
    hive_patches: tuple[str, ...] = ()  # patches/hive/<p>.patch on top of config.HIVE_PATCHES
    base_key: str | None = None        # task.yaml `bases:` key of this client's base (the defaults only)
    # task.yaml base patches of this (default) client that are generic harness patches, not task-specific scaffolds
    shared_patches: tuple[str, ...] = ()
    agent_image: str | None = None     # agent sandbox image with the client's toolchain (None: eipbench/agent)
    # (default client) path prefixes of its own test harness: a task base patch that touches only these (Prysm's
    # spec-test runner wiring) is not a task-specific scaffold, so other clients still run the task
    harness_prefixes: tuple[str, ...] = ()

    @property
    def repos(self) -> tuple[Repo, ...]:
        return (self.repo, *self.extra)

    @property
    def checkouts(self) -> tuple[str, ...]:
        """Workspace checkout names, main first."""
        return tuple(r.name for r in self.repos)

    @property
    def checkout(self) -> str:
        return self.repo.name

    @property
    def is_default(self) -> bool:
        return self.name == (DEFAULT_EL if self.layer == "el" else DEFAULT_CL)

    @cached_property
    def adapter(self):
        mod, _, cls = self.adapter_ref.partition(":")
        return getattr(importlib.import_module(mod), cls)(self)


def _gh(path: str) -> str:
    return f"https://github.com/{path}.git"


CLIENTS: dict[str, Client] = {c.name: c for c in (
    # ---- the defaults (bases from task.yaml)
    Client("geth", "el", "geth", Repo("geth", _gh("ethereum/go-ethereum"), GETH_PIN, ("benchfork",), "go-ethereum"),
           "Go", "go (GOTOOLCHAIN pin, preflight.pin_go)", "eip_bench.clients.geth:GethAdapter",
           hive_client="go-ethereum", base_key="go_ethereum", shared_patches=("benchfork",)),
    Client("prysm", "cl", "Prysm", Repo("prysm", _gh("OffchainLabs/prysm"), PRYSM_PIN, ("benchfork",)),
           "Go", "go (plain go build, not bazel)", "eip_bench.clients.prysm:PrysmAdapter",
           base_key="prysm", shared_patches=("benchfork", "spectest-runners", "spectest-setconfig", "spectest-forkchoice-epoch",
                                           "spectest-wholechain"),
           harness_prefixes=("testing/spectest/",)),
    # ---- other clients: pin + BenchFork scaffolds (patches/<repo>/) + an adapter (src/eip_bench/clients/<name>.py)
    Client("nethermind", "el", "Nethermind",
           Repo("nethermind", _gh("NethermindEth/nethermind"), "1a93184688a41e20740c3a4dfe2bafa48b234aa9",
                ("benchfork", "nethtest-strict")),
           "C#", ".NET SDK 10.0.300 (global.json), NuGetAudit off", "eip_bench.clients.nethermind:NethermindAdapter",
           hive_client="nethermind", hive_patches=("nethermind",), agent_image="eipbench/agent-nethermind:latest"),
    Client("reth", "el", "Reth",
           Repo("reth", _gh("paradigmxyz/reth"), "c09a02d4e03657d443d63ccdf2a50b2307fa5791",
                ("benchfork", "eest-runner", "genesis-raw-code", "runner-new-types", "eest-engine-check")),
           "Rust", "cargo 1.96 (rust:1.96-bookworm), offline registry, jit off", "eip_bench.clients.reth:RethAdapter",
           hive_client="reth", hive_patches=("reth",),
           extra=(Repo("evm2", _gh("alloy-rs/evm2"), "66687c18b34d3bdbb899f5eb7605070615c03475",
                       ("benchfork", "runner-new-types", "runner-literal-defaults")),
                  Repo("alloy-hardforks", _gh("alloy-rs/hardforks"), "52877c0ac3ee81a7bcfe28a58d56faedfa4899eb",   # v0.4.11
                       ("benchfork",)),
                  # the alloy crates reth's Cargo.lock takes from crates.io (v2.5.0: every alloy-* 2.5.0 package) and
                  # reth-core (reth's [patch] rev: reth-codecs, reth-primitives-traits, ...), as upstream: no scaffold
                  # patch; the harness's cargo config (clients.reth.CARGO_CONFIG) builds every checkout against them
                  Repo("alloy", _gh("alloy-rs/alloy"), "59174912873b337ea5868c295cefa70997596f29"),            # v2.5.0
                  Repo("reth-core", _gh("paradigmxyz/reth-core"), "5dabd396f4b041b0bde4104e449bbaa39ff1d99e")),
           agent_image="eipbench/agent-reth:alloy"),
    Client("lighthouse", "cl", "Lighthouse",
           Repo("lighthouse", _gh("sigp/lighthouse"), "1a704e58f5c4ab82252fab46e35789d868a53211", ("benchfork",)),
           "Rust", "cargo (spec-minimal feature for the devnet)", "eip_bench.clients.lighthouse:LighthouseAdapter",
           agent_image="eipbench/agent-lighthouse:latest"),
)}


# Keys in task.yaml can differ from checkout names (go_ethereum vs geth).
BASE_REPOS = {client.base_key: client.repo for client in CLIENTS.values() if client.base_key}


# The agent sandbox image of a client pair whose two clients each have their own toolchain image (Client.agent_image):
# both toolchains in one image, so the agent of a CL / cross-layer task can build both checkouts. Built from the EL
# client's agent Dockerfile on top of the CL client's agent image (PAIR=<cl>: sandbox/nethermind/build-agent.sh,
# sandbox/reth/build.sh agent). Reth + Lighthouse are both Rust: that image's cargo builds each checkout with its own
# client's toolchain, cargo home and warm target, as in that client's image (sandbox/reth/pair-cargo.sh).
PAIR_AGENT_IMAGES: dict[tuple[str, str], str] = {
    ("nethermind", "lighthouse"): "eipbench/agent-nethermind-lighthouse:latest",
    ("reth", "lighthouse"): "eipbench/agent-reth-lighthouse:alloy",
}


def get(name: str) -> Client:
    try:
        return CLIENTS[name]
    except KeyError:
        raise ValueError(f"unknown or unsupported client {name!r}; supported: {sorted(CLIENTS)}") from None


def by_checkout(checkout: str) -> Client:
    """The client a workspace checkout belongs to (its main repo or one of its extra repos)."""
    for c in CLIENTS.values():
        if checkout in c.checkouts:
            return c
    raise ValueError(f"no registered client has a checkout named {checkout!r}")


def repo_of(checkout: str) -> Repo:
    return next(r for r in by_checkout(checkout).repos if r.name == checkout)


# ------------------------------------------------------------------ the client pair of a run

@dataclass(frozen=True)
class Selection:
    el: Client = field(default_factory=lambda: CLIENTS[DEFAULT_EL])
    cl: Client = field(default_factory=lambda: CLIENTS[DEFAULT_CL])

    def used(self, task: str) -> tuple[Client, ...]:
        """The clients `task` uses: the EL client only for an EL-only task, else both (a CL task's workspace and
        devnet hold both)."""
        return (self.el, self.cl) if "cl" in task_layers(task) else (self.el,)

    def is_default(self, task: str | None = None) -> bool:
        return all(c.is_default for c in (self.used(task) if task else (self.el, self.cl)))

    def for_task(self, task: str) -> Selection:
        """The clients `task` is attempted and reported on: this selection, except that an EL-only task, which uses no
        CL client (`used`), gets the default one whatever the run chose. Its attempt (result.json `clients`), sample
        and report row then name the same pair under any CL client, so two runs that differ only in their CL client
        attempt one task and client pair, and a report keeps one of those attempts (L2, #329)."""
        if self.cl.is_default or "cl" in task_layers(task):
            return self
        return Selection(self.el, CLIENTS[DEFAULT_CL])

    def tag(self, task: str) -> str:
        """'' when every client `task` uses is the default, else their names joined by '-' ("nethermind",
        "geth-lighthouse", "reth-lighthouse"): the suffix of sample ids, run dir names and checkpoint keys."""
        return "" if self.is_default(task) else "-".join(c.name for c in self.used(task))

    def key(self, task: str) -> str:
        """Sample id / checkpoint key of `task` under this selection: the task name, plus '@<tag>' off the default."""
        t = self.tag(task)
        return f"{task}@{t}" if t else task

    def checkouts(self, task: str) -> tuple[str, ...]:
        """Workspace checkouts of `task`, EL first."""
        return tuple(n for c in self.used(task) for n in c.checkouts)

    def agent_image(self, task: str) -> str | None:
        """The agent sandbox image of `task` (None: the generic eipbench/agent). The agent must be able to build every
        checkout it gets: the image of the one client `task` uses that has its own toolchain image, or, when two do,
        the pair's image with both (PAIR_AGENT_IMAGES). A pair without one is not supported: never an image that
        lacks one side's toolchain."""
        own = [c for c in self.used(task) if c.agent_image]
        if len(own) < 2:
            return own[0].agent_image if own else None
        img = PAIR_AGENT_IMAGES.get((self.el.name, self.cl.name))
        if img is None:
            raise ClientNotSupported(f"{self.el.name} + {self.cl.name}", f"the agent sandbox of {task}",
                                     f"{self.el.display} and {self.cl.display} each have their own toolchain image and "
                                     "no image has both (clients.PAIR_AGENT_IMAGES)")
        return img

    def to_json(self) -> dict[str, str]:
        return {"el": self.el.name, "cl": self.cl.name}

    def label(self) -> str:
        return f"{self.el.display} + {self.cl.display}"


def select(el_client: str = DEFAULT_EL, cl_client: str = DEFAULT_CL) -> Selection:
    """The run's client pair (run options el_client / cl_client), checked against the registry's layers."""
    el, cl = get(el_client or DEFAULT_EL), get(cl_client or DEFAULT_CL)
    if el.layer != "el":
        raise ValueError(f"el_client {el.name!r} is a {el.layer.upper()} client")
    if cl.layer != "cl":
        raise ValueError(f"cl_client {cl.name!r} is a {cl.layer.upper()} client")
    return Selection(el, cl)


DEFAULT = Selection()


def of_run(run: Path | str | None) -> Selection:
    """The clients a run dir was attempted on: result.json `clients` (written by the host after the agent for
    a pair other than the default), else the defaults."""
    if run is None:
        return DEFAULT
    p = Path(run) / "result.json"
    try:
        c = json.loads(p.read_text()).get("clients") if p.is_file() else None
    except (OSError, ValueError):
        c = None
    return select(c.get("el", DEFAULT_EL), c.get("cl", DEFAULT_CL)) if isinstance(c, dict) else DEFAULT


# ------------------------------------------------------------------ bases

def task_scaffold(task: str, client: Client, checkout: str | None = None) -> Path | None:
    """<task dir>/<checkout>-base.patch, a task-specific scaffold of one checkout of a non-default client, if present:
    of its main checkout by default (<client>-base.patch: the one `task_unsupported` and the prompt go by), else of the
    checkout named (Reth's evm2-base.patch and alloy-hardforks-base.patch, next to its reth-base.patch)."""
    name = client.name if checkout in (None, client.checkout) else checkout
    if name != client.name and name not in client.checkouts:
        raise ValueError(f"{checkout!r} is not a checkout of {client.name}")
    p = task_dir(task) / f"{name}-base.patch"
    return p if p.is_file() else None


def _harness_only(task: str, patch: str, prefixes: tuple[str, ...]) -> bool:
    """Whether the task dir's base patch `patch` touches only the default client's test harness (`prefixes`)."""
    import re
    f = task_dir(task) / patch
    if not prefixes or not f.is_file():
        return False
    paths = re.findall(r"^diff --git a/(\S+) b/(\S+)", f.read_text(errors="replace"), re.M)
    return bool(paths) and all(p.startswith(prefixes) for pair in paths for p in pair)


def default_scaffolds(task: str, client: Client) -> list[str]:
    """The task-specific scaffolds of `task`'s default-client base that `client`, not a default client, needs a
    counterpart of: the task.yaml base patches of the default client of its layer outside that client's shared
    patches (Prysm's prysm-base.patch, geth's benchfork2), except one that touches only the default client's test
    harness (`harness_prefixes`: Prysm's spec-test runner wiring) and one the client's adapter says it does not need
    (`Adapter.covers_scaffold`). The task's `<client>-base.patch` stands in for them: without one the task does not run
    on `client` (task_unsupported), and the prompt names what it gives (PromptFacts.scaffolds). Empty for a default
    client."""
    if client.is_default:
        return []
    from ..workspace.base_trees import task_base_specs
    default = CLIENTS[DEFAULT_EL if client.layer == "el" else DEFAULT_CL]
    return [p for p in (task_base_specs(task).get(default.base_key) or {}).get("patches", [])
            if p not in default.shared_patches and not _harness_only(task, p, default.harness_prefixes)
            and not client.adapter.covers_scaffold(task, p)]


def task_unsupported(task: str, sel: Selection) -> str | None:
    """Why `task` cannot be attempted on `sel` (None: it can). A task whose default-client base needs a task-specific
    scaffold has it only for the default client; another client runs it only with a `<client>-base.patch` in the task
    dir that stands in for it (default_scaffolds)."""
    for c in sel.used(task):
        own = default_scaffolds(task, c)
        if own and task_scaffold(task, c) is None:
            default = CLIENTS[DEFAULT_EL if c.layer == "el" else DEFAULT_CL]
            return (f"{task} needs a task-specific {default.display} scaffold ({', '.join(own)}) and has no "
                    f"{c.name}-base.patch for {c.display}")
    return None


def base_tree(task: str, checkout: str) -> Path:
    """The tree a task's workspace checkout starts from (and the scored tree is built on). geth / prysm: the task's
    task.yaml base (eip_bench.workspace.base_trees.base_tree). Any other client: its pin + its
    scaffold patches (+ the task's <checkout>-base.patch: task_scaffold), exported from a cached mirror."""
    c = by_checkout(checkout)
    if c.base_key is not None:
        from ..workspace.base_trees import base_tree as task_base
        return task_base(task, c.base_key)
    if (why := task_unsupported(task, Selection(**{c.layer: c}))) is not None:
        raise ClientNotSupported(c.name, f"the base of {task}", why)
    from .source import export_repo
    repo = repo_of(checkout)
    own = [p] if (p := task_scaffold(task, c, checkout)) else []
    return export_repo(repo, [*repo.patch_files, *own])
