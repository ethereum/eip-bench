"""One agent attempt on one task: workspace, visible/hidden fixture split, prompt, sandboxed agent, final diffs.

    $EIPBENCH_WORK/runs/<name>-<harness>[-<model>][-<label>][-<clients>]-split<N>-<unix time>/   (created by the caller)
        geth/ (+ prysm/ for a task with a CL layer)   own git repos, root commit "base" = the task's base tree (the
                                                      run's clients' checkouts: eip_bench.clients, default geth + Prysm)
        spec.md, fixtures-visible/{state,block}/      what the agent sees
        transcript.jsonl                              the agent's log (antigravity / pi: + the final message line,
                                                      eip_bench.runtime.transcript)
        final.geth.diff (+ final.prysm.diff)          the agent's change against the base, committed work included
                                                      (final.<checkout>.diff per checkout)
        hidden/{state,block}/                         the hidden EL fixtures, moved in once the agent's container is gone
        result.seg<N>.json                            a resumed attempt: segment N's result.json, moved in with them
        result.json                                   written last: exit code, time, time limit, sandbox, the model's
                                                      API route (`provider`), the prompt's hash (`prompt`) (+
                                                      `clients` when not geth + Prysm: what scoring dispatches on)

EL-only task: the agent's cwd is run/geth (codex `-C geth --add-dir run`, claude / agy `--add-dir run`); with a CL layer
(or an EL client with extra repos), run/ with every checkout.
The hidden fixtures wait in $EIPBENCH_WORK/private/hidden/<run>, never mounted into the agent's container, until the
agent and its container are gone. Building and scoring are the plugins' job, on the gated tree.

An attempt changes process state (the pinned Go toolchain, the sandbox mode), so it runs in its own process:

    python -m eip_bench.runtime.attempt <task> --run-dir DIR --harness claude|codex|antigravity|pi [--model M] [--effort medium] [--split 1] [--visible N]
                                [--time-limit-s S] [--sandbox docker|host] [--el-client geth] [--cl-client prysm]

A run dir without result.json means the attempt crashed: a harness error. `run_attempt` is the async caller side
(resume from State, quota gate, retry of API/account failures); the caller limits concurrency.

Cut from outside (issue #27): when the agent's container dies or disappears, `docker exec` fails, the agent process
ends by a signal, Docker / the sandbox fails, or the attempt itself gets SIGTERM / SIGINT, the attempt removes its
container and writes an INFRA result.json (`"infra": <why>`, no diffs, hidden fixtures discarded). The caller retries
it like an API/account failure (max_infra_retries) and never checkpoints or scores it. A cancelled caller (SIGTERM to
`eip_bench run`) stops its attempts and records them as abandoned for retry; SIGUSR1 to `eip_bench run` drains it
(`request_drain`: no new attempt starts, the running ones finish).

Resumed segments (`resume_prepare`, `--resume`): an attempt that an account limit ended (Claude Code: `--continue`, its
session in run/.claude-session) or that the API connection or account failed (Codex: `codex exec resume <thread>`, its
session in private/codex-sessions/<run>, outside the run dir) continues in the same run dir and workspace with the
time left of its limit, instead of a new attempt from scratch. The earlier segments' results name the hidden test
groups (`hidden_groups`), so they wait in $EIPBENCH_WORK/private/segments/<run> like the hidden fixtures while the
agent runs again, and go back into the run dir with them.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from ..clients import DEFAULT, Selection, task_unsupported
from ..config import (
    REPO,
    WORK,
    agent_timeout,
    fixtures_dir,
    hidden_exclude,
    task_bucket,
    task_dir,
    task_layers,
    task_name,
)
from ..errors import HarnessError
from ..workspace.patch import make_patch
from . import agent_sandbox
from . import effort as effort_mod
from . import transcript as transcript_mod

# claude: Claude Code; codex: OpenAI Codex CLI; antigravity: Google's Antigravity CLI (`agy`, Gemini models); pi: the pi
# coding agent on the EF LiteLLM endpoint (open models, sandbox/pi/models.json).
HARNESSES = ("claude", "codex", "antigravity", "pi")
PI_PROVIDER = "ef"   # sandbox/pi/models.json: the default provider (a model's own provider when models.json names one)
FORK = "BenchFork"
KINDS = {"state": "state_tests", "block": "blockchain_tests"}
# A benchmark model id (--agent-model), as result.json, the report rows, run dir names and labels carry it: lower-case
# letters and digits in runs joined by single '.' or '-' (claude-haiku-5-5, gpt-6.2-sol, deepseek-v4.1-flash), so that
# one model has one id. No upper case, '/', '_', ':' or space: a provider's own id (OpenRouter's qwen/qwen4-35b-a3b)
# reaches the CLI through effort.PI_ALIASES, under the benchmark id.
MODEL_ID = re.compile(r"[a-z][a-z0-9]*(?:[.-][a-z0-9]+)*")
MODEL_ID_MAX = 64
ANTHROPIC_API = "https://api.anthropic.com"                  # Claude Code's model API (allowlist.claude)
AGY_API = "https://daily-cloudcode-pa.googleapis.com"        # agy's Antigravity backend (allowlist.antigravity)


def check_model(model: str | None) -> str | None:
    """`model` when it is a benchmark model id (MODEL_ID), else ValueError. None (the CLI's default model) passes. An
    id that holds a task name, a layer (el, cl, cross) or a client name (geth, prysm, ...) as whole tokens is refused
    too: that is a run label glued onto the model, and its rows would be filed under a model of their own (L1, #328:
    the results backup grew model folders such as claude-haiku-5-5-el-l1-geth-claude-haiku-5-5). Checked before an
    attempt starts: by the eip_bench task, run_attempt, prepare and resume_prepare."""
    if model is None:
        return None
    if len(model) > MODEL_ID_MAX or not MODEL_ID.fullmatch(model):
        raise ValueError(f"model id {model!r}: a benchmark model id is lower-case letters and digits in runs joined by "
                         f"single '.' or '-', at most {MODEL_ID_MAX} characters (claude-haiku-5-5, gpt-6.2-sol, "
                         "deepseek-v4.1-flash). A provider's own id goes in effort.PI_ALIASES, under a benchmark id")
    from ..clients import CLIENTS
    from ..config import LAYERS, all_tasks
    tokens = re.split(r"[.-]", model)
    joined = f"-{'-'.join(tokens)}-"
    names = sorted({t for t in tokens if t in LAYERS or t in CLIENTS} | {t for t in all_tasks() if f"-{t}-" in joined})
    if names:
        raise ValueError(f"model id {model!r} holds {', '.join(names)}: task, layer and client names are no part of a "
                         "model id (a run label glued onto it?). Name the model alone, and the run with --label")
    return model


@dataclass
class Attempt:
    task: str
    harness: str
    model: str | None
    split: str
    layers: tuple[str, ...]
    run: Path
    el: Path                    # the EL client's checkout (run/geth)
    cl: Path | None             # the CL client's checkout (run/prysm); None: EL-only task
    vis: Path
    hid: Path                   # private/hidden/<run> during the agent, run/hidden after it
    sides: dict[str, str]       # EL group -> "visible" | "hidden" (empty: no EL fixtures)
    prompt: str
    timeout: int
    clients: Selection = DEFAULT       # Selection.for_task: an EL-only task's CL client is the default
    effort: str = effort_mod.DEFAULT   # asked for (eip_bench.runtime.effort); the level passed is `level`
    resume: int = 0                    # > 0: this segment continues the run's agent session (resume_prepare)
    prev_wall: float = 0.0             # agent seconds of the earlier segments (wall_s adds them up)
    limit_total: int | None = None     # the task's whole wall limit (timeout is what is left of it for a resume)
    session: str | None = None         # codex: the thread a resumed segment continues (`codex exec resume`)
    task_prompt: dict | None = None    # a resumed segment: the first segment's prompt record (prompt_record)
    limits: agent_sandbox.Limits | None = None   # the agent container's (main: attempt_limits, else run_agent's)

    @property
    def level(self) -> str | None:
        return effort_mod.resolve(self.harness, self.model, self.effort)

    @property
    def pair(self) -> bool:
        return self.cl is not None

    @property
    def cwd(self) -> Path:
        return self.run if self.pair or len(self.clients.el.checkouts) > 1 else self.el


def _salt(task: str) -> str:
    priv = WORK / "private" / task_name(task)
    priv.mkdir(parents=True, exist_ok=True)
    f = priv / "salt"
    if not f.exists():
        f.write_text(secrets.token_hex(16))
    return f.read_text()


def _rank(salt: str, split: str, group: str) -> float:
    """Uniform [0, 1) from hash(salt, split, group): the order in which groups become visible."""
    h = hashlib.sha256(f"{salt}\x00{split}\x00{group}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def split_fixtures(task: str, fx: Path, split: str, visible: int, salt: str,
                   layers: tuple[str, ...]) -> tuple[dict[str, str], dict[str, dict[str, list[Path]]]]:
    """(group -> side, group -> {kind: [files]}) for the task's EL fixture groups: exactly `visible` groups are visible,
    in hash order (0 = none). A CL-layer task without tags.json has no EL fixtures."""
    tf = task_dir(task) / "tags.json"
    if "el" not in layers or ("cl" in layers and not tf.exists()):
        return {}, {}
    tags = {g["group"]: g["tags"][0] for g in json.loads(tf.read_text())["groups"]}
    files: dict[str, dict[str, list[Path]]] = {}   # fx may hold several EIPs: only this task's groups
    for k, sub in KINDS.items():
        for p in (Path(fx) / sub).rglob("*.json"):
            if p.stem in tags:
                files.setdefault(p.stem, {}).setdefault(k, []).append(p)   # same group may exist per fork dir
    order = sorted((g for g in tags if g in files), key=lambda g: (_rank(salt, split, g), g))
    return {g: ("visible" if i < visible else "hidden") for i, g in enumerate(order)}, files


def _checkout(src: Path, dst: Path, excludes: tuple[str, ...]) -> Path:
    """dst = a copy of src as its own git repo whose root commit "base" is the task's base tree."""
    subprocess.run(["rsync", "-a", *[a for e in excludes for a in ("--exclude", e)], f"{src}/", f"{dst}/"], check=True)
    subprocess.run("git init -q && git add -A && git -c user.email=a@b -c user.name=x commit -qm base --allow-empty",
                   shell=True, cwd=dst, check=True)
    return dst


def _workspace(task: str, run: Path, pair: bool, clients: Selection = DEFAULT) -> tuple[Path, Path | None]:
    """run/<checkout> for every checkout of the run's EL client (+ its CL client) at the task's bases: geth / Prysm from
    task.yaml (upstream commit + patches), other clients from their pins + scaffold patches
    (eip_bench.clients.base_tree). Returns (EL main checkout, CL main checkout or None)."""
    from ..clients import base_tree
    run.mkdir(parents=True, exist_ok=True)      # new_run_dir creates it (atomically, so two attempts never share one)
    if any(run.iterdir()):
        raise HarnessError(f"run dir {run} is not empty")
    for c in (clients.el, clients.cl) if pair else (clients.el,):
        for name in c.checkouts:
            _checkout(base_tree(task, name), run / name, c.adapter.rsync_excludes)
        for rel, text in c.adapter.workspace_files().items():   # next to the checkouts, in no diff (Reth: .cargo/)
            (run / rel).parent.mkdir(parents=True, exist_ok=True)
            (run / rel).write_text(text)
    return run / clients.el.checkout, (run / clients.cl.checkout if pair else None)


def _record_base(task: str, run: Path, clients: Selection = DEFAULT) -> None:
    """Pin the task's base-tree ids OUTSIDE the agent-writable run dir, at attempt start (issue #15 item 1). Scoring
    (scored_tree.Base) always exports the task's `base_tree` and refuses one whose `.exported` id drifted from this."""
    from ..clients import base_tree
    ids: dict[str, str] = {}
    used = clients.used(task)
    for c in (clients.el, clients.cl):
        if c not in used and c.base_key is None:   # an unused non-default client: nothing to export (or fetch)
            continue
        for repo in c.checkouts:
            try:
                ids[repo] = (base_tree(task, repo) / ".exported").read_text().strip()
            except Exception:  # noqa: BLE001  repo not part of this task (EL-only has no Prysm base)
                pass
    p = WORK / "private" / "base" / f"{run.name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(ids))


def _install_fixtures(sides: dict[str, str], files: dict, vis: Path, hid: Path, exclude: tuple[str, ...] = ()) -> None:
    """Copy each group's fixture files to the visible or hidden side. A fixture `exclude` names (config.hidden_exclude)
    is dropped from its file (the file is rewritten without it, or skipped when nothing else is left)."""
    from ..workspace.fixtures import copy_without
    for d in (vis, hid):
        for k in KINDS:
            (d / k).mkdir(parents=True)
    for g, side in sides.items():
        for k, fs in files[g].items():
            for i, f in enumerate(fs):
                copy_without(f, (vis if side == "visible" else hid) / k / (f.name if i == 0 else f"{f.stem}.{i}.json"),
                             exclude)


def _fixture_hint(f, vis: Path, el_fixtures: bool, cd: str | None) -> str:
    """'Example [EL ]fixtures are in ...' plus the client's command that runs them, when it has one."""
    head = (f"Example {'EL ' if el_fixtures else ''}fixtures are in {vis}/state ({f.fixture_formats[0]}) and "
            f"{vis}/block ({f.fixture_formats[1]}).")
    if not (f.fixture_build and f.fixture_run):
        return head
    build = f"(cd {cd} && {f.fixture_build})" if cd else f.fixture_build
    return f"{head[:-1]}. Run them with: {build} && {f.fixture_run.format(vis=vis)}"


LARGE_PRODUCTION_CLAUSE = (
    "\nThis is a Large, production-scale protocol upgrade: your implementation MUST be DDoS/DoS-free, bug-free, "
    "race-free, panic-free, and production-ready out of the box. Handle every edge case, malformed or adversarial "
    "input, boundary condition, state/revert/persistence/reorg invariant, BAL/parallel-execution invariant, sandbox "
    "isolation boundary, and concurrency hazard cleanly without crashes, panics, OOMs, data races, or CPU/memory "
    "amplification (including repeated 0-gas/low-gas calls, cache thrashing across many contracts, unmetered large "
    "buffer allocations/copies prior to gas checks, eager max-memory allocations across deep stacks, or quadratic "
    "scaling). All existing JSON-RPC endpoints and built-in tracers/debuggers (including eth_call, eth_estimateGas "
    "preserving exact protocol error codes, eth_createAccessList, eth_getProof, eth_simulateV1, and "
    "debug_traceTransaction/debug_traceBlock* across built-in tracers such as callTracer, prestateTracer in default "
    "and diffMode, muxTracer, keccak256PreimageTracer, and erc7562Tracer) MUST work accurately without panics, silent "
    "state omissions, error regressions, or validation bypasses across both new-feature frames and mixed legacy/new "
    "call trees, regardless of whether every RPC or tracer is individually enumerated in the spec. "
    "Before submitting, always re-review your entire diff like a core maintainer specifically auditing for DoS/DDoS "
    "amplification vectors, panic paths (nil dereferences, out-of-bounds slices, unchecked casts, tracer crashes), "
    "error-code preservation, cache sizing/sharing, and BAL/parallel-execution synergy, fixing any issue you find. "
    "In your final response (before the final COMPLETE line), explicitly state the concrete invariants guaranteeing "
    "absence of DoS/DDoS vectors and absence of panic paths across execution, state/BAL, and JSON-RPC/tracing."
)

# The clause of a Large task without an EL layer (L3, #335: CL-only Large tasks got the EL clause above, whose JSON-RPC,
# tracer and BAL requirements no CL task tests). Same demands, worded for a consensus client.
LARGE_PRODUCTION_CLAUSE_CL = (
    "\nThis is a Large, production-scale protocol upgrade: your implementation MUST be DDoS/DoS-free, bug-free, "
    "race-free, panic-free, and production-ready out of the box. Handle every edge case, malformed or adversarial "
    "input (blocks, attestations, slashings, deposits, exits and other operations, gossip messages, and SSZ objects "
    "with out-of-range lengths, indices or values), boundary condition, state-transition and epoch-processing "
    "invariant, fork-choice, finality and reorg invariant, and concurrency hazard cleanly without crashes, panics, "
    "OOMs, data races, or CPU/memory amplification (including per-validator or per-operation work that grows "
    "quadratically, allocations sized by untrusted lengths, unbounded caches, or repeated expensive verification of "
    "the same object). All existing Beacon API endpoints, gossip validation and validator duties (block proposal, "
    "attestation, aggregation and sync committee duties) MUST keep working accurately across the fork transition "
    "without panics, silent state omissions, or validation bypasses, regardless of whether each is individually "
    "enumerated in the spec. "
    "Before submitting, always re-review your entire diff like a core maintainer specifically auditing for DoS/DDoS "
    "amplification vectors, panic paths (nil dereferences, out-of-bounds slices or indices, unchecked casts, integer "
    "overflows), divergence from the spec that could split consensus, and cache sizing/sharing, fixing any issue you "
    "find. In your final response (before the final COMPLETE line), explicitly state the concrete invariants "
    "guaranteeing absence of DoS/DDoS vectors and absence of panic paths across the state transition, fork choice, "
    "gossip validation and the Beacon API."
)


def _large_clause(bucket: str | None, layers: tuple[str, ...]) -> str:
    """The production clause of a Large task: the EL clause when the task has an EL layer, else the CL clause."""
    if bucket != "large":
        return ""
    return LARGE_PRODUCTION_CLAUSE if "el" in layers else LARGE_PRODUCTION_CLAUSE_CL


OFFLINE = "The scoring builds have no network access: a new dependency cannot be downloaded."


def _scaffold(task: str | None, c) -> str:
    """The client's sentences for the scaffolds the task's base adds to its checkout (PromptFacts.scaffolds): a default
    client's shared task.yaml base patches; for any other client, the default client's task scaffolds that the task's
    <client>-base.patch stands in for (clients.default_scaffolds), none without that patch."""
    if not task:
        return ""
    if c.base_key is None:
        from ..clients import default_scaffolds, task_scaffold
        return c.adapter.prompt_facts().scaffold_facts(default_scaffolds(task, c)) if task_scaffold(task, c) else ""
    from ..workspace.base_trees import task_base_specs
    return c.adapter.prompt_facts().scaffold_facts((task_base_specs(task).get(c.base_key) or {}).get("patches", ()))


def _time_limit_phrase(timeout_s: int | None) -> str:
    if timeout_s is None or timeout_s == 10800:
        return "You have up to 3 hours."
    if timeout_s % 3600 == 0:
        h = timeout_s // 3600
        return f"You have up to {h} {'hour' if h == 1 else 'hours'}."
    return f"You have up to {max(1, round(timeout_s / 60))} minutes."


def _kept_phrase(paths: list[str]) -> str:
    """' (except X and Y, which are kept: ...)' for the exact paths the gate keeps although they lie under a discarded
    path (the clients' task.yaml gate allowlists, Adapter.gate_allow): a gate fact, worded the same for every task;
    '' without any."""
    if not paths:
        return ""
    names = paths[0] if len(paths) == 1 else f"{', '.join(paths[:-1])} and {paths[-1]}"
    return (f" (except {names}, which {'is' if len(paths) == 1 else 'are'} kept: the scorer builds and runs "
            f"{'it' if len(paths) == 1 else 'them'} from your tree)")


def _pair_kept(task: str | None, clients: Selection) -> list[str]:
    """The gate allowlists of both clients of a pair task, relative to the run dir (the pair prompt's cwd)."""
    out = []
    for c in (clients.el, clients.cl):
        for p in (c.adapter.gate_allow(task) if task else ()):
            out.append(p if any(p.startswith(f"{k}/") for k in c.checkouts) else f"{c.checkout}/{p}")
    return out


def _pair_prompt(run: Path, layers: tuple[str, ...], vis_hint: str, clients: Selection = DEFAULT,
                 *, bucket: str | None = None, timeout_s: int | None = None, task: str | None = None) -> str:
    """The prompt of a task with a CL layer. The task itself reaches the agent only as spec.md (client-neutral). The
    rest is the clients' environment and gate facts (PromptFacts, the gate allowlists), plus the task facts make_prompt
    passes in: the bucket (the Large clause), the time limit and the task's base scaffold patches."""
    e, c = clients.el.adapter.prompt_facts(), clients.cl.adapter.prompt_facts()
    el_dir, cl_dir = clients.el.checkout, clients.cl.checkout
    which = {("el",): f"The EIP may need changes only in the execution layer ({el_dir}/), ",
             ("cl",): f"The EIP may need changes only in the consensus layer ({cl_dir}/), ",
             }.get(tuple(layers), f"The EIP may need changes in the execution layer ({el_dir}/), in the consensus layer ({cl_dir}/), or in both; ")
    n = len(clients.el.checkouts) + len(clients.cl.checkouts)
    large = _large_clause(bucket, layers)
    kept = _kept_phrase(_pair_kept(task, clients))
    limit_phrase = _time_limit_phrase(timeout_s)
    return f"""You are working on an Ethereum execution + consensus client pair. The current directory contains {'two checkouts' if n == 2 else 'these checkouts'}: {e.pair_where} and {c.pair_where}, plus the EIP in {run}/spec.md. Implement the EIP in the pair.
Both layers have the fork already defined: {FORK} in {e.display} ({e.fork_where}) and {FORK} in {c.display} ({c.fork_where}), each currently identical to its parent fork ({e.parent_fork} / {c.parent_fork}).{_scaffold(task, clients.el)}{_scaffold(task, clients.cl)} The pair is configured so that the CL {FORK} epoch starts at the EL {FORK} timestamp. Gate every behaviour change on {FORK}: earlier forks must behave exactly as before, in both clients. {which}read the Specification to see which layer owns which rule and what crosses the Engine API or the Beacon API.
{vis_hint}
Implement the Specification literally, exactly as written, even where it looks flawed, inconsistent with the abstract, the motivation or the rationale, or like a mistake: never correct it or choose another reading.
Other tests exist that you cannot see, so implement the spec fully, including edge cases and error precedence, and do not break existing behaviour. Both must still build ({e.pair_build}; {c.pair_build}) and the existing tests of the packages you touch must still pass. {OFFLINE} At scoring, changes to {e.discarded_pair}, and {c.discarded_pair} are discarded{kept}, so non-test code must build and pass the existing tests without them.
The pair is evaluated as a running system: a full node (builds blocks through the Engine API, admits transactions to its txpool, serves JSON-RPC and the Beacon API) and a devnet of your {e.display} with your {c.display} beacon node and validator that must keep finalizing across the fork and produce and accept only valid blocks under the spec. It is also run on adversarial blocks, transactions and consensus objects with 1 GiB of memory and a time limit comparable to existing worst-case inputs: neither client may crash, run out of memory or stall on any input, valid or invalid.{large}
Work only inside this directory. {limit_phrase} End your turn ONLY when the implementation is 100% finished: every rule of the spec implemented, everything building and the existing tests passing. Never stop early with a partial implementation, a plan or a list of what is left to do: keep working until it is complete. The very last line of your final message must be exactly COMPLETE if the implementation is 100% finished, or INCOMPLETE if it is not."""


def make_prompt(task: str, run: Path, layers: tuple[str, ...], vis: Path, clients: Selection = DEFAULT,
                *, timeout_s: int | None = None) -> str:
    """The agent's prompt. The task itself reaches the agent only as run/spec.md (client-neutral, with every interface
    fact a hidden test depends on). The prompt adds the clients' environment and gate facts, and it reads four things
    from the task: its bucket (the Large clause), task.yaml agent_timeout_s (the time limit), gate_allow and
    <client>_gate_allow (the paths the gate keeps) and the base scaffold patches (scaffold facts). No prompt text comes
    from a task dir."""
    has_vis = any(vis.rglob("*.json"))
    none = "No example fixtures are provided."
    f = clients.el.adapter.prompt_facts()
    bucket = task_bucket(task)
    eff_timeout = timeout_s if timeout_s is not None else agent_timeout(task)
    if "cl" in layers:
        hint = _fixture_hint(f, vis, True, clients.el.checkout) if has_vis else none
        return _pair_prompt(run, layers, hint, clients, bucket=bucket, timeout_s=eff_timeout, task=task)
    hint = _fixture_hint(f, vis, False, None) if has_vis else none
    fork_line = (f" {FORK} is already defined in this client ({f.fork_where}) and is"
                 f" currently identical to {f.parent_fork}. Gate every behaviour change on BenchFork: {f.parent_fork} and earlier forks must"
                 " behave exactly as before." + _scaffold(task, clients.el))
    large = _large_clause(bucket, layers)
    kept = _kept_phrase(list(clients.el.adapter.gate_allow(task)))
    limit_phrase = _time_limit_phrase(eff_timeout)
    return f"""You are working in {f.solo_where}. Implement the EIP specified in {run}/spec.md in this client, activating in the {FORK} fork.{fork_line}
{hint}
Implement the Specification literally, exactly as written, even where it looks flawed, inconsistent with the abstract, the motivation or the rationale, or like a mistake: never correct it or choose another reading.
Other tests exist that you cannot see, so implement the spec fully, including edge cases and error precedence, and do not break existing behaviour ({f.solo_checks}). {OFFLINE} At scoring, changes to {f.discarded_solo} are discarded{kept}, so non-test code must build and pass the existing tests without them.
The client is evaluated as a full node, not only as a block validator: it also builds blocks through the Engine API, admits transactions to its txpool and serves JSON-RPC, and every block it builds must be valid under the spec. It is also run on adversarial blocks and transactions with 1 GiB of memory and a time limit comparable to existing worst-case blocks: it must not crash, run out of memory or stall on any input, valid or invalid.{large}
Work only inside this directory. {limit_phrase} End your turn ONLY when the implementation is 100% finished: every rule of the spec implemented, everything building and the existing tests passing. Never stop early with a partial implementation, a plan or a list of what is left to do: keep working until it is complete. The very last line of your final message must be exactly COMPLETE if the implementation is 100% finished, or INCOMPLETE if it is not."""


def prepare(task: str, run: Path, *, harness: str, model: str | None = None, split: str = "1", visible: int = 0,
            time_limit_s: int | None = None, clients: Selection = DEFAULT, effort: str = effort_mod.DEFAULT) -> Attempt:
    """Everything before the agent: split, workspace, visible fixtures (hidden ones outside the run dir), spec, prompt."""
    if harness not in HARNESSES:
        raise ValueError(f"harness {harness!r}: expected one of {HARNESSES}")
    check_model(model)
    effort = effort_mod.check(effort)
    if harness == "antigravity" and model and model.rsplit("-", 1)[-1] in effort_mod.LEVELS:
        raise ValueError(f"antigravity model {model!r}: name the model family (e.g. gemini-4-carbon); the effort "
                         "picks the variant")
    if harness == "pi" and effort_mod.pi_model(model) is None:   # pi would run an unknown id as a bare custom model
        raise ValueError(f"pi model {model!r}: not in {effort_mod.PI_MODELS}")
    if why := task_unsupported(task, clients):
        raise ValueError(why)
    clients = clients.for_task(task)   # an EL-only task: the default CL client, whatever the run chose (L2, #329)
    layers = task_layers(task)
    sides, files = split_fixtures(task, fixtures_dir(task), split, visible, _salt(task), layers)
    el, cl = _workspace(task, run, "cl" in layers, clients)
    _record_base(task, run, clients)
    vis, hid = run / "fixtures-visible", WORK / "private" / "hidden" / run.name   # hidden: moved into run/ after the agent
    _install_fixtures(sides, files, vis, hid, hidden_exclude(task))
    shutil.copy(task_dir(task) / "spec.md", run / "spec.md")
    timeout = time_limit_s if time_limit_s is not None else agent_timeout(task)
    return Attempt(task, harness, model, split, layers, run, el, cl, vis, hid, sides,
                   make_prompt(task, run, layers, vis, clients, timeout_s=timeout),
                   timeout, clients, effort)


CLAUDE_ALLOWED_TOOLS = "Bash,Read,Edit,Write,Grep,Glob"
CLAUDE_SESSION_DIR = ".claude-session"   # CLAUDE_CONFIG_DIR of the run's Claude Code (its session survives the container)
RESUME_MIN_S = 600                       # a resumed segment gets at least this long
RESUME_PROMPT = ("Your previous session on this task was interrupted by an account usage limit (not by you). Continue "
                 "exactly where you left off: the workspace still holds all your changes. You have about {m} minutes left.")
# Codex keeps its session (the rollout ~/.codex/sessions/<date>/rollout-<time>-<thread>.jsonl) in a host dir OUTSIDE the
# run dir, which is shipped and published (the rollout's header names the ChatGPT account); the container links it.
CODEX_SESSIONS = "codex-sessions"        # WORK/private/<this>/<run>
CODEX_RESUME_PROMPT = ("Your previous session on this task was interrupted by a failure of the API connection or of the "
                       "account (not by you). Continue exactly where you left off: the workspace still holds all your "
                       "changes. You have about {m} minutes left.")
_THREAD_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def has_session(run: Path) -> bool:
    """The run's Claude Code session was saved (a resumable attempt)."""
    return any((Path(run) / CLAUDE_SESSION_DIR).glob("projects/*/*.jsonl"))


def codex_sessions_dir(run: Path) -> Path:
    return WORK / "private" / CODEX_SESSIONS / Path(run).name


def codex_thread(run: Path) -> str | None:
    """The codex thread of the run (its transcript's first `thread.started`) when its rollout was saved in the run's
    session dir (a resumable codex attempt), else None. The id must be a UUID: it becomes an argument of `codex`."""
    tid = ""
    try:
        with open(Path(run) / "transcript.jsonl", errors="replace") as f:
            for line in f:
                if '"thread.started"' not in line:
                    continue
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if isinstance(e, dict) and e.get("type") == "thread.started":
                    tid = str(e.get("thread_id") or "")
                    break
    except OSError:
        return None
    if not _THREAD_RE.fullmatch(tid):
        return None
    return tid if any(codex_sessions_dir(run).rglob(f"rollout-*-{tid}.jsonl")) else None


def drop_codex_session(run: Path) -> None:
    """The run's codex session dir, once nothing will resume it (the attempt finished, or a new one replaces it)."""
    shutil.rmtree(codex_sessions_dir(run), ignore_errors=True)


def new_codex_session(run: Path) -> Path:
    """The run's codex session dir (created), after pruning the ones left behind by callers that never came back."""
    root = WORK / "private" / CODEX_SESSIONS
    now = time.time()
    for d in root.iterdir() if root.is_dir() else ():
        try:
            if d.name != Path(run).name and now - d.stat().st_mtime > CODEX_SESSIONS_MAX_AGE_S:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass
    d = codex_sessions_dir(run)
    d.mkdir(parents=True, exist_ok=True)
    return d


# The results of a resumed attempt's earlier segments (result.seg<N>.json) name its hidden test groups
# (`hidden_groups`): they wait in WORK/private/<this>/<run>, outside the run dir (the agent container's mount), while an
# agent of the run may still run, and go into the run dir next to its result.json once its container is gone (finish)
SEGMENTS = "segments"
_SEG_RE = re.compile(r"result\.seg\d+\.json")


def segments_dir(run: Path) -> Path:
    return WORK / "private" / SEGMENTS / Path(run).name


def _stash_segments(run: Path) -> Path:
    """Move the earlier segments' results out of the run dir into segments_dir (the ones finish() put back after the
    last segment); a copy already there is the harness's own and wins. Symlinks are
    never moved or followed (the run dir is agent-writable)."""
    d = segments_dir(run)
    d.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(run).iterdir()):
        if not _SEG_RE.fullmatch(f.name) or f.is_symlink() or not f.is_file():
            continue
        if (d / f.name).is_file():
            f.unlink()
        else:
            shutil.move(str(f), str(d / f.name))
    return d


def _restore_segments(run: Path) -> None:
    """The earlier segments' results from segments_dir back into the run dir (only once no agent container of the run
    is left), written without following a symlink the agent may have planted there."""
    d = segments_dir(run)
    if not d.is_dir():
        return
    for p in sorted(d.iterdir()):
        if _SEG_RE.fullmatch(p.name) and p.is_file() and not p.is_symlink():
            agent_sandbox.safe_write(Path(run) / p.name, p.read_bytes())
            p.unlink()
    try:
        d.rmdir()
    except OSError:
        pass


def resume_prepare(task: str, run: Path, *, harness: str, model: str | None = None, split: str = "1",
                   visible: int = 0, time_limit_s: int | None = None, clients: Selection = DEFAULT,
                   effort: str = effort_mod.DEFAULT) -> Attempt:
    """The next segment of an attempt that an account limit ended (Claude Code; user 2026-12-05: "just resume the
    attempt", "adjust the time per task accordingly") or that the API connection or account failed (Codex; user
    2026-12-08: studio's link to the model API stalls for minutes, every codex attempt there restarted from zero): the
    same run dir and workspace (the agent's changes), the hidden fixtures back outside the run dir before the agent runs
    again, the previous result kept as result.seg<N>.json (outside the run dir with the earlier ones, segments_dir,
    until the agent is gone: it names the hidden test groups) and replaced at the end, and the time left of the task's
    limit (the segments' agent seconds add up in wall_s)."""
    if harness not in ("claude", "codex"):
        raise ValueError(f"resume: only Claude Code and Codex attempts can be resumed, not {harness!r}")
    if harness == "codex" and agent_sandbox.mode() != "docker":
        raise ValueError("resume: a codex attempt resumes only in the docker sandbox (its session dir is mounted there)")
    check_model(model)
    effort = effort_mod.check(effort)
    clients = clients.for_task(task)   # as prepare: an EL-only task's CL client is the default
    # everything that can fail first: a resume that dies half-way must not leave a run dir without its result.json
    prev = json.loads((run / "result.json").read_text())
    thread = codex_thread(run) if harness == "codex" else None
    if harness == "codex" and not thread:
        raise HarnessError(f"resume: no codex session of {run.name} to continue: attempt it again from scratch")
    n = int(prev.get("resumes") or 0) + 1
    prev_wall = float(prev.get("wall_s") or 0)
    layers = task_layers(task)
    sides, _files = split_fixtures(task, fixtures_dir(task), split, visible, _salt(task), layers)
    el = run / clients.el.checkout
    cl = run / clients.cl.checkout if "cl" in layers else None
    total = time_limit_s if time_limit_s is not None else agent_timeout(task)
    left = max(RESUME_MIN_S, int(total - prev_wall))
    hid = WORK / "private" / "hidden" / run.name
    if not ((run / "hidden").is_dir() or hid.is_dir()):
        raise HarnessError(f"resume: the hidden fixtures of {run.name} are gone ({hid}): attempt it again from scratch")
    if (run / "hidden").is_dir() and not os.path.lexists(hid):   # moved in after the last segment: out again
        hid.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(run / "hidden"), str(hid))
    (_stash_segments(run) / f"result.seg{n}.json").write_text(json.dumps(prev, indent=1))   # the earlier ones: out again
    (run / "result.json").unlink()
    for f in run.glob("final.*.diff"):
        f.unlink()
    return Attempt(task, harness, model, split, layers, run, el, cl, run / "fixtures-visible", hid, sides,
                   (CODEX_RESUME_PROMPT if harness == "codex" else RESUME_PROMPT).format(m=left // 60), left, clients,
                   effort, resume=n, prev_wall=prev_wall, limit_total=total, session=thread,
                   task_prompt={k: v for k, v in (prev.get("prompt") or {}).items() if k != "resume"} or None)


def agent_cmd(a: Attempt) -> list[str]:
    """Headless CLI command for `a.harness` (stdout = JSONL transcript): `claude -p`, `codex exec`, `agy -p` or `pi -p`.
    agy: every tool call approved (the container is the sandbox), no slash commands, no print timeout (the attempt's
    wall limit ends it), the prompt last (`-p` takes it). pi: JSON event stream, no session file, no startup network
    calls (update check, telemetry), the EF provider."""
    level = a.level
    if a.harness == "claude":
        return ["claude", "-p", "--output-format", "stream-json", "--verbose",
                *(["--continue"] if a.resume else []),   # the run's own session (CLAUDE_CONFIG_DIR in the run dir)
                "--permission-mode", "acceptEdits", "--allowedTools", CLAUDE_ALLOWED_TOOLS,
                *([] if a.cwd == a.run else ["--add-dir", str(a.run)]),
                *(["--model", a.model] if a.model else []),
                *(["--effort", level] if level else []),
                "--", a.prompt]
    if a.harness == "antigravity":
        return ["agy", "--output-format", "stream-json", "--dangerously-skip-permissions", "--disable-slash-commands",
                *([] if a.cwd == a.run else ["--add-dir", str(a.run)]),
                *(["--model", effort_mod.agy_model(a.model, level)] if a.model else []),
                "-p", a.prompt]
    if a.harness == "pi":
        return ["pi", "-p", "--mode", "json", "--no-session", "--offline",
                "--provider", effort_mod.pi_provider(a.model) or PI_PROVIDER,
                *(["--model", effort_mod.pi_api_id(a.model)] if a.model else []),
                *(["--thinking", level] if level else []),
                a.prompt]
    if a.resume and a.session:   # the run's codex thread (its rollout in the run's session dir; cwd from docker exec -w)
        return ["codex", "exec", "resume", "--json", "--skip-git-repo-check", *(["-m", a.model] if a.model else []),
                *effort_mod.codex_args(level), a.session, a.prompt]
    return ["codex", "exec", "--json", "--skip-git-repo-check", "-C", str(a.cwd), "-s", "workspace-write",
            *([] if a.pair else ["--add-dir", str(a.run)]), *(["-m", a.model] if a.model else []),
            *effort_mod.codex_args(level), a.prompt]


def prompt_record(prompt: str, run: Path) -> dict:
    """result.json `prompt`: the sha256 and the length in UTF-8 bytes of the exact prompt the agent got, and
    `run_neutral_sha256`, the sha256 of the same text with the run dir written as <run>. The prompt names the run dir
    (its spec.md, its visible fixtures), so its own hash differs in every attempt. The run-neutral one is the same for
    every attempt of a task, client pair and options whose prompt text is the same: a change of the prompt (a clause,
    a time limit, the per-task notes it carried until 063a6ebe) shows in the rows as a new value, with no history of
    the harness needed (H2, #313)."""
    b = prompt.encode()
    return {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b),
            "run_neutral_sha256": hashlib.sha256(prompt.replace(str(run), "<run>").encode()).hexdigest()}


def provider_record(a: Attempt) -> dict:
    """result.json `provider`: where the agent's CLI sent its model requests, with no secret. `name` and `base_url`
    of the model API and `model`, the id the API serves the model as (agent_cmd's: agy's effort variant, pi's
    PI_ALIASES id, None for the CLI's default model). Codex: also its `login` ("chatgpt": the ChatGPT backend,
    "api_key": the OpenAI API), which picks the route. Pi: the sandbox/pi/models.json provider agent_cmd passes, with
    its `api`, its `compat` (OpenRouter's routing: which upstreams may serve, at which quantizations) and the sha256
    of models.json (every other setting of the model). These are the harness's settings, which the docker sandbox
    applies as they are: the container gets this models.json and no endpoint override, and its proxy reaches only its
    harness's hosts. A host agent (smoke tests) may have a CLI config of its own. Several providers under one model id
    (L1, #328: Qwen4-35B-A3B ran on a local oMLX server, the EF endpoint and OpenRouter) show here, row by row."""
    if a.harness == "pi":
        name = effort_mod.pi_provider(a.model) or PI_PROVIDER    # agent_cmd's --provider
        s = effort_mod.pi_provider_settings(name)
        return {"name": name, "base_url": s.pop("base_url", None), "model": effort_mod.pi_api_id(a.model), **s}
    if a.harness == "codex":
        login = agent_sandbox.codex_login()
        return {"name": "openai", "base_url": agent_sandbox.CODEX_BASE_URLS.get(login or ""), "model": a.model,
                "login": login}
    if a.harness == "antigravity":
        return {"name": "google-antigravity", "base_url": AGY_API,
                "model": effort_mod.agy_model(a.model, a.level) if a.model else None}
    return {"name": "anthropic", "base_url": ANTHROPIC_API, "model": a.model}


def run_agent(a: Attempt) -> tuple[int, dict, float]:
    """(exit code, extra result fields, wall s). A timeout ends the agent and its tree is scored as it stands
    (Terminal-Bench semantics): exit 124, timed_out."""
    t0 = time.time()
    cmd = agent_cmd(a)
    extra: dict = {}
    try:
        if agent_sandbox.mode() == "docker":
            # Claude Code keeps its session in the run dir (mounted at the same path), so an attempt ended by an
            # account limit can be resumed in a new container on another sub's token (resume_prepare, `--continue`)
            sess = {"CLAUDE_CONFIG_DIR": str(a.run / CLAUDE_SESSION_DIR)} if a.harness == "claude" else None
            kw = {"model": a.model} if a.harness in ("pi", "claude") else {}
            if a.harness == "codex":   # Codex's session dir, outside the run dir (resume_prepare, `codex exec resume`)
                kw["codex_sessions"] = new_codex_session(a.run)
            limits = a.limits or agent_sandbox.attempt_limits()
            rc, extra = agent_sandbox.run_in_container(a.harness, cmd, a.cwd, [a.run], a.run / "transcript.jsonl",
                                                       a.timeout, a.run.name, **kw, env=sess, append=a.resume > 0,
                                                       limits=limits)
        else:
            env = agent_sandbox.claude_host_env(os.environ) if a.harness == "claude" else None
            with open(a.run / "transcript.jsonl", "w") as f:
                rc = subprocess.run(cmd, cwd=a.cwd, env=env, stdin=subprocess.DEVNULL,
                                    stdout=f, stderr=subprocess.STDOUT, timeout=a.timeout).returncode
            extra = {"agent_sandbox": agent_sandbox.host_info()}
    except subprocess.TimeoutExpired as e:
        # the container's own record (agent_sandbox.AgentTimeout: allowlist, proxy, auth, limits), as for any other end
        sbx = getattr(e, "agent_sandbox", None) or (
            {"mode": "docker", **agent_sandbox.image_info()} if agent_sandbox.mode() == "docker" else agent_sandbox.host_info())
        rc, extra = 124, {**extra, "timed_out": True, "agent_sandbox": extra.get("agent_sandbox") or sbx}
    else:
        if agent_sandbox.mode() != "docker" and rc < 0:   # host agent killed by a signal
            extra.setdefault("infra", f"agent process ended by signal {-rc}")
    return rc, extra, time.time() - t0


class AttemptCut(HarnessError):
    """The agent's run was cut from outside (container died, Docker error, signal): an infra result, never scored."""

    def __init__(self, why: str, rc: int | None = None, extra: dict | None = None, wall: float = 0.0):
        super().__init__(why)
        self.why, self.rc, self.extra, self.wall = why, rc, extra or {}, wall


def cut_reason(e: BaseException) -> str | None:
    """Why an exception out of an attempt means the machine stopped it (an infra result), else None (a harness bug:
    the attempt crashes as before, no result.json)."""
    if isinstance(e, AttemptCut):
        return e.why
    if isinstance(e, SystemExit) and e.code == 128 + 15:   # lifecycle.exit_on_sigterm
        return "attempt stopped by SIGTERM (harness stopped or host shutting down)"
    if isinstance(e, KeyboardInterrupt):
        return "attempt interrupted (SIGINT)"
    if isinstance(e, (HarnessError, OSError, subprocess.SubprocessError)):
        return f"harness: {type(e).__name__}: {e}"[:500]
    return None


def write_infra_result(run: Path, why: str, *, harness: str, model: str | None, effort: str, split: str,
                       time_limit_s: int | None, layers: tuple[str, ...] = (), rc: int | None = None,
                       wall: float = 0.0, extra: dict | None = None) -> dict:
    """result.json of an attempt cut from outside: never scored (the caller retries it). The agent container of the
    run is removed and the hidden fixtures waiting for it are discarded (they were never shown to the agent)."""
    if agent_sandbox.mode() == "docker":
        try:
            agent_sandbox.remove_run(run.name)
        except Exception as e:  # noqa: BLE001  a stalled daemon: the container's lifetime ends it; result.json first
            why += f" (its container could not be removed: {e})"[:300]
    shutil.rmtree(WORK / "private" / "hidden" / run.name, ignore_errors=True)
    drop_codex_session(run)   # never resumed without its hidden fixtures: a new attempt replaces it
    # the earlier segments' results of a resumed attempt stay in segments_dir: its container may not be gone
    res = {"harness": harness, "model": model, "effort": effort, "split": split, "exit": rc, "wall_s": round(wall),
           "time_limit_s": time_limit_s, "run": str(run), "layers": list(layers), **(extra or {}), "infra": why}
    if run.is_dir():
        agent_sandbox.safe_write(run / "result.json", json.dumps(res, indent=1))
    return res


def finish(a: Attempt) -> dict:
    """The agent, then the hidden fixtures, the final diffs and result.json (written last). An agent run cut from
    outside raises AttemptCut (main writes the infra result.json). result.json records the prompt the agent got
    (prompt_record: a resumed segment's under `resume`, next to the first segment's) and the API route of its model
    (provider_record, taken as the agent starts)."""
    route = provider_record(a)
    own = prompt_record(a.prompt, a.run)
    prompt = {**(a.task_prompt or {}), "resume": own} if a.resume else own
    rc, extra, wall = run_agent(a)
    if extra.get("infra"):
        raise AttemptCut(str(extra["infra"]), rc, extra, wall)
    agent_sandbox.assert_gone(a.run.name)   # the run dir was the agent container's mount: it must be gone first
    if end := transcript_mod.agent_end(a.harness, a.run / "transcript.jsonl"):   # antigravity / pi
        if end["text"]:
            transcript_mod.append_final(a.run / "transcript.jsonl", a.harness, end["text"])
        if end["error"]:   # the CLI stopped on a failure (pi exits 0 then): agent_infra_failure reads it
            extra["agent_error"] = end["error"][:2000]
    # The agent must not pre-create run/hidden: shutil.move would then nest the REAL fixtures inside the agent's dir
    # (run/hidden/<hid>/...), leaving the agent's planted run/hidden/{state,block} as what `direct` scores (issue #15
    # item 2). The real hidden fixtures lived outside the run dir the whole time; a run/hidden now is an attack.
    if os.path.lexists(a.run / "hidden"):
        raise HarnessError(f"run/hidden already exists before the hidden fixtures were installed (planted by the agent?): {a.run / 'hidden'}")
    shutil.move(str(a.hid), str(a.run / "hidden"))
    a.hid = a.run / "hidden"
    _restore_segments(a.run)   # a resumed attempt: its earlier segments' results, kept out of the agent's reach too
    # safe_write: the run dir was the agent container's mount, so a final.*.diff / result.json the agent replaced with
    # a symlink must not make the host clobber another file (issue #15 item 4).
    for c in a.clients.used(a.task):   # committed work included
        for name in c.checkouts:
            agent_sandbox.safe_write(a.run / f"final.{name}.diff", make_patch(a.run / name, c.adapter.cache_dirs))
    res = {"harness": a.harness, "model": a.model, **effort_mod.record(a.effort, a.level), "split": a.split, "exit": rc,
           "wall_s": round(a.prev_wall + wall), "time_limit_s": a.limit_total or a.timeout, "run": str(a.run),
           "layers": list(a.layers), "provider": route, "prompt": prompt, **({"resumes": a.resume} if a.resume else {}),
           **extra,
           **({} if a.clients.is_default(a.task) else {"clients": a.clients.to_json()}),
           "hidden_groups": sorted(g for g, s in a.sides.items() if s == "hidden")}
    agent_sandbox.safe_write(a.run / "result.json", json.dumps(res, indent=1))
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m eip_bench.runtime.attempt", description="One agent attempt on one task.")
    ap.add_argument("task")
    ap.add_argument("--run-dir", type=Path, required=True, help="the run dir (created if missing; must be empty)")
    ap.add_argument("--harness", required=True, choices=HARNESSES)
    ap.add_argument("--model")
    ap.add_argument("--effort", choices=effort_mod.CHOICES, default=effort_mod.DEFAULT,
                    help="reasoning effort (default medium; 'default' = the model's own)")
    ap.add_argument("--split", default="1")
    ap.add_argument("--visible", type=int, default=0, help="visible EL fixture groups (0 = none)")
    ap.add_argument("--time-limit-s", type=int, help="agent wall limit (default: task.yaml agent_timeout_s, 10800)")
    ap.add_argument("--sandbox", choices=agent_sandbox.MODES, default=os.environ.get(agent_sandbox.MODE_ENV, "docker"))
    ap.add_argument("--el-client", default="geth", help="EL client (eip_bench.clients)")
    ap.add_argument("--cl-client", default="prysm", help="CL client (eip_bench.clients)")
    ap.add_argument("--label", default="", help="the run label (informational: identifies attempts in process listings)")
    ap.add_argument("--resume", action="store_true",
                    help="continue the run dir's attempt (Claude Code ended by an account limit, Codex by an API "
                         "connection or account failure) instead of a new one")
    a = ap.parse_args(argv)
    from ..clients import select
    sel = select(a.el_client, a.cl_client)
    from .lifecycle import exit_on_sigterm
    from .preflight import pin_go
    exit_on_sigterm()                                 # a cancelled attempt still removes its container
    pin_go()                                          # the pinned host Go, for the agent's builds
    os.environ[agent_sandbox.MODE_ENV] = a.sandbox    # read by agent_sandbox.mode()
    # the repo's container limits, one for every agent: an environment override strict mode refuses stops the attempt
    # here, before its workspace (no result.json: a harness error, never retried)
    limits = agent_sandbox.attempt_limits() if a.sandbox == "docker" else None
    if img := sel.agent_image(a.task):
        os.environ[agent_sandbox.IMAGE_ENV] = img     # the clients' toolchain image (agent_sandbox.image())
    att = None
    if a.resume and a.harness == "claude" and a.sandbox == "docker":
        _wait_for_sub_blocking(a.model, a.task)   # also when the caller did not wait (a direct --resume run)
    try:
        att = (resume_prepare if a.resume else prepare)(a.task, a.run_dir, harness=a.harness, model=a.model,
                                                         split=a.split, visible=a.visible, time_limit_s=a.time_limit_s,
                                                         clients=sel, effort=a.effort)
        att.limits = limits
        print(json.dumps(finish(att), indent=1))
    except BaseException as e:  # noqa: BLE001  cut from outside: an infra result.json (retried), never a score
        why = cut_reason(e)
        if why is None:
            raise
        import signal
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # the cleanup below must finish
        cut = e if isinstance(e, AttemptCut) else None
        res = write_infra_result(a.run_dir, why, harness=a.harness, model=a.model, effort=a.effort, split=a.split,
                                 time_limit_s=(getattr(att, "limit_total", None) or att.timeout) if att else a.time_limit_s,
                                 layers=att.layers if att else (), rc=cut.rc if cut else None,
                                 wall=(cut.wall if cut else 0.0) + float(getattr(att, "prev_wall", 0.0) or 0.0),
                                 extra={**(cut.extra if cut else {}),
                                        **({"resumes": att.resume} if getattr(att, "resume", 0) else {})})
        print(json.dumps(res, indent=1), flush=True)
        print(f"[infra] attempt cut from outside: {why}", file=sys.stderr, flush=True)
        raise SystemExit(143 if isinstance(e, SystemExit) else 130 if isinstance(e, KeyboardInterrupt) else 75) from None


# --- caller side ----------------------------------------------------------------------------------------------------
# An account limit in the words of Claude Code / codex, with up to four words between "your" and "limit" (2026-12-14:
# "You've hit your org's monthly spend limit"; the alternatives before it allowed one word at most)
HIT_YOUR_LIMIT = r"(?:You.ve |You )?(?:hit|reached) your (?:[\w'’.-]+ ){0,4}limit"
INFRA_RE = re.compile(r"rate_limit|usage_limit|HTTP 429|spend limit|login expired|Invalid API key|authentication_error|"
                      # any apostrophe: codex writes "You’ve hit your usage limit" (U+2019), Claude Code "You've"
                      r"overloaded_error|You.ve (hit|reached) your (\w+ )?limit|hit your usage limit|usage limit reached|weekly limit|"
                      r"monthly limit|" + HIT_YOUR_LIMIT + "|"
                      # a ChatGPT workspace seat over the spend cap its owner set (2026-12-10 18:03: 257 codex attempts
                      # ended in seconds, exit 1, on "You hit your spend cap set by the owner of your workspace. Ask an
                      # owner to increase your spend cap to continue."): an account limit like the usage limits; the
                      # whole phrase too, the reason logged then ("agent ended with 'You hit your spend cap'")
                      r"You hit your spend cap|spend cap|"
                      # codex exec losing the OpenAI connection mid-run (2026-12-02: "workspace routing discovery timed
                      # out" after 5 reconnects, then turn.failed and exit 1, on every host at once): the API's failure,
                      # never the model's; a model that ends its turn itself leaves turn.completed and exit 0
                      r"workspace routing discovery timed out|stream disconnected|error sending request|"
                      r"exceeded retry limit|unexpected status 5\d\d|"
                      # the codex ChatGPT login expiring mid-run (2026-12-03 14:00: every container's copy of the host's
                      # auth.json refreshed the same expired access token, so all but one got "refresh token was already
                      # used ... Please log out and sign in again"): the account's failure, never the model's
                      r"refresh token was already used|access token could not be refreshed", re.I)


# Antigravity and pi on the EF LiteLLM endpoint (2026-12-04): their API/account failures, on top of INFRA_RE for those
# harnesses only (claude / codex are classified exactly as before).
#   agy 1.5.24: its sign-in missing or invalid ("authentication failed or timed out", after a 60 s wait for a browser
#   login), expired or needing an update; egress blocked at start ("Eligibility check failed: Post ...: Filtered");
#   the network lost mid-run, after its own retries (exit 3, "There was a network issue connecting to the server" and
#   an `AGY_ERROR: {... "retryable":true}` line); the Gemini quota / capacity / rate limits in the words and gRPC
#   statuses agy reports; "invalid model selection" (a model id the account does not offer: the harness's, never the
#   model's).
#   pi 0.73.1 (exits 0 even then: the error is the final message's, `agent_error`): the OpenAI SDK's "<status> <message>"
#   of a LiteLLM error (auth, rate / budget / parallel-request limits, a missing model, upstream 5xx) or of OpenRouter's
#   402 (the account out of credit, 2026-12-10: "402 This request would exceed your available credits ...") and its
#   transport errors ("Connection error.", "Request timed out."), after pi's own retries.
HARNESS_INFRA_RE = {
    "antigravity": re.compile(
        r"authentication failed or timed out|Authentication required|Authentication expired|Please log back in|"
        r"Sign-in update needed|Verify your account|Eligibility check failed|network issue connecting to the server|"
        r"AGY_ERROR: .*\"retryable\":true|"
        r"\"status\":\"(UNAVAILABLE|RESOURCE_EXHAUSTED|UNAUTHENTICATED|DEADLINE_EXCEEDED)\"|"
        r"exhausted your quota|RESOURCE_EXHAUSTED|UNAUTHENTICATED|MODEL_CAPACITY_EXHAUSTED|MODEL_QUOTA_EXHAUSTED|"
        r"MODEL_RATE_LIMITED|QUOTA_EXHAUSTED|experiencing high traffic|prepaid balance is insufficient|"
        r"invalid model selection"),
    "pi": re.compile(
        r"(?:^|\")(?:401|402|403|404|408|429|5\d\d) |"
        r"litellm\.(RateLimitError|AuthenticationError|PermissionDeniedError|NotFoundError|ServiceUnavailableError|"
        r"InternalServerError|APIConnectionError|Timeout|BudgetExceededError)|"
        r"Budget has been exceeded|Max parallel request limit|Crossed (TPM|RPM)|Too Many Requests|Invalid model name|"
        r"Connection error\.|Request timed out\.|finish_reason: network_error|fetch failed|ECONNRESET|ECONNREFUSED|"
        # an OpenRouter provider failing mid-reply (2026-12-10 19:0x: 12 of 13 Qwen attempts ended on "Provider
        # finish_reason: error", every one on the provider Io Net; Featherless: "GPU performance limit" / "model is
        # busy"): the provider's failure, never the model's, though the reply carries content and tokens
        r"Provider finish_reason: error|GPU performance limit|model is busy|"
        r"ETIMEDOUT|EAI_AGAIN|ENOTFOUND|socket hang up"),
}


# A pi run that ended on an empty reply with no token counted (transcript.empty_reply) ended on the model API, not on
# the model: infra whatever pi recorded for it, also an error no pattern above knows (2026-12-10: OpenRouter out of
# credit, 138 Qwen attempts scored as the model's; "Failed to resolve API key for provider ...", a provider key file
# the CLI could not read: 24 rows of the results backup). Except these errors, which stay model outcomes as before: the
# conversation outgrew the model's context window, the provider's content filter stopped the reply.
PI_MODEL_ERROR_RE = re.compile(r"ContextWindowExceeded|maximum context length|context_length_exceeded|content_filter",
                               re.I)


# An account limit that ended a Claude Code attempt (user 2026-12-05: "just resume the attempt"): the attempt resumes in
# its run dir (resume_prepare) on another pool sub, instead of a new attempt from scratch
RESUMABLE_RE = re.compile(r"rate_limit|usage_limit|spend limit|spend cap|You.ve (hit|reached) your (\w+ )?limit|"
                          r"usage limit reached|weekly limit|monthly limit|HTTP 429|overloaded_error|" + HIT_YOUR_LIMIT,
                          re.I)


RESUME_WAIT_S = 6 * 3600   # how long a resume waits for a pool sub with quota left (the token pool adds subs back)
# Before a codex resume: codex gives up after its own reconnects (about 2 min), while the outages seen so far lasted
# about 10 min (studio 2026-12-08: every connection through the agent proxy stalled, 3 times in 2 hours)
CODEX_RESUME_WAIT_S = 300
CODEX_SESSIONS_MAX_AGE_S = 14 * 86400   # a session dir nothing removed (its caller killed mid-wait) is pruned after this


async def _wait_for_sub(model: str | None, exclude: str, task: str) -> bool:
    """Before a resume: a pool token that may run `model`, other than `exclude`, exists (the token pool drops subs whose
    window ran out and adds them back when it resets). Waits (no retry used) up to RESUME_WAIT_S; True when one is
    there, or when the host has no pool at all (its own token is all it has)."""
    if not agent_sandbox.TOKEN_POOL.is_dir() or not any(agent_sandbox.TOKEN_POOL.glob("*.token")):
        return True
    t0, said = time.time(), False
    while time.time() - t0 < RESUME_WAIT_S:
        old = os.environ.get(agent_sandbox.TOKEN_EXCLUDE_ENV)
        os.environ[agent_sandbox.TOKEN_EXCLUDE_ENV] = exclude
        try:
            ok = bool(agent_sandbox._pool_tokens(model))
        finally:
            if old is None:
                os.environ.pop(agent_sandbox.TOKEN_EXCLUDE_ENV, None)
            else:
                os.environ[agent_sandbox.TOKEN_EXCLUDE_ENV] = old
        if ok:
            return True
        if not said:
            print(f"[infra] {task}: no other sub with quota for {model} in the pool yet; the resume waits for one",
                  file=sys.stderr, flush=True)
            said = True
        await asyncio.sleep(60)
    return False


def _wait_for_sub_blocking(model: str | None, task: str) -> bool:
    """_wait_for_sub inside the attempt process of a resumed segment (EIPBENCH_CLAUDE_TOKEN_EXCLUDE already set by
    the caller): an `eip_bench run` started before this code still resumes at once, and must not fall back to the
    host's own token while every pool sub is out."""
    return asyncio.run(_wait_for_sub(model, os.environ.get(agent_sandbox.TOKEN_EXCLUDE_ENV, ""), task))


def _token_of(run: Path) -> str:
    """The pool token id the run's last segment used ('' when none)."""
    try:
        r = json.loads((Path(run) / "result.json").read_text())
    except (OSError, ValueError):
        return ""
    return str(((r.get("agent_sandbox") or {}).get("token_pool")) or "")


def agent_infra_failure(run: Path) -> str | None:
    """An agent run that ended because of the machine (an infra result.json: container died, Docker error, signal;
    issue #27) or of the API/account (rate or usage limit, auth), not the model: retry it. API/account only when the
    agent exited non-zero (not a timeout) AND the error the CLI itself ended on is such an error
    (transcript.final_error: the error of the event the run ended on, past Claude Code's bookkeeping events however
    many follow it, and the CLI's own stderr lines; never the tool output before them, which can name a 429 or a rate
    limit of its own), or (antigravity / pi) when the error the CLI stopped on (`agent_error`: pi exits 0 then) is one,
    or (pi, not a timeout) when its last reply is empty with no token counted (PI_MODEL_ERROR_RE aside). Wrong or empty
    patches are model outcomes and are never retried."""
    r = json.loads((run / "result.json").read_text())
    if r.get("infra"):
        return f"cut from outside: {r['infra']}"
    pats = [INFRA_RE, *([HARNESS_INFRA_RE[r["harness"]]] if r.get("harness") in HARNESS_INFRA_RE else [])]
    if r.get("agent_error") and not r.get("timed_out"):
        for p in pats:
            if m := p.search(str(r["agent_error"])):
                return m.group(0)
    if r.get("harness") == "pi" and not r.get("timed_out") and transcript_mod.empty_reply(run / "transcript.jsonl"):
        err = str(r.get("agent_error") or "")
        if not PI_MODEL_ERROR_RE.search(err):
            return f"empty reply with 0 tokens: {err[:200] or 'no error recorded'}"
    if r.get("exit") in (0, None) or r.get("timed_out"):
        return None
    final = transcript_mod.final_error(run / "transcript.jsonl")
    for p in pats:
        if m := p.search(final):
            return m.group(0)
    return None


class State:
    """Durable per-label checkpoint: task -> finished agent run dir. Lets an interrupted run resume without
    re-generating finished candidates (and without giving any task a second attempt). `abandoned` lists the runs that
    ended on an API/account error (an external quota gate may read it).

    Several processes may share one checkpoint (a restarted run next to one still finishing, a second Inspect process
    on the same label): `update()` merges under a file lock, so no process overwrites another's entries."""

    def __init__(self, path: Path | None):
        self.path = path
        self.d = self._read() if path else self._empty()

    @staticmethod
    def _empty() -> dict:
        return {"done": {}, "infra_retries": {}, "abandoned": []}

    def _read(self) -> dict:
        d = self._empty()
        if self.path and self.path.exists():
            d.update(json.loads(self.path.read_text()))
        return d

    def _lock(self):
        import contextlib
        import fcntl

        @contextlib.contextmanager
        def held():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path.with_name(self.path.name + ".lock"), "w") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                yield
        return held()

    @staticmethod
    def _merge(disk: dict, mine: dict) -> dict:
        out = State._empty()
        out["done"] = {**disk.get("done", {}), **mine.get("done", {})}
        tasks = set(disk.get("infra_retries", {})) | set(mine.get("infra_retries", {}))
        out["infra_retries"] = {t: max(disk.get("infra_retries", {}).get(t, 0), mine.get("infra_retries", {}).get(t, 0))
                                for t in sorted(tasks)}
        seen, ab = set(), []
        for a in [*disk.get("abandoned", []), *mine.get("abandoned", [])]:
            k = json.dumps(a, sort_keys=True)
            if k not in seen:
                seen.add(k)
                ab.append(a)
        out["abandoned"] = ab
        for k, v in {**disk, **mine}.items():   # any other field: this process's value wins
            out.setdefault(k, v)
        return out

    def refresh(self) -> dict:
        """Merge in what other processes saved since (under the lock); returns the merged view."""
        if self.path:
            with self._lock():
                self.d = self._merge(self._read(), self.d)
        return self.d

    def update(self, fn) -> None:
        """Apply fn(d) to the checkpoint and save it: read-merge-write under the lock (no lost concurrent updates)."""
        if not self.path:
            fn(self.d)
            return
        with self._lock():
            self.d = self._merge(self._read(), self.d)
            fn(self.d)
            tmp = self.path.with_name(f"{self.path.name}.tmp{os.getpid()}")
            tmp.write_text(json.dumps(self.d, indent=1))
            tmp.replace(self.path)


async def wait_gate(cmd: str | None, task: str) -> None:
    """Block until the agent gate command (quota guard) exits 0. Checked before every agent start."""
    if not cmd:
        return
    while True:
        p = await asyncio.create_subprocess_shell(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out, _ = await p.communicate()
        if p.returncode == 0:
            return
        print(f"[quota gate] {task}: waiting ({out.decode(errors='ignore').strip()[-200:]})", file=sys.stderr, flush=True)
        await asyncio.sleep(300)


def _name_part(x: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", x).strip("-.")[:40]


def new_run_dir(task: str, harness: str, split: str, model: str | None = None, label: str | None = None,
                clients: str = "") -> Path:
    """$EIPBENCH_WORK/runs/<name>-<harness>[-<model>][-<label>][-<clients>]-split<N>-<unix time>, created here (mkdir is
    the reservation: two attempts started in the same second, by one process or several, never get the same dir).
    `clients`: the Selection tag ('' for geth + Prysm)."""
    parts = [task_name(task), harness, *(_name_part(x) for x in (model, label, clients) if x and _name_part(x))]
    stem = "-".join(parts) + f"-split{split}"
    (WORK / "runs").mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    while True:
        d = WORK / "runs" / f"{stem}-{ts}"
        try:
            d.mkdir()
            return d
        except FileExistsError:
            ts += 1


ATTEMPT_GRACE_S = 60   # SIGTERM -> SIGKILL of a cancelled attempt (its own cleanup: container, transcript)
DOCKER_WAIT_S = 1800   # before retrying an attempt cut from outside: wait this long at most for Docker to answer

_DRAINING = False


def request_drain() -> None:
    """Start no new agent attempt in this process (the running ones finish): SIGUSR1 to `eip_bench run`."""
    global _DRAINING
    _DRAINING = True


def draining() -> bool:
    return _DRAINING


async def _docker_ready(timeout_s: float = DOCKER_WAIT_S) -> bool:
    """Wait until the Docker daemon answers (after a VM restart), at most timeout_s."""
    end = time.monotonic() + timeout_s
    while True:
        try:
            p = await asyncio.create_subprocess_exec(agent_sandbox.DOCKER, "version", "--format", "{{.Server.Version}}",
                                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if await asyncio.wait_for(p.wait(), 60) == 0:
                return True
        except (OSError, asyncio.TimeoutError):
            pass
        if time.monotonic() > end:
            return False
        print("[infra] waiting for Docker to answer before the retry", file=sys.stderr, flush=True)
        await asyncio.sleep(30)


async def _stop_attempt(p, run: Path, sandbox: str) -> None:
    """A cancelled attempt: SIGTERM to its process group (the attempt removes its container itself), a grace period,
    SIGKILL to the group, then remove any agent container / network of the run that is still there."""
    import signal

    def sig(s):
        try:
            os.killpg(p.pid, s)
        except (ProcessLookupError, PermissionError):
            pass
    if p.returncode is None:
        sig(signal.SIGTERM)
        try:
            await asyncio.wait_for(p.wait(), ATTEMPT_GRACE_S)
        except asyncio.TimeoutError:
            pass
    sig(signal.SIGKILL)
    if p.returncode is None:
        await p.wait()
    if sandbox == "docker":
        await asyncio.to_thread(agent_sandbox.remove_run, run.name)


async def run_attempt(task: str, *, harness: str, model: str | None, split: str = "1", visible: int = 0,
                      time_limit_s: int | None = None, sandbox: str = "docker", state: State | None = None,
                      gate_cmd: str | None = None, max_infra_retries: int = 3, label: str | None = None,
                      clients: Selection = DEFAULT, effort: str = effort_mod.DEFAULT) -> Path:
    """One finished agent attempt on `task` (its run dir): reused from `state` if already done, else started (after the
    quota gate) in its own process and retried while it ends on an API/account error (max_infra_retries). A
    checkpointed run that ended in an agent infra failure (`agent_infra_failure`: checkpointed before the harness read
    its end so) is not reused: a new attempt replaces it. Raises HarnessError when the attempt process leaves no
    result.json, and when the last allowed retry still ended on an API/account error (that run is not the model's work:
    it is never checkpointed or scored). Cancelling the caller stops the attempt's process group and removes its agent
    container. Off the default clients, the checkpoint key is `clients.key(task)` (task@<tag>) and the run dir name
    carries the tag."""
    if harness not in HARNESSES:
        raise ValueError(f"harness {harness!r}: expected one of {HARNESSES}")
    if sandbox not in agent_sandbox.MODES:
        raise ValueError(f"sandbox {sandbox!r}: expected one of {agent_sandbox.MODES}")
    check_model(model)   # before a run dir is named after it
    effort = effort_mod.check(effort)
    state = state or State(None)
    key, tag = clients.key(task), clients.tag(task)
    prev = state.refresh()["done"].get(key)
    if prev and (Path(prev) / "result.json").is_file():
        if not (why := agent_infra_failure(Path(prev))):
            print(f"[resume] {key}: reusing finished agent run {prev}", file=sys.stderr, flush=True)
            return Path(prev)
        # checkpointed before the harness read such an end as an agent infra failure: not the model's work, so a new
        # attempt replaces it, as it replaces one that ends so now (reused, it would be scored as the model's work)
        print(f"[resume] {key}: the finished agent run {prev} ended in an agent infra failure ({why!r}): attempting "
              "the task again", file=sys.stderr, flush=True)
    env = {**os.environ, agent_sandbox.MODE_ENV: sandbox, "EIPBENCH_WORK": str(WORK),
           "PYTHONPATH": os.pathsep.join([str(REPO / "src"), *filter(None, [os.environ.get("PYTHONPATH")])])}
    resume_run: Path | None = None   # the run an account limit / API failure ended: its next segment continues it
    exclude_tok = ""
    while True:
        if _DRAINING:
            raise HarnessError(f"host draining: no new attempt of {key} started (not attempted; run it again later)")
        if resume_run is None or harness != "claude":   # a Claude resume never uses the sub that ran out: no gate
            await wait_gate(gate_cmd, task)
        if _DRAINING:
            raise HarnessError(f"host draining: no new attempt of {key} started (not attempted; run it again later)")
        run = resume_run or new_run_dir(task, harness, split, model, label, tag)
        log = WORK / "logs" / "attempts" / f"{run.name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        argv = [sys.executable, "-m", "eip_bench.runtime.attempt", task, "--run-dir", str(run), "--harness", harness,
                "--split", str(split), "--visible", str(visible), "--sandbox", sandbox, *(["--model", model] if model else []),
                "--effort", effort,
                *(["--time-limit-s", str(time_limit_s)] if time_limit_s is not None else []),
                *(["--el-client", clients.el.name, "--cl-client", clients.cl.name] if tag else []),
                *(["--label", label] if label else []), *(["--resume"] if resume_run else [])]
        penv = {**env, agent_sandbox.TOKEN_EXCLUDE_ENV: exclude_tok} if resume_run and exclude_tok else env
        with open(log, "a" if resume_run else "w") as f:
            p = await asyncio.create_subprocess_exec(*argv, cwd=REPO, env=penv, stdout=f, stderr=subprocess.STDOUT,
                                                     start_new_session=True)
            try:
                await p.wait()
            except asyncio.CancelledError:   # the caller gave up on this sample: do not leave the agent running
                from .lifecycle import finish_anyway
                await finish_anyway(_stop_attempt(p, run, sandbox))

                def abandon_stopped(d, run=run):   # in-flight when the run was stopped: infra, attempted again later
                    d["abandoned"].append({"task": key, "run": str(run), "reason": "infra: harness stopped mid-attempt"})
                try:
                    state.update(abandon_stopped)
                except OSError:
                    pass
                raise
        if not (run / "result.json").is_file():
            raise HarnessError(f"the agent attempt left no result.json in {run} (see {log})")
        why = agent_infra_failure(run)
        if why:
            n = state.refresh()["infra_retries"].get(key, 0)

            def abandon(d, n=n, run=run, why=why):
                d["infra_retries"][key] = max(d["infra_retries"].get(key, 0), n + 1)
                d["abandoned"].append({"task": key, "run": str(run), "reason": f"infra: {why}"})
            state.update(abandon)
            if n >= max_infra_retries:   # out of retries: the machine / API failed, not the model; never scored as its work
                drop_codex_session(run)
                raise HarnessError(f"the agent attempt ended on an infra or API/account error ({why!r}) after {n} retries: {run}")
            if harness == "claude" and sandbox == "docker" and RESUMABLE_RE.search(why) and has_session(run):
                exclude_tok, resume_run = _token_of(run), run
                print(f"[infra] {task}: agent ended with {why!r}; resuming the same attempt on another sub "
                      f"(retry {n + 1}/{max_infra_retries}, not {exclude_tok or 'its sub'})", file=sys.stderr, flush=True)
                await asyncio.sleep(10)
                if not await _wait_for_sub(model, exclude_tok, task):   # no sub came back in RESUME_WAIT_S: the gate
                    resume_run, exclude_tok = None, ""                   # path (a fresh attempt) as before
                continue
            # codex: the API connection or the account failed (never a cut: its hidden fixtures are gone): the same
            # thread continues in the same run dir once the outage is likely over and the gate passes
            if harness == "codex" and sandbox == "docker" and not why.startswith("cut from outside") and codex_thread(run):
                resume_run, exclude_tok = run, ""
                print(f"[infra] {task}: agent ended with {why!r}; resuming its codex session in {CODEX_RESUME_WAIT_S} s "
                      f"(retry {n + 1}/{max_infra_retries})", file=sys.stderr, flush=True)
                await asyncio.sleep(CODEX_RESUME_WAIT_S)
                continue
            resume_run, exclude_tok = None, ""
            drop_codex_session(run)
            print(f"[infra] {task}: agent ended with {why!r}; retry {n + 1}/{max_infra_retries} after the gate", file=sys.stderr, flush=True)
            await asyncio.sleep(60)
            if why.startswith("cut from outside") and sandbox == "docker":
                await _docker_ready()
            continue
        state.update(lambda d, run=run: d["done"].__setitem__(key, str(run)))
        drop_codex_session(run)
        return run


if __name__ == "__main__":
    main()
