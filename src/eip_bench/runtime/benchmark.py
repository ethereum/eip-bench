"""The eip_bench Inspect task: one sample per EIP task, an agent attempt as the solver, plugins as the scorers.

    inspect eval eip_bench/eip_bench --model none -T bucket=small -T agent_model=claude-haiku-5-5 --max-samples 40

Solver: one agent attempt per sample (eip_bench.runtime.attempt: workspace, sandboxed agent, final diffs, result.json) in a
run dir under $EIPBENCH_WORK/runs. Concurrent agents are capped by `parallel` (the rest of the samples can be scoring
meanwhile, so give --max-samples headroom above it). `replay` scores existing run dirs instead (no agent): report JSON
files (rows with task + run) or TASK=RUN_DIR pairs.
Scorers: the registered plugins (eip_bench.plugin), all of the default set unless `plugins` names them.
Inspect's own model is unused (--model none): the agent's model is `agent_model`.
Clients: `el_client` / `cl_client` (default geth / prysm, eip_bench.clients). Off the default, a sample's id is
`<task>@<clients tag>` and a task the chosen client cannot start (no task-specific scaffold for it) is skipped with its
reason (printed, and listed in the eval metadata `skipped`). An EL-only task's sample and row name the default CL
client whatever `cl_client` is (clients.Selection.for_task).
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.solver import Generate, TaskState, solver
from inspect_ai.util import concurrency

from ..config import WORK, all_tasks, task_bucket, task_config, task_layers, task_name, task_path
from ..plugins.protocol import load_plugins, store_set, with_every_pass

# the conformance_only preset: the score components that need neither a full node nor a devnet
CONFORMANCE = ("direct", "hive", "cl", "diff_size")


def _names(x: str | list | tuple) -> list[str]:
    """Comma-separated string (CLI) or list (inspect eval -T a,b passes a list)."""
    items = x.split(",") if isinstance(x, str) else [str(i) for i in x]
    return [i.strip() for i in items if i.strip()]


def select_tasks(tasks: str | list = "", bucket: str = "") -> list[str]:
    """`tasks`: task names, or path prefixes under tasks/ ("eip/cl",
    "eip/el/small"); else every EIP task of `bucket` (small/medium/large)."""
    every = all_tasks()
    if want := _names(tasks):
        out: list[str] = []
        for w in want:
            under = [t for t in every if (task_path(t) + "/").startswith(w.rstrip("/") + "/")] if "/" in w else []
            out += under or [task_name(w)]           # task_name raises ValueError for an unknown task
        return list(dict.fromkeys(out))
    return [t for t in all_tasks("eip") if not bucket or task_bucket(t) == bucket]


def replay_runs(spec: str | list) -> dict[str, str]:
    """task -> run dir from report JSON files (rows with task + run) and/or TASK=RUN_DIR pairs. Old task names
    (before a rename) resolve to the current one."""
    out: dict[str, str] = {}
    for part in _names(spec):
        if "=" in part:
            k, v = part.split("=", 1)
            out[task_name(k)] = v
        else:
            for p in sorted(glob.glob(os.path.expanduser(part))) or [part]:
                for row in json.loads(Path(p).read_text()):
                    out[task_name(row["task"])] = row["run"]
    return out


def agent_infra(run: Path | None) -> str | None:
    """Why the attempt in `run` ended in an agent infra failure (the machine, the model API or the account, never the
    model), None when it did not or left no result.json: the harness's own reading of how an attempt ended
    (attempt.agent_infra_failure), which run_attempt retries and never scores as the model's work."""
    if run is None or not (run / "result.json").is_file():
        return None
    from .attempt import agent_infra_failure
    return agent_infra_failure(run)


def record_attempt(state: TaskState, run: Path | None, harness: str, clients=None) -> None:
    """Put what the attempt left into the sample store: plugins read it, the log keeps it. The row's clients are the
    run dir's (result.json), or the run options' (`clients`) when the attempt left no run dir, with the default CL
    client for an EL-only task (clients.Selection.for_task). An attempt that ended in an agent infra failure
    (`agent_infra`) says so in the row, with why (row["agent_infra"]): a report skips it for any attempt of its task and
    client pair that did not (reporting.headline.rows_from_logs)."""
    from ..clients import DEFAULT, of_run
    from ..reporting.usage import run_usage
    from ..workspace.patch import effective_patch
    task = state.metadata["task"]
    r = json.loads((run / "result.json").read_text()) if run and (run / "result.json").is_file() else {}
    sel = (of_run(run) if run else (clients or DEFAULT)).for_task(task)
    infra = agent_infra(run)
    # every checkout the attempt left, by its tree or by its final diff alone (a run dir whose client trees were
    # deleted is still scored from its diffs): an empty_patch row (headline v2) must never miss a checkout
    patches = {repo: effective_patch(run, repo).decode(errors="replace") for repo in (*sel.el.checkouts, *sel.cl.checkouts)
               if run and ((run / repo).is_dir() or (run / f"final.{repo}.diff").is_file())}
    store_set(state, "run", str(run) if run else None)
    store_set(state, "result", r)
    store_set(state, "harness", harness)
    store_set(state, "patches", patches)
    store_set(state, "row", {"task": task, "layers": list(task_layers(task)), "run": str(run) if run else None,
                             "wall_s": r.get("wall_s"), "time_limit_s": r.get("time_limit_s"),
                             "model": r.get("model"), "harness": r.get("harness") or harness,
                             # the level the agent ran at (effort.record: "default" when none was passed) and the one
                             # asked for (result.json records effort_requested only when they differ). Absent: no
                             # result.json (no attempt), or one from before efforts were recorded
                             **({"effort": r["effort"], "effort_requested": r.get("effort_requested") or r["effort"]}
                                if r.get("effort") else {}),
                             "tokens": run_usage(run, r.get("model")) if run else None,
                             "agent_sandbox": r.get("agent_sandbox") or {"mode": "host"},
                             **({"agent_infra": infra} if infra else {}),
                             # the model's API route and the prompt's hash (attempt.provider_record, prompt_record)
                             **{k: r[k] for k in ("provider", "prompt") if r.get(k)},
                             **({} if sel.is_default(task) else {"clients": sel.to_json()})})
    state.output.completion = f"run {run}: exit {r.get('exit')}, {r.get('wall_s')} s" if run else "no attempt"


@solver
def attempt(harness: str = "claude", agent_model: str = "", split: str = "1", visible: int = 0,
            time_limit_s: int | None = None, sandbox: str = "docker", parallel: int = 10, replay: dict | None = None,
            state_file: str = "", agent_gate: str = "", max_infra_retries: int = 3, label: str = "",
            el_client: str = "geth", cl_client: str = "prysm", effort: str = "medium"):
    """One agent attempt per sample (or a replayed run dir). A failed attempt (no result.json, a crash) is a harness
    error: it is reported as an infra error (no score, rescore), never as a candidate failure. A replayed run dir whose
    attempt ended in an agent infra failure (`agent_infra`) is an attempt error too: never scored as the model's work,
    as run_attempt never scores one of its own."""
    from ..clients import of_run, select
    from .attempt import State
    clients = select(el_client, cl_client)
    checkpoint = State(Path(state_file)) if state_file else None   # one instance: samples share the checkpoint file

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        task = state.metadata["task"]
        if replay is not None:
            run = Path(replay[task])
            ran = of_run(run)
            if ran.tag(task) != clients.tag(task):   # the run dir's clients (result.json), not the run options'
                store_set(state, "attempt_error", f"replayed run {run} was attempted on {ran.label()}, the run options "
                                                  f"select {clients.label()}")
            elif why := agent_infra(run):
                store_set(state, "attempt_error", f"replayed run {run} ended in an agent infra failure ({why}): not "
                                                  "the model's work, attempt the task again")
            record_attempt(state, run, harness)
            return state
        from .attempt import run_attempt
        try:
            async with concurrency("eip-bench-agent", parallel):
                run = await run_attempt(task, harness=harness, model=agent_model or None, split=split, visible=visible,
                                        time_limit_s=time_limit_s, sandbox=sandbox, state=checkpoint,
                                        gate_cmd=agent_gate or None, max_infra_retries=max_infra_retries,
                                        label=label or None, clients=clients, effort=effort)
        except Exception as e:  # noqa: BLE001
            store_set(state, "attempt_error", f"{type(e).__name__}: {e}"[:500])
            run = None
        record_attempt(state, run, harness, clients)
        return state
    return solve


def _plugin_names(plugins: str | list, conformance_only: bool) -> list[str]:
    """The plugins of the run: `plugins`, else the default set (or the conformance preset), and always EVERY_PASS, last
    (protocol.with_every_pass)."""
    reg = load_plugins()
    names = _names(plugins) or [n for n in (CONFORMANCE if conformance_only else reg) if reg[n].default]
    if unknown := [n for n in names if n not in reg]:
        raise ValueError(f"unknown plugins {unknown}; registered: {sorted(reg)}")
    return with_every_pass(names)


def _prepare_host(plugins: list[str], agent_harness: str | None, clients=None, tasks=(), agent_model: str | None = None) -> None:
    """Pinned Go and Docker host (inherited by attempts and workers), a temp dir Docker can see, and preflight (plus
    the preflight hooks of non-default clients and, for sandboxed agents, the clients' agent images of `tasks` and the
    agents' container limits)."""
    import tempfile

    from ..clients import ClientNotSupported
    from .preflight import check, pin_docker_host, pin_go
    from .provenance import require_clean, require_locked
    try:
        require_clean()   # strict mode (the default): a tree of no known or no pushed commit scores nothing
        require_locked(tasks)   # nor a task whose inputs are not the ones tasks/testset.lock.json pins
    except RuntimeError as e:
        raise RuntimeError(f"preflight failed (nothing started):\n- {e}") from None
    pin_go()
    pin_docker_host()
    (WORK / "tmp").mkdir(parents=True, exist_ok=True)   # bind mounts of the macOS default temp dir arrive empty in Docker
    os.environ["TMPDIR"] = str(WORK / "tmp")
    tempfile.tempdir = None
    errs = check(needs_specs=bool({"fullnode", "rpc", "pair", "perf_scale", "byzantine_security",
                                   "multi_node_devnet", "cross_interop", "multi_fork_lifecycle"} & set(plugins)),
                 agent_sandbox_harness=agent_harness, agent_model=agent_model)
    errs += [e for c in ((clients.el, clients.cl) if clients else ()) if not c.is_default for e in c.adapter.preflight()]
    if agent_harness and clients:   # the image each attempt will get (attempt.main: Selection.agent_image)
        from .agent_sandbox import check_image, check_limits
        images = set()
        for t in tasks:
            try:
                images.add(clients.agent_image(t))
            except ClientNotSupported as e:
                errs.append(str(e))
        errs += [e for img in sorted(images - {None}) for e in check_image(img)]
        errs += check_limits()   # and the agents' container limits (attempt.main: attempt_limits)
    if errs:   # an environment problem would otherwise score every candidate 0 on some component
        raise RuntimeError("preflight failed (nothing started):\n- " + "\n- ".join(errs))


@task
def eip_bench(tasks: str = "", bucket: str = "", harness: str = "claude", agent_model: str = "", split: str = "1",
              visible: int = 0, time_limit_min: float = 0, sandbox: str = "docker", parallel: int = 10, plugins: str = "",
              conformance_only: bool = False, replay: str = "", label: str = "", agent_gate: str = "",
              max_infra_retries: int = 3, el_client: str = "geth", cl_client: str = "prysm", effort: str = "medium") -> Task:
    """eip-bench: agents implement synthetic EIPs in geth / Prysm, scored by hidden conformance and system tests.

    Args:
        tasks: task names or tasks/ path prefixes (eip/cl/small), default every task of `bucket`.
        bucket: small, medium or large (default: all tasks).
        harness: claude, codex, antigravity (agy: Gemini) or pi (open models on the EF LiteLLM endpoint).
        agent_model: the agent's model, e.g. claude-haiku-5-5.
        split: the visible/hidden split seed.
        visible: visible test groups given to the agent (0 = none).
        time_limit_min: agent wall limit per task in minutes (default: task.yaml agent_timeout_s, else 180).
        sandbox: docker (one container per attempt, allowlisted model-API egress) or host.
        parallel: concurrent agents.
        plugins: plugin names (default: every default plugin).
        conformance_only: only the conformance plugins (no full node, devnet, resource or attack scoring).
        replay: score existing run dirs instead of running agents (report JSONs or TASK=RUN_DIR).
        label: run label; with it, finished attempts are checkpointed in $EIPBENCH_WORK/queue/<label>.state.json and reused.
        agent_gate: shell command that must exit 0 before each agent start (quota guard), retried every 5 min.
        max_infra_retries: retries of an agent run that ended on an API/account error.
        el_client: the execution-layer client (eip_bench.clients; default geth).
        cl_client: the consensus-layer client (default prysm).
        effort: the agent's reasoning effort, low|medium|high|xhigh|max (default medium) or "default" (the model's own).
    """
    import sys

    from ..clients import select, task_unsupported
    from ..reporting.headline import HEADLINE
    from .attempt import check_model
    from .effort import check
    clients = select(el_client, cl_client)
    effort = check(effort)
    check_model(agent_model or None)   # a malformed id starts nothing (L1, #328)
    names = _plugin_names(plugins, conformance_only)
    runs = replay_runs(replay) if replay else None
    chosen = select_tasks(tasks, bucket) if runs is None or tasks or bucket else list(runs)
    if runs is not None:
        if _names(tasks) and (missing := [t for t in chosen if t not in runs]):   # never drop a named task silently
            raise ValueError(f"replay has no run dir for {missing}")
        chosen = [t for t in chosen if t in runs]
    skipped = {t: why for t in chosen if (why := task_unsupported(t, clients))}
    for t, why in skipped.items():
        print(f"[clients] skipping {t} on {clients.label()}: {why}", file=sys.stderr, flush=True)
    chosen = [t for t in chosen if t not in skipped]
    if skipped and not chosen:
        raise ValueError(f"every selected task is unsupported on {clients.label()}: {skipped}")
    _prepare_host(names, harness if sandbox == "docker" and runs is None else None, clients, chosen, agent_model=agent_model or None)
    samples = [Sample(id=clients.key(t), input=f"Implement the EIP of tasks/{t}/spec.md", metadata={
        "task": t, "layers": list(task_layers(t)), "bucket": task_config(t).get("bucket"),
        **({} if clients.is_default(t) else {"clients": clients.for_task(t).to_json()})}) for t in chosen]
    state_file = str(WORK / "queue" / f"{label}.state.json") if label and runs is None else ""
    if state_file:
        Path(state_file).parent.mkdir(parents=True, exist_ok=True)
    reg = load_plugins()
    from ..plugins.protocol import set_active_plugins
    set_active_plugins(names)
    return Task(
        dataset=MemoryDataset(samples, name=f"eip-bench-{bucket or 'all'}"),
        solver=attempt(harness=harness, agent_model=agent_model, split=split, visible=visible,
                       time_limit_s=round(time_limit_min * 60) or None, sandbox=sandbox, parallel=parallel, replay=runs,
                       state_file=state_file, agent_gate=agent_gate, max_infra_retries=max_infra_retries, label=label,
                       el_client=clients.el.name, cl_client=clients.cl.name, effort=effort),
        scorer=[reg[n].factory() for n in names],
        fail_on_error=False,
        metadata={"plugins": {n: reg[n].version for n in names}, "headline": HEADLINE, "label": label,
                  **({} if clients.is_default() else {"clients": clients.to_json(), "skipped": skipped})},
    )
