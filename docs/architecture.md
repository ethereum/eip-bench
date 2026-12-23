# EIP Bench architecture

Each EIP Bench attempt pairs a coding agent with a synthetic EIP and one or more Ethereum
clients. The harness captures the agent's edits as patches, rebuilds the clients from
pinned source and runs hidden checks. Evaluators can score the same attempt again without
calling the model.

```mermaid
flowchart TD
    task["Task specification and client bases"] --> agent["Agent workspace in Docker"]
    agent -->|One diff per checkout| tree["Rebuild from the pinned base"]
    tree -->|Filtered patch applied| workers["Scoring workers"]
    hidden["Private verifiers, references and fixtures"] --> workers
    workers -->|Component results| log["Inspect .eval log"]
    agent -->|Attempt metadata and diffs| log
    log --> report["Markdown report and JSON rows"]
```

## From a task to an attempt

The [CLI](../src/eip_bench/__main__.py) runs the [Inspect AI task](../src/eip_bench/runtime/benchmark.py)
with `model="none"`. Inspect schedules samples and records results. The agent CLI selected by
`--harness` (`claude`, `codex`, `antigravity` or `pi`) calls the model specified by `--agent-model`.

1. **Select tasks.** `--tasks` accepts names such as `access-list-cap` and path prefixes such
   as `eip/el/small`. If you omit `--tasks`, the harness selects all tasks in the requested
   `--bucket` or all sizes by default. Each supported task becomes one Inspect sample.
2. **Choose clients.** The [client registry](../src/eip_bench/clients/__init__.py) pairs an
   execution layer (EL) client with a consensus layer (CL) client. EL-only tasks use just
   the EL client. CL and cross-layer tasks get both clients so they can run together.
   The harness reports tasks it skips because a client lacks a required scaffold.
3. **Check the host.** By default, [strict mode](../src/eip_bench/runtime/provenance.py)
   requires a known harness commit on a remote-tracking branch and scoring inputs that
   match the [test-set lock](dataset.md#what-the-locks-check).
   [Preflight](../src/eip_bench/runtime/preflight.py) checks Go, Docker bind mounts and,
   as needed, the scoring Python environment, agent images, credentials and resource limits.

| Option | Default | Other clients |
| --- | --- | --- |
| `--el-client` | `geth` | `nethermind`, `reth` |
| `--cl-client` | `prysm` | `lighthouse` |

`--parallel` limits simultaneous agents. `--max-samples` limits all samples in flight
and defaults to three times `--parallel`, so new agents can start while earlier patches
are being scored.

## What the agent can see

[Attempt preparation](../src/eip_bench/runtime/attempt.py) creates a run directory under
`$EIPBENCH_WORK/runs/` (the work directory defaults to `~/eip-bench-work`). Each checkout
starts at a [pinned upstream commit with scaffold patches](../src/eip_bench/workspace/base_trees.py).
The scaffolds define the synthetic BenchFork activation point. The agent implements the
change in `spec.md` while preserving behavior on earlier forks.

The default [Docker sandbox](../src/eip_bench/runtime/agent_sandbox.py) mounts the run
workspace and routes model API traffic through a harness-specific allowlist proxy.
By default the agent sees no example fixtures. `--visible` controls how many EL fixture
groups appear in `fixtures-visible/`. The harness keeps hidden EL fixtures and the
original base identifiers outside the agent's mount.

After removing the container, the harness moves the hidden EL fixtures into `hidden/`,
writes `final.<checkout>.diff` for each checkout and writes `result.json` last. The
[diff](../src/eip_bench/workspace/patch.py) covers committed and uncommitted edits
relative to the workspace's initial commit. **Treat completed run directories as private.**

## How a patch is scored

For each checkout, [ScoredTree](../src/eip_bench/workspace/scored_tree.py) exports a clean
copy of the pinned base and applies the patch with the client adapter's protected paths
filtered out. For example, edits to geth's `cmd/evm/` would otherwise change the program
that judges fixtures. Task-specific exceptions can allow individual paths.

The keys in the task's `tests.json` select the applicable [built-in components](../src/eip_bench/plugins/builtin.py).
[Plugins](../src/eip_bench/plugins/protocol.py) dispatch blocking work to separate
[worker processes](../src/eip_bench/plugins/worker.py) through a pool of host-wide scoring slots.
Each [component](../src/eip_bench/plugins/components.py) uses the client selection recorded
for the attempt.

| Components | What they check |
| --- | --- |
| `direct`, `hive`, `cl` | EL state and block fixtures, block import through [Hive](../src/eip_bench/hive/), and consensus spec vectors |
| `fullnode`, `rpc` | Block building, transaction admission and JSON-RPC behavior in a [shared node run](../src/eip_bench/fullnode/) |
| `pair` | EL and CL behavior together on a [devnet](../src/eip_bench/devnet/) across the fork |
| `resource`, `attacks` | Resource limits and adversarial inputs |
| `diff_fuzz`, `perf_scale`, `byzantine_security` | Differential testing, scaling and security properties on large tasks |
| `multi_node_devnet`, `cross_interop`, `multi_fork_lifecycle` | Multiple nodes, interoperability with reference clients and behavior across successive forks |

The `provenance` plugin runs last on every pass. It records the harness, task inputs,
test set, plugins and Docker images used. The report lists provenance and `diff_size`
separately from the score.

To add a metric, register an Inspect scorer with `@eip_plugin` and load it with
`--load FILE.py` or the `eip_bench.plugins` entry point group. The headline formula is
versioned separately, so adding a plugin leaves the score unchanged.

## Reading a report

`run` writes Inspect logs under `$EIPBENCH_WORK/logs/` by default. Pass one or more
`.eval` paths for a single model to [report](../src/eip_bench/reporting/report.py)
to generate Markdown and JSON under `$EIPBENCH_WORK/reports/`. The report uses the latest
scoring pass for each run and keeps the first valid attempt per task and client pair.

- The [v2 score](../src/eip_bench/reporting/headline.py) gives equal weight to each
  applicable component. `score_conformance` uses just `direct`, `hive` and `cl` where present.
- The [summary](../src/eip_bench/reporting/summary.py) counts individual hidden tests.
  A task is solved only if every applicable test passes. For example, 9/10 on `direct`
  and 1/2 on `hive` alone yield a score of 0.700 and 10/12 tests passed. The task is unsolved.
- An empty patch across all checkouts earns zero. A candidate patch or build failure
  earns zero for the affected component. A scorer infrastructure error, a missing required
  component or a count mismatch leaves the row unscored. The summary counts it as an
  unsolved task and excludes it from test totals and score averages.

For multiple models, [compare](../src/eip_bench/reporting/compare.py) ranks them on tasks
they all scored within each size, layer, client pair and effort level. Reports and
comparisons require a single headline version and test set.

## Reusing an attempt

Use `run --replay TASK=RUN_DIR` to score an existing run directory or `rescore` to rerun
plugins on an Inspect log. Keep the referenced run directories available for workers.
By default, `rescore` reuses successful shared steps and overwrites the log. Use `--fresh`
to recompute shared steps and `--out` to keep the original log.

```sh
uv run --frozen python -m eip_bench rescore original.eval --fresh --out rescored.eval
uv run --frozen python -m eip_bench report rescored.eval
```
