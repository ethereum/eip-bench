# EIP Bench dataset

The [release pinned by this checkout](../src/eip_bench/dataset.lock.json) contains
**195 synthetic EIPs** and uses **test set 6**. Each task describes a change that
activates at BenchFork. The same task can be attempted on several supported clients.

| To do this | You need |
| --- | --- |
| Run the [portable tests](../README.md#run-the-portable-tests) | The harness checkout and Python dependencies |
| Read task statements or inspect client bases | The public package |
| Install the dataset for the harness | Matching public and private packages |
| [Run an evaluation](../README.md#run-one-task) | The installed dataset, separately provisioned fixtures and vectors, a prepared scoring host and agent credentials |

Keep evaluation data out of training sets. Restrict private files, reference patches,
generated fixtures and completed run directories to evaluators.

## Task layout

Each package has nine task files in Parquet format, one per combination of size and layer.
The [size buckets](../tests/test_layout.py) are `small` (75 tasks), `medium` (75) and
`large` (45). The layers are execution (`el`), consensus (`cl`) and cross-layer (`cross`).
In the dataset cards, size is the configuration and layer is the split.

The public and private files for a split join one-to-one on `instance_id`, a globally
unique task name. For example, the harness restores `access-list-cap` from
`public/small/el.parquet` and `private/small/el.parquet` into
`tasks/eip/el/small/access-list-cap/`. The directory puts the layer before the size.
Use `--tasks access-list-cap` for that task or `--tasks eip/el/small` for the whole split.

## Read the public package

From the repository root, list the small EL tasks in a local public package with PyArrow.
This reads only the three selected columns and needs no scoring data.

```sh
uv run --frozen --extra dataset python - <<'PY'
import pyarrow.parquet as pq

tasks = pq.read_table(
    "../release/public/small/el.parquet",
    columns=["instance_id", "title", "clients_supported"],
)
for task in tasks.to_pylist():
    print(task["instance_id"], task["title"], ", ".join(task["clients_supported"]))
PY
```

The [public schema](../src/eip_bench/dataset.py) has an explicit field allowlist.

| Fields | Meaning |
| --- | --- |
| `instance_id`, `title`, `size`, `layer` | Task name, display title and split coordinates |
| `problem_statement` | Full text of the agent's `spec.md` |
| `clients_supported` | Client names with a starting scaffold for this task |
| `client_bases` | One entry per checkout with `client`, `checkout`, `repo`, `commit` and ordered `patches`. Each patch has a `name` and text `content`. |
| `spec_bases` | Upstream commits for the execution and consensus specifications |
| `test_counts` | Hidden test totals by component. A null field means the component is absent for this task. |
| `agent_limits` | Container limits (`cpus`, `memory`) and the task timeout in seconds (`timeout_s`) |
| `harness_version`, `task_revision`, `canary` | Harness commit recorded at export, content revision and contamination marker |

## Install a release for scoring

Place both packages outside the checkout. Keep each package's `README.md` alongside its
size directories. The private package also contains `references.parquet` and
`testset.lock.json`. From the repository root, run the installer and keep the same
`EIPBENCH_WORK` for subsequent commands.

```sh
export EIPBENCH_WORK="${EIPBENCH_WORK:-$HOME/eip-bench-work}"
uv run --frozen --extra dataset python -m eip_bench dataset --dataset ../release
```

With one directory argument, the installer looks for `public/` and `private/` beneath it.
For separate locations, point each flag directly at a package root.

```sh
uv run --frozen --extra dataset python -m eip_bench dataset \
  --dataset ../release/public --private-dataset ../release/private
```

Either package root can also be a Hugging Face dataset reference of the form
`hf:org/dataset@<full-commit-sha>`. Supply both flags for a Hub install. Each Hub
reference requires a 40-character lowercase commit ID and access to that dataset.

The installer prints the verified cache directory under `$EIPBENCH_WORK/datasets/`.
Its key includes the absolute checkout path and task revision. Workers find this cache
locally, so omit `--dataset` on later runs. Passing it again makes the installer reread
and verify both source packages.

### Private inputs on the scoring host

- Each private task row carries `instance_id`, `harness_version`, `task_revision`, `canary`
  and a `files` list. Each file has a relative `path`, binary `content` and an `executable`
  flag. The installer restores `task.yaml`, `tests.json`, component definitions and any
  task-specific verifiers beside `spec.md`.
  The keys and counts in `tests.json` determine [how the task is scored](architecture.md#how-a-patch-is-scored).
- `references.parquet` stores each specification patch once per repository and target
  Git tree, with its SHA-256 digest. The installer restores these under `spec-patches/`.
  Only evaluators use these patches to reconstruct the reference implementations.
- Generated data lives under the work directory, outside the dataset cache. Examples
  include `fixtures/<task>/`, `cl-vectors/<task>/` and `fuzz-corpus/<task>/`.
  [Configuration](../src/eip_bench/config.py) lists all locations and handles task-specific
  CL vector directories. Provision these files separately before scoring.

To verify the private references and prepare the scoring drivers on a new host, initialize
the upstream submodules and run the two commands below after installing the dataset.

```sh
git submodule update --init
uv run --frozen python -m eip_bench specs verify
uv run --frozen python -m eip_bench specs prepare
```

[`specs verify`](../src/eip_bench/workspace/specs.py) applies the shared BenchFork patch
and any task patch to the pinned upstream commits in temporary Git indexes. It checks
each resulting tree ID. `specs prepare` installs the Python environment on the default
patched execution-specs tree. The benchmark images and generated test data are separate
host dependencies.

## What the locks check

| Check | What it covers |
| --- | --- |
| [`dataset.lock.json`](../src/eip_bench/dataset.lock.json) in the harness | The installer checks the SHA-256 of every listed file, including both dataset cards, before parsing Parquet. It checks row versions, task IDs, split membership and reference patches during restoration. |
| Installed revision | The harness checks the restored `tasks/` and `spec-patches/` trees by path, content and executable bit. It also checks that the cache's `src` link points to this checkout. |
| [`testset.lock.json`](../src/eip_bench/runtime/provenance.py) in the private package | Strict scoring checks the versioned set of task inputs, including `tests.json`, scoring files and, when pinned, the file count and manifest of hidden data paths and sizes. |

For a package checksum mismatch, check that both packages match the checkout's pin.
For a hidden data mismatch, check the fixture directories under `EIPBENCH_WORK`.
The optional `fixture_manifest.parquet` from `--fixtures-from` records per-file content
hashes. It contains no fixture payloads.

## Maintaining a release

Use a private authoring directory containing `tasks/` and `spec-patches/` outside the
repository. Changes to `spec.md` change the dataset revision and require new attempts.
Changes to scoring inputs also require updating the test-set lock.

1. Run [`scripts/lock_testset.py`](../scripts/lock_testset.py) with `--source DIR`.
   Add `--work DIR` to refresh the hidden data manifests. Omitting it preserves existing
   hidden data entries. Record each new version and its cause in the
   [test-set history](../tests/fixtures/testset_versions.jsonl).
2. Run [`scripts/export_dataset.py`](../scripts/export_dataset.py) with the `dataset`
   extra, a new output directory outside the checkout and source, `--source DIR` and
   `--harness-version` followed by the full harness commit ID. It writes both packages
   and a new `dataset.lock.json`. Review the pin for the corresponding harness release.

## License

EIP Bench dedicates its original dataset content to the public domain under
[CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/).
Upstream code retains its own license. The harness uses the [MIT license](../LICENSE).
