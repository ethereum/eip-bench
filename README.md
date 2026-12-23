# EIP Bench

EIP Bench measures how well coding agents implement proposed Ethereum protocol changes. Agents work from a synthetic Ethereum Improvement Proposal (EIP) in real execution and consensus clients. Hidden tests score each patch.

- [Architecture](docs/architecture.md) follows an attempt from client selection through sandboxing, scoring and reporting.
- [Dataset](docs/dataset.md) describes the public tasks, private scoring inputs and how to install a pinned release.

## Run the portable tests

From the repository root, use Git, Python 3.12 and [uv](https://docs.astral.sh/uv/). This suite runs without Docker, submodules, credentials or private data.

```sh
uv sync --frozen --extra dataset
EIPBENCH_WORK="$(mktemp -d)" uv run --frozen --extra dataset pytest --without-dataset -q -m "not docker"
```

## Run one task

Use a host with the benchmark images, evaluation fixtures and Codex credentials. Place the task and scoring packages in `../release/public` and `../release/private`.

```sh
uv run --frozen --extra dataset python -m eip_bench dataset --dataset ../release
uv run --frozen python -m eip_bench run --tasks access-list-cap --harness codex --parallel 1
```

Use the printed log path with `uv run --frozen python -m eip_bench report PATH.eval`.

[Harness license (MIT)](LICENSE) · [Dataset license (CC0 1.0 Universal)](docs/dataset.md#license)
