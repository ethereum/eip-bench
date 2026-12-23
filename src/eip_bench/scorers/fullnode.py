"""Full-node scorer (tag `fullnode`): block building via the Engine API, txpool admission, JSON-RPC.

Thin backend wrapper over `eip_bench.scorers.live` driving `src/eip_bench/fullnode/driver.py` against
`<task dir>/fullnode.json` and `<task dir>/verifiers/fullnode.py`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from eip_bench.config import SPECS_PY as SPECS_PY
from eip_bench.config import task_dir, task_groups
from eip_bench.runtime import lifecycle
from eip_bench.scorers.live import (
    EL_DRIVER,
    eels_src,
    ensure_geth_image,
    judge_el_results,
    run_el_driver,
)
from eip_bench.scorers.live import (
    NODE_RUN_ENV as NODE_RUN_ENV,
)
from eip_bench.scorers.live import (
    NODE_RUN_LABEL as NODE_RUN_LABEL,
)
from eip_bench.scorers.live import (
    remove_el_nodes as remove_nodes,
)

DRIVER = EL_DRIVER


@dataclass
class FullnodeResult:
    per_test: dict[str, bool]
    details: dict[str, dict]
    score: float
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)
    not_applicable: list[str] = field(default_factory=list)   # cases the client cannot run (left out of per_test)


def task_cases_file(eip: str) -> Path:
    """<task dir>/verifiers/fullnode.py: the code of the EIP's full-node cases."""
    return task_dir(eip) / "verifiers" / "fullnode.py"


def fullnode_cases(eip: str) -> tuple[list[str], str]:
    """(case names = the groups of <task dir>/fullnode.json, EELS reference tree); ([], "") without one."""
    d = task_groups(eip, "fullnode")
    if d is None:
        return [], ""
    return [g["group"] for g in d["groups"]], d["eels_tree"]


def state_retention(eip: str) -> str:
    """The task's fullnode.json "state_retention" ("" without one): the retention every node of its driver run gets
    (fullnode/node_role.py RETENTION; "recent": the states of at most the 128 most recent blocks, geth's default)."""
    return str((task_groups(eip, "fullnode") or {}).get("state_retention") or "")


def run_driver(image: str, eip: str, names: list[str], tree_id: str, timeout: int, client: str = "geth") -> dict:
    """Run the cases in driver.py (specs venv); returns its per-case results. Raises HarnessError on harness failures."""
    return run_el_driver(
        image,
        task_cases_file(eip),
        names,
        tree_id,
        timeout,
        label="fullnode",
        prefix="fn-res-",
        client=client,
        retention=state_retention(eip),
        eels_src_fn=eels_src,
        remove_nodes_fn=remove_nodes,
        run_group_fn=lifecycle.run_group,
    )


def score_fullnode(candidate_run_dir: str | Path | None, eip: str, *, timeout: int = 7200, client: str = "geth",
                   image: str | None = None) -> FullnodeResult:
    """Run the EIP's full-node cases against a candidate: a run dir with `geth/` (or a go-ethereum tree itself), or the
    prebuilt candidate node `image` of `client` (fullnode/node_role.py). Cases the client cannot run (not applicable) are
    left out of per_test and the score, listed in `not_applicable`."""
    t0 = time.time()
    names, tree_id = fullnode_cases(eip)
    if not names:
        return FullnodeResult({}, {}, 0.0, 0.0, {"error": "no fullnode cases for this eip"})
    if image is None:
        image = ensure_geth_image(candidate_run_dir)
    details = run_driver(image, eip, names, tree_id, timeout, client=client)
    per, na, extra = judge_el_results(details, names, image, tree_id, client)
    return FullnodeResult(per, details, sum(per.values()) / len(per) if per else 0.0, time.time() - t0, extra, na)
