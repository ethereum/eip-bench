"""Every task's full-node cases live in tasks/<task>/verifiers/fullnode.py and resolve from it alone (offline).

For each task with a fullnode.json: its verifiers/fullnode.py exists, loading it (cases.load_task, as the driver
does) registers only cases of that task and no name another task also registers, and every group of fullnode.json
resolves (cases.resolve, as the driver does) to a case of that task: one the task registers, or a generic one of the
testkit (`<id>_<generic name>`). Cases registered but not listed are allowed only as unscored controls (`<id>x_...`).
The shared testkit (src/eip_bench/fullnode/cases.py) registers nothing itself, and no task file is left in it.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from eip_bench.config import all_tasks, task_dir
from eip_bench.scorers.fullnode import DRIVER, SPECS_PY, task_cases_file

if not SPECS_PY.exists():   # worktree without its own specs venv: the main checkout's
    SPECS_PY = Path.home() / "eip-bench/vendor/execution-specs/.venv/bin/python"

TASKS = [t for t in all_tasks() if (task_dir(t) / "fullnode.json").is_file()]

# Per task file: the names it adds to CASES, any name it re-registers (already set by an earlier task), and import
# errors. One process loads every task in turn, so collisions between tasks are visible.
LOAD = r'''
import json, sys, traceback
sys.path.insert(0, sys.argv[1])
from cases import CASES, load_task, resolve
out = {"_testkit": sorted(CASES)}
for p, groups in zip(sys.argv[2::2], sys.argv[3::2]):
    before = dict(CASES)
    try:
        load_task(p)
        err = None
    except BaseException:
        err = traceback.format_exc()[-2000:]
    resolved = {}
    for g in json.loads(groups):
        try:
            resolved[g] = resolve(g).eip
        except KeyError:
            pass
    out[p] = {"error": err, "new": {k: c.eip for k, c in CASES.items() if k not in before},
              "replaced": sorted(k for k in before if CASES[k] is not before[k]), "resolved": resolved}
print(json.dumps(out))
'''


def _groups(task: str) -> list[str]:
    return [g["group"] for g in json.loads((task_dir(task) / "fullnode.json").read_text())["groups"]]


@pytest.fixture(scope="module")
def loaded() -> dict:
    if not SPECS_PY.exists():
        pytest.skip("specs venv missing")
    args = [a for t in TASKS for a in (str(task_cases_file(t)), json.dumps(_groups(t)))]
    r = subprocess.run([str(SPECS_PY), "-c", LOAD, str(DRIVER.parent), *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_every_fullnode_task_has_its_cases_file():
    assert TASKS
    missing = [t for t in TASKS if not task_cases_file(t).is_file()]
    assert not missing, f"tasks with fullnode.json but no verifiers/fullnode.py: {missing}"
    orphans = sorted(p.parents[1].name for p in (task_dir(t) / "verifiers" / "fullnode.py" for t in all_tasks()) if p.is_file()
                     if not (p.parents[1] / "fullnode.json").exists())
    assert not orphans, f"verifiers/fullnode.py without a fullnode.json: {orphans}"


def test_no_task_cases_left_in_testkit(loaded):
    assert loaded["_testkit"] == [], "cases.py must not register cases itself"
    left = sorted(p.name for p in DRIVER.parent.glob("rpc_*.py"))
    assert not left, f"task case modules still in the testkit: {left}"


@pytest.mark.parametrize("task", TASKS)
def test_task_groups_resolve(loaded, task):
    res = loaded[str(task_cases_file(task))]
    assert res["error"] is None, res["error"]
    # the cases' eip label: one per task (a short id such as "s1", or the task name)
    labels = set(res["resolved"].values()) | set(res["new"].values())
    assert len(labels) == 1, f"cases of several eips: {sorted(labels)}"
    tid = labels.pop()
    d = json.loads((task_dir(task) / "fullnode.json").read_text())
    groups = [g["group"] for g in d["groups"]]
    assert len(groups) == len(set(groups)), "duplicate groups in fullnode.json"
    new = res["new"]
    assert not res["replaced"], f"re-registers cases of another task: {res['replaced']}"
    missing = sorted(set(groups) - set(res["resolved"]))
    assert not missing, f"groups in fullnode.json that resolve to no case: {missing}"
    assert all(e == tid for e in res["resolved"].values()), f"groups resolving to another eip: {res['resolved']}"
    wrong = sorted(k for k, e in new.items() if e != tid)
    assert not wrong, f"cases of another eip registered by {task}: {wrong}"
    extra = sorted(set(new) - set(groups))
    assert all(k.startswith(f"{tid}x_") for k in extra), f"registered but not in fullnode.json: {extra}"


def test_cases_use_no_client_specific_api():
    """Every full-node / RPC case runs on every EL client of fullnode/node_role.py: no case calls a method some role
    lists as absent (geth RPC extensions: miner_* setters, admin_exportChain / admin_importChain) and every geth flag
    a case asks for has an equivalent in every role (a start-up option, or a default that already behaves so)."""
    import re

    from eip_bench.fullnode import node_role as R
    absent = set().union(*(r.absent for r in R.ROLES.values()))
    mapped = [set(getattr(r, "FLAGS", {})) for r in R.ROLES.values() if r.name != "geth"]
    used, flags = {}, {}
    for t in TASKS:
        src = task_cases_file(t).read_text()
        for m in re.findall(r"[\"']([a-z]+_[A-Za-z0-9]+)[\"']", src):
            if m in absent:
                used.setdefault(m, []).append(t)
        for line in src.splitlines():           # flag lists: flags=[...] / a module constant such as NO_INDEX = [...]
            if "flags=[" in line or re.match(r"^[A-Z_]+ = \[", line):
                for f in re.findall(r"[\"'](--[a-z][a-z0-9.\-]*)", line):
                    if not all(f in m for m in mapped):
                        flags.setdefault(f, []).append(t)
    assert not used, f"cases call client-specific RPC methods: {used}"
    assert not flags, f"cases ask for geth flags some client role cannot map: {flags}"
