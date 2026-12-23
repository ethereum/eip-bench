"""Offline checks of the per-task pair scenario modules (tasks/<task>/verifiers/pair.py) and their loader (no Docker)."""
import ast
import json
import subprocess
import sys
from pathlib import Path

from eip_bench.config import all_tasks, task_dir
from eip_bench.devnet import scenarios as S

REPO = Path(__file__).resolve().parents[1]
PAIR_JSONS = [task_dir(t) / "pair.json" for t in all_tasks() if (task_dir(t) / "pair.json").is_file()]
TASK_MODULES = [task_dir(t) / "verifiers" / "pair.py" for t in all_tasks() if (task_dir(t) / "verifiers" / "pair.py").is_file()]



def test_every_pair_json_group_resolves():
    assert len(PAIR_JSONS) >= 50
    for pj in PAIR_JSONS:
        d = json.loads(pj.read_text())
        names = [g["group"] for g in d["groups"]]
        assert [s.name for s in S.select(pj.parent.name, names)] == names, pj
        for g in d["groups"]:
            assert "pair" in g["tags"], (pj, g)


def test_task_modules_import_only_the_testkit():
    """A task module imports eip_bench.* (the shared testkit) absolutely, never another task's module; no task module is left
    in src/eip_bench/devnet/."""
    assert not list((REPO / "src/eip_bench/devnet").glob("scenarios_*.py"))
    assert len(TASK_MODULES) >= 40
    for p in TASK_MODULES:
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"{p}: relative import (task modules are loaded by file path)"
                assert not (node.module or "").startswith(("eip_bench_task_pair", "tasks")), f"{p}: imports {node.module}"
                if (node.module or "").startswith("eip_bench.devnet"):
                    assert "scenarios_" not in node.module, f"{p}: imports {node.module}"


def test_each_task_module_registers_only_its_own_scenarios(monkeypatch):
    generic = {k: v for k, v in S.SCENARIOS.items() if k.startswith("pair_")}
    fresh_scenarios = dict(generic)
    monkeypatch.setattr(S, "SCENARIOS", fresh_scenarios)
    monkeypatch.setattr(S, "_TASK_MODULES", {})
    for m in [k for k in sys.modules if k.startswith("eip_bench_task_pair_")]:
        monkeypatch.delitem(sys.modules, m)
    by_task: dict[str, set[str]] = {}
    for p in TASK_MODULES:
        task = p.parent.parent.name
        before = set(fresh_scenarios)
        S.load_task_module(p)
        added = set(fresh_scenarios) - before
        assert added and not any(n.startswith("pair_") for n in added), (task, added)
        by_task[task] = added
    assert sum(len(v) for v in by_task.values()) == len(fresh_scenarios) - len(generic)
    for pj in PAIR_JSONS:   # a task lists only generic scenarios and scenarios registered by its own module
        own = by_task.get(pj.parent.name, set())
        for g in json.loads(pj.read_text())["groups"]:
            name = g["group"]
            assert name in generic or name in own, (pj, name)


def test_select_loads_only_that_task():
    code = (
        "import sys; from eip_bench.devnet import scenarios as S\n"
        "names = [s.name for s in S.select('request-commit-order', S.pair_groups('request-commit-order'))]\n"
        "mods = sorted(m for m in sys.modules if m.startswith('eip_bench_task_pair_'))\n"
        "assert mods == ['eip_bench_task_pair_request_commit_order'], mods\n"
        "assert not [m for m in sys.modules if m.startswith('eip_bench.devnet.scenarios_')]\n"
        "assert {n.split('_')[0] for n in S.SCENARIOS} == {'pair', 'x7'}, sorted(S.SCENARIOS)\n"
        "assert S.load_task('compounding-balance-increment') is None   # no task module: generic scenarios only\n"
        "print(len(names))\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert int(r.stdout.split()[-1]) == len(json.loads((task_dir("request-commit-order") / "pair.json").read_text())["groups"])


def test_load_task_module_is_cached_and_rolls_back_a_broken_module(tmp_path):
    d = tmp_path / "tasks" / "z9-broken" / "verifiers"
    d.mkdir(parents=True)
    (d / "pair.py").write_text("from eip_bench.devnet.scenarios import scenario\n"
                               "@scenario('z9_registered_then_broken')\n"
                               "def _(ctx):\n    pass\n"
                               "raise RuntimeError('broken task module')\n")
    try:
        S.load_task_module(d / "pair.py")
        raise AssertionError("a broken task module loaded")
    except RuntimeError:
        pass
    assert "z9_registered_then_broken" not in S.SCENARIOS
    assert S.load_task("request-commit-order") is S.load_task("request-commit-order")
