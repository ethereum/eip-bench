"""Every `from eip_bench... import name` (top level or inside a function) names something that exists.

Imports inside functions run only when a scenario or case does, so a removed helper (e.g. pair.devnet's old
pure-Python keccak, still imported by one devnet scenario) fails no other offline test."""
import ast
import builtins
import importlib
import os
import subprocess
import symtable
import sys
import textwrap
from pathlib import Path

from eip_bench.config import TASKS

REPO = Path(__file__).resolve().parents[1]
TESTKIT = ("cases", "node", "head_control", "node_role", "blake3_trie", "eels", "helpers", "oracle")   # fullnode/ modules imported top-level


def _imports():
    sys.path.insert(0, str(REPO / "src" / "eip_bench" / "fullnode"))
    for g in ("src/**/*.py", "tasks/**/verifiers/*.py", "tests/*.py", "sandbox/**/*.py"):
        base = TASKS.parent if g.startswith("tasks/") else REPO
        for f in sorted(base.glob(g)):
            for node in ast.walk(ast.parse(f.read_text())):
                if isinstance(node, ast.ImportFrom) and node.module and not node.level and \
                        (node.module.startswith("eip_bench") or node.module in TESTKIT):
                    yield f.relative_to(base), node.lineno, node.module, [a.name for a in node.names]


def test_imported_names_exist():
    bad = []
    for f, line, mod, names in _imports():
        try:
            m = importlib.import_module(mod)
        except ImportError as e:
            if any(x in str(e) for x in ("execution_testing", "ethereum", "eth_")):
                continue     # modules that need the specs venv (EEST / EELS)
            bad.append(f"{f}:{line}: {mod}: {e}")
            continue
        for n in names:
            if n != "*" and not hasattr(m, n):
                try:
                    importlib.import_module(f"{mod}.{n}")
                except ImportError:
                    bad.append(f"{f}:{line}: {mod}.{n}")
    assert bad == []


def test_task_verifiers_have_no_undefined_names(task_release):
    """Static symtable check across every `tasks/**/verifiers/*.py` catches undefined references offline."""
    undef: list[tuple[str, str, str]] = []
    allowed_dunders = {"__file__", "__name__", "__package__", "__doc__"}

    def _walk(tbl, gdefs, rel, stack=()):
        for sym in tbl.get_symbols():
            if sym.is_referenced() and not (
                sym.is_local() or sym.is_parameter() or sym.is_imported()
                or sym.is_assigned() or sym.is_namespace() or sym.is_free()
            ):
                name = sym.get_name()
                if name not in gdefs and name not in allowed_dunders and not hasattr(builtins, name):
                    undef.append((rel, ".".join(stack) or "<module>", name))
        for child in tbl.get_children():
            _walk(child, gdefs, rel, stack + (child.get_name(),))

    for vf in sorted(TASKS.rglob("verifiers/*.py")):
        rel = str(vf.relative_to(TASKS.parent))
        top = symtable.symtable(vf.read_text(), rel, "exec")
        gdefs = {
            s.get_name() for s in top.get_symbols()
            if s.is_assigned() or s.is_imported() or s.is_namespace() or s.is_declared_global()
        }
        _walk(top, gdefs, rel)
    assert undef == [], f"undefined names in verifiers: {undef}"


def test_task_verifiers_import_nothing_that_needs_inspect_ai(task_release):
    """The scorers run task verifier scripts under the execution-specs venv (SPECS_PY: the perf_scale,
    byzantine_security, diff_fuzz, ... drivers), which has no inspect_ai. A verifier that imports a
    module needing it (anything under eip_bench.plugins: importing the package registers the Inspect scorers) dies at
    import, for every candidate. 2026-12-03: the perf_scale and byzantine_security verifiers of three-slot-finality and
    rlmd-ghost-view-merge imported eip_bench.plugins.components.cl_overlay, so both components were an infra error on
    every row of both tasks."""
    uses: dict[str, list[str]] = {}
    for f in sorted(TASKS.glob("**/verifiers/*.py")):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                mods = [node.module]
            elif isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            else:
                continue
            for m in mods:
                if m.split(".")[0] == "eip_bench":
                    uses.setdefault(m, []).append(f"{f.relative_to(TASKS.parent)}:{node.lineno}: {m}")
    probe = textwrap.dedent("""
        import importlib, importlib.abc, sys

        class NoInspect(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] == "inspect_ai":
                    raise ModuleNotFoundError("inspect_ai is not in the execution-specs venv", name=name)

        sys.meta_path.insert(0, NoInspect())
        for m in sys.argv[1:]:
            try:
                importlib.import_module(m)
            except ImportError as e:   # other missing modules (EEST / EELS packages of the specs venv) are not checked
                if "execution-specs venv" in str(e):
                    print(m)
    """)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO / "src"), os.environ.get("PYTHONPATH")]))}
    r = subprocess.run([sys.executable, "-c", probe, *sorted(uses)], capture_output=True, text=True, cwd=REPO, env=env,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert [loc for m in r.stdout.split() for loc in uses[m]] == []
