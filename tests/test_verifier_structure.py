"""Task verifiers: no method is trapped inside a module-level function.

2026-11-30: a refactor (4c34c930) moved a helper between two methods of block-settled-tips' `Book`, so `Book.block`
became a function nested in `_expect_rejected`. Every case that read a block failed with
"AttributeError: 'Book' object has no attribute 'block'", for every candidate on every client."""
import ast

from eip_bench.config import TASKS


def test_no_method_is_nested_in_a_module_function(task_release):
    bad = []
    for f in sorted(TASKS.rglob("verifiers/*.py")):
        tree = ast.parse(f.read_text(), filename=str(f))
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for sub in ast.walk(node):
                if (sub is not node and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and sub.args.args and sub.args.args[0].arg == "self"):
                    bad.append(f"{f.relative_to(TASKS)}: {sub.name} (line {sub.lineno}) is nested in {node.name}")
    assert bad == []


def test_no_owner_preserving_copy_in_a_container_without_capabilities(task_release):
    # 2026-12-10: ten CL perf_scale verifiers copied the candidate's tree with `cp -a` inside a container started with
    # `--cap-drop ALL`: root without CAP_CHOWN cannot give the copies the owner of a Linux host's files ("cp: failed to
    # preserve ownership ... Operation not permitted"), so their Prysm -race checks failed for every candidate scored on
    # Linux. On macOS the Docker VM shows those files as owned by root.
    bad = []
    for f in sorted(TASKS.rglob("verifiers/*.py")):
        src = f.read_text()
        if "--cap-drop" not in src:
            continue
        for i, line in enumerate(src.splitlines(), 1):
            if "cp -a" in line and "--no-preserve=ownership" not in line:
                bad.append(f"{f.relative_to(TASKS)}:{i}: {line.strip()[:120]}")
    assert bad == []
