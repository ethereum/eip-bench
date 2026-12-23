"""Client-neutral names for the hidden Prysm spec-test runners of a task (the `cl` scorer's overlay).

A task's scoring-only runners (<task dir>/verifiers/cl_overlay.patch, eip_bench.scorers.cl_spectest.cl_overlay) are Go
code: they name the candidate's Go types and functions (`ethpb.SignedBeaconBlockBenchFork`, `enginev1.RotationRequest`,
`requests.ProcessRotationRequests`, ...). The agent gets no such names: its spec names SSZ containers, fields and
functions by their consensus-spec names, client-neutrally. So before the build the scorer resolves every exported
identifier the overlay references in a package of the candidate's tree, and that tree does not declare, to the tree's
own declaration of the same consensus-spec name in that package (`resolve`): names compare case- and underscore-
insensitively, the fork name (`BenchFork`) may sit anywhere in the name (and a name the runners use without it may
carry it), and one trailing plural `s` is optional (`process_rotation_request` over a list). The match becomes an alias in a generated file of that package, in the
scoring copy only (`type SignedBeaconBlockBenchFork = BenchforkSignedBeaconBlock`, `var ProcessRotationRequests =
ProcessRotationRequestList`). A tree that declares the overlay's names gets no file, so its build is unchanged; a name
the tree declares under no matching name (or under several) stays unresolved, is reported (`extra["spec_names"]`), and
the build fails as it would without the resolver.

The spec does not say which Go package a function lives in either. So a function the runners call (`requests.
ProcessRotationRequests(...)`) that its package does not declare under any spelling is looked up in the tree's other
packages (`_func_elsewhere`), and the runners' own call sites are rewritten to that package (an import added to the
runner file, the old one blanked if nothing else uses it). An alias in the runners' package could not do it: that package
would have to import the other one, which may import it (an import cycle). One other package must declare it; a wrapper
that delegates to another such package gives way to the package it imports (the implementation). Only calls move: a
type, a value, or text that only looks like a reference (a local variable named like a package) stays where it is.
"""
from __future__ import annotations

import re
from pathlib import Path

GEN_FILE = "zz_eipbench_spec_names.go"
FORK_TOKEN = "benchfork"

_IMPORT = re.compile(r'^\s*(?:(\w+)\s+)?"([^"]+)"\s*$', re.M)
_IMPORT_ONE = re.compile(r'^import\s+(?:(\w+)\s+)?"([^"]+)"', re.M)
_IMPORT_BLOCK = re.compile(r"^import\s*\((.*?)^\)", re.M | re.S)
_PACKAGE = re.compile(r"^package\s+(\w+)", re.M)
_TYPE = re.compile(r"^type\s+([A-Z]\w*)\b", re.M)
_TYPE_BLOCK = re.compile(r"^type\s*\((.*?)^\)", re.M | re.S)
_TYPE_IN_BLOCK = re.compile(r"^\s+([A-Z]\w*)\s+\S", re.M)
_FUNC = re.compile(r"^func\s+([A-Z]\w*)\s*[\[(]", re.M)
_VALUE = re.compile(r"^(?:var|const)\s+([A-Z]\w*)\b", re.M)
_VALUE_BLOCK = re.compile(r"^(?:var|const)\s*\((.*?)^\)", re.M | re.S)
_VALUE_IN_BLOCK = re.compile(r"^\s+([A-Z]\w*)\b", re.M)


def spec_key(name: str) -> tuple[str, bool]:
    """(the name without the fork token, lower case, no underscores, no trailing plural s; whether it has the token)."""
    n = name.lower().replace("_", "")
    forked = FORK_TOKEN in n
    n = n.replace(FORK_TOKEN, "")
    return (n[:-1] if n.endswith("s") else n), forked


def module_path(tree: Path) -> str | None:
    gm = tree / "go.mod"
    m = re.search(r"^module\s+(\S+)", gm.read_text(errors="replace"), re.M) if gm.is_file() else None
    return m.group(1) if m else None


def _go_files(d: Path) -> list[Path]:
    return sorted(f for f in d.glob("*.go") if not f.name.endswith("_test.go") and f.name != GEN_FILE) if d.is_dir() else []


def declarations(d: Path) -> tuple[str | None, dict[str, str]]:
    """(package name, {exported top-level name: "type" | "func" | "value"}) of the non-test Go files of directory d."""
    pkg, out = None, {}
    for f in _go_files(d):
        src = f.read_text(errors="replace")
        if pkg is None and (m := _PACKAGE.search(src)):
            pkg = m.group(1)
        for n in _TYPE.findall(src):
            out.setdefault(n, "type")
        for b in _TYPE_BLOCK.findall(src):
            for n in _TYPE_IN_BLOCK.findall(b):
                out.setdefault(n, "type")
        for n in _FUNC.findall(src):
            out.setdefault(n, "func")
        for n in _VALUE.findall(src):
            out.setdefault(n, "value")
        for b in _VALUE_BLOCK.findall(src):
            for n in _VALUE_IN_BLOCK.findall(b):
                out.setdefault(n, "value")
    return pkg, out


def _imports(src: str, module: str) -> dict[str, str]:
    """{name used in the file: package dir relative to the module root} of the file's imports from `module`."""
    pairs = _IMPORT_ONE.findall(src)
    for b in _IMPORT_BLOCK.findall(src):
        pairs += _IMPORT.findall(b)
    out = {}
    for alias, path in pairs:
        if path == module or path.startswith(module + "/"):
            rel = path[len(module):].lstrip("/")
            out[alias or rel.rsplit("/", 1)[-1]] = rel
    return out


def references(overlay: Path, module: str) -> dict[str, set[str]]:
    """{package dir: exported names the overlay's Go files use from it} (the overlay's own packages left out)."""
    own = {str(f.parent.relative_to(overlay)) for f in overlay.rglob("*.go")}
    out: dict[str, set[str]] = {}
    for f in sorted(overlay.rglob("*.go")):
        src = f.read_text(errors="replace")
        for alias, rel in _imports(src, module).items():
            if rel in own:
                continue
            names = set(re.findall(rf"(?<![\w.]){re.escape(alias)}\.([A-Z]\w*)", src))
            if names:
                out.setdefault(rel, set()).update(names)
    return out


def _match(decl: dict[str, str], name: str) -> list[str]:
    """The declarations in `decl` of `name`'s consensus-spec name: `name` itself, else every other spelling of it."""
    if name in decl:
        return [name]
    base, forked = spec_key(name)
    match = sorted(d for d in decl if spec_key(d) == (base, forked))
    if not match and not forked:              # a container / function new in the fork, named with the fork
        match = sorted(d for d in decl if spec_key(d) == (base, True))
    return match


# never searched for a function the runners call elsewhere: the runners' own tree, vendored and generated build code
_NOT_ELSEWHERE = ("testing/", "third_party/", "tools/", "hack/", "build/")


def _calls(alias: str, name: str) -> re.Pattern:
    """`alias.name(`: a call of function `name` of the package imported as `alias`."""
    return re.compile(rf"(?<![\w.]){re.escape(alias)}\.{re.escape(name)}(?=\s*\()")


def _imported_dirs(d: Path, module: str) -> set[str]:
    """The package dirs (relative to the module root) the non-test Go files of directory d import."""
    return {rel for f in _go_files(d) for rel in _imports(f.read_text(errors="replace"), module).values()}


def _func_elsewhere(tree: Path, module: str, rel: str, name: str) -> tuple[str, str] | str:
    """(package dir, function) of the one package of the tree other than `rel` that declares a function of `name`'s
    consensus-spec name, else why there is none. Several: a package every other one imports is the implementation the
    others wrap."""
    found: dict[str, list[str]] = {}
    for d in sorted({f.parent for f in tree.rglob("*.go") if not f.name.endswith("_test.go")}):
        r = d.relative_to(tree).as_posix()
        if r == rel or r.startswith(_NOT_ELSEWHERE):
            continue
        funcs = {n: k for n, k in declarations(d)[1].items() if k == "func"}
        if m := _match(funcs, name):
            found[r] = m
    if len(found) > 1:
        roots = [p for p in found if all(p in _imported_dirs(tree / q, module) for q in found if q != p)]
        if len(roots) == 1:
            found = {roots[0]: found[roots[0]]}
    if len(found) == 1 and len(m := next(iter(found.values()))) == 1:
        return next(iter(found)), m[0]
    if not found:
        return "no declaration of that consensus-spec name"
    return "ambiguous: " + ", ".join(f"{p}.{n}" for p, ns in sorted(found.items()) for n in ns)


def _move_calls(src: str, module: str, rel: str, name: str, to: tuple[str, str]) -> str:
    """`src` (a runner file) with its calls of `name` from package dir `rel` made to function to[1] of package dir
    to[0]: the target imported under its own name (or the file's import of it), the old import blanked if unused."""
    imports = _imports(src, module)
    old = [a for a, r in imports.items() if r == rel]
    alias = next((a for a, r in imports.items() if r == to[0]), None)
    new_import = alias is None
    if new_import:
        alias = "eipbench_" + re.sub(r"\W", "_", to[0].rsplit("/", 1)[-1])
    for a in old:
        src = _calls(a, name).sub(f"{alias}.{to[1]}", src)
    if new_import:
        spec = f'{alias} "{module}/{to[0]}"'
        src, n = re.subn(r"^import\s*\(\n", f"import (\n\t{spec}\n", src, count=1, flags=re.M)
        if not n:
            src = _PACKAGE.sub(lambda m: f"{m.group(0)}\n\nimport {spec}", src, count=1)
    for a in old:
        if not re.search(rf"(?<![\w.]){re.escape(a)}\.", src):    # nothing else of that package used: blank import
            src = re.sub(rf'^(\s*(?:import\s+)?)(?:\w+\s+)?("{re.escape(module)}/{re.escape(rel)}")',
                         r"\1_ \2", src, count=1, flags=re.M)
    return src


def resolve(tree: Path, overlay: Path | None) -> tuple[dict[str, str], dict]:
    """({file relative to the tree: generated Go source}, report) for the candidate `tree` under `overlay`.
    report: {"aliased": {"<pkg dir>.<name>": "<candidate's name>" (another package's: "<its dir>.<name>")},
    "unresolved": {"<pkg dir>.<name>": why}}."""
    files: dict[str, str] = {}
    report: dict = {"aliased": {}, "unresolved": {}}
    module = module_path(tree) if overlay else None
    if not overlay or not module:
        return files, report
    runners = {f: f.read_text(errors="replace") for f in sorted(overlay.rglob("*.go"))}

    def called(rel: str, name: str) -> list[Path]:
        return [f for f, src in runners.items()
                if any(_calls(a, name).search(src) for a, r in _imports(src, module).items() if r == rel)]

    moves: list[tuple[str, str, tuple[str, str]]] = []
    for rel, names in sorted(references(overlay, module).items()):
        pkg, decl = declarations(tree / rel)
        if pkg is None:
            continue                                  # not a Go package of the tree: left to the build
        lines = []
        for name in sorted(names):
            if name in decl:
                continue
            match = _match(decl, name)
            if not match and called(rel, name):       # a function the runners call, declared in another package
                to = _func_elsewhere(tree, module, rel, name)
                if isinstance(to, tuple):
                    moves.append((rel, name, to))
                    report["aliased"][f"{rel}.{name}"] = f"{to[0]}.{to[1]}"
                    continue
                report["unresolved"][f"{rel}.{name}"] = to
                continue
            if len(match) != 1:
                report["unresolved"][f"{rel}.{name}"] = ("no declaration of that consensus-spec name" if not match
                                                         else f"ambiguous: {', '.join(match)}")
                continue
            d = match[0]
            lines.append(f"type {name} = {d}" if decl[d] == "type" else f"var {name} = {d}")
            report["aliased"][f"{rel}.{name}"] = d
        if lines:
            files[f"{rel}/{GEN_FILE}"] = (
                "// Code generated by eip-bench at CL scoring (the scoring copy only): the names the hidden spec-test\n"
                "// runners use, resolved to this tree's declarations of the same consensus-spec name.\n\n"
                f"package {pkg}\n\n" + "\n".join(lines) + "\n")
    for rel, name, to in moves:                       # the runner files that call them, rewritten (scoring copy only)
        for f in called(rel, name):
            runners[f] = _move_calls(runners[f], module, rel, name, to)
            files[f.relative_to(overlay).as_posix()] = runners[f]
    return files, report
