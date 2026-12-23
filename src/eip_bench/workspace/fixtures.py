"""EEST fixture trees (`fill` output) -> per-entry records and group ids."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

ALLOWED_FORKS = ("Amsterdam", "BPO2ToAmsterdamAtTime15k", "BenchFork", "AmsterdamToBenchForkAtTime15k",
                 # L3 (BenchFork2 scaffold)
                 "BenchFork2", "BenchForkToBenchFork2AtTime15k", "AmsterdamToBenchForkAtTime15kToBenchFork2AtTime16k")
KINDS = {"state_tests": "state", "blockchain_tests": "block"}

_GROUP_RE = re.compile(r"::test_([A-Za-z0-9_]+)")


def group_id(name: str) -> str:
    """`tests/.../test_x.py::test_<group>[params]` -> `<group>`."""
    m = _GROUP_RE.search(name)
    if not m:
        raise ValueError(f"cannot derive group id from fixture name {name!r}")
    return m.group(1)


@dataclass(frozen=True)
class Entry:
    name: str
    kind: str          # "state" | "block"
    relpath: str       # file relative to the fixtures root, e.g. state_tests/for_amsterdam/...json
    group: str
    forks: tuple[str, ...]


def _forks(kind: str, body: dict) -> tuple[str, ...]:
    fs = list(body["post"]) if kind == "state" else [body["network"]]
    return tuple(f for f in fs if f in ALLOWED_FORKS)


_ENGINE_FMT = re.compile(r"blockchain_test_engine(?:_x)?")


def excluded(name: str, patterns: tuple[str, ...] | list[str]) -> bool:
    """A fixture the task leaves out of its hidden set (config.hidden_exclude: substrings of the fixture name). A
    pattern names the blockchain_test fixture; the engine / engine_x fixtures of the same case (the names Hive's engine
    simulators run, `...-blockchain_test_engine_x-...`) are left out with it."""
    if not patterns:
        return False
    base = _ENGINE_FMT.sub("blockchain_test", name, count=1)
    return any(p in name or p in base for p in patterns)


def copy_without(src: Path, dst: Path, exclude: tuple[str, ...] | list[str]) -> bool:
    """Copy fixture file `src` to `dst` without the cases `exclude` names: rewritten when one is dropped, not written at
    all when no case is left, a byte-identical copy otherwise. False when nothing was written."""
    if exclude:
        body = json.loads(src.read_text())
        if isinstance(body, dict):
            kept = {n: b for n, b in body.items() if not excluded(n, exclude)}
            if len(kept) != len(body):
                if not any(n != "_info" for n in kept):
                    return False
                dst.write_text(json.dumps(kept, indent=4))
                return True
    shutil.copy(src, dst)
    return True


@contextmanager
def hive_fixtures(fixtures: Path, exclude: tuple[str, ...] | list[str]) -> Iterator[Path]:
    """The tree Hive consumes for a task: scorers.hive.score_hive mounts it as the hidden set and runs every case its
    `.meta/index.json` lists. Without `exclude` that is `fixtures` itself; with it (config.hidden_exclude) a private copy
    without the excluded cases, in every format, in the fixture files and in the index.

    2026-12-01: Hive got the whole tree and ran the excluded cases too. They were never scored, but a candidate Reth that
    cannot even start on a 2^235 base fee failed their setup twice, and when its log named no cause that was an infra
    error: the row went unscored (claude-sonnet-5-5 windowed-basefee)."""
    if not exclude:
        yield fixtures
        return
    tmp = Path(tempfile.mkdtemp(prefix="hive-fx-"))   # under TMPDIR: the Docker VM must see it (runtime.preflight)
    try:
        for p in sorted(fixtures.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(fixtures)
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if rel.parts == (".meta", "index.json"):
                ix = json.loads(p.read_text())
                ix["test_cases"] = [t for t in ix.get("test_cases", []) if not excluded(t["id"], exclude)]
                ix["test_count"] = len(ix["test_cases"])
                dst.write_text(json.dumps(ix, indent=2))
            elif p.suffix == ".json" and rel.parts[0].startswith("blockchain_tests"):
                copy_without(p, dst, exclude)
            else:
                shutil.copy(p, dst)
        yield tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# Fixture fields some generators write in a form a client's protected fixture loader rejects, although every client
# means the same thing by them (2026-12-09):
# - an EEST account has balance, code, nonce and storage; a generator may leave the defaults out (an account with no
#   code and no storage as {"balance", "nonce"}). geth's and Nethermind's loaders take a missing field as its default,
#   Reth's ef-tests `Account` model requires all four (deny_unknown_fields): every test of such a file failed on Reth
#   with "could not deserialize: missing field `code`" (enshrined-orderflow-batch-auctions 0/121 on every Reth row, the
#   diff_fuzz corpora of three Large tasks 0/1600);
# - EEST writes config.blobSchedule's target / max / baseFeeUpdateFraction as hex strings; a JSON number there made
#   Nethermind's loader fail the whole file ("could not be converted to System.String", the confidential-evm diff_fuzz
#   corpus: 0/1600 on every Nethermind row; enshrined-cross-chain-light-bridge's fixtures).
ACCOUNT_DEFAULTS = {"balance": "0x00", "code": "0x", "nonce": "0x00", "storage": {}}
_COMPLETE: dict[tuple[str, int, int], bool] = {}     # (path, size, mtime_ns) -> needs no completion


def complete_accounts(doc) -> bool:
    """Write a fixture document in EEST's complete form, in place: the missing ACCOUNT_DEFAULTS fields of every account
    (`pre` and `postState` of a blockchain test, `pre` and `post[fork][i].state` of a state test) and config.blobSchedule
    numbers as hex strings. True when anything changed. The fixture means the same thing on every client: a missing
    field is its default, a number is the same number."""
    changed = False

    def fill(accounts) -> None:
        nonlocal changed
        for acc in accounts.values() if isinstance(accounts, dict) else ():
            if isinstance(acc, dict):
                for k, v in ACCOUNT_DEFAULTS.items():
                    if k not in acc:
                        acc[k] = dict(v) if isinstance(v, dict) else v
                        changed = True

    for case in doc.values() if isinstance(doc, dict) else ():
        if isinstance(case, dict):
            fill(case.get("pre"))
            fill(case.get("postState"))
            for entries in (case.get("post") or {}).values() if isinstance(case.get("post"), dict) else ():
                for e in entries if isinstance(entries, list) else ():
                    if isinstance(e, dict):
                        fill(e.get("state"))
            bs = (case.get("config") or {}).get("blobSchedule") if isinstance(case.get("config"), dict) else None
            for params in bs.values() if isinstance(bs, dict) else ():
                for k, v in list(params.items()) if isinstance(params, dict) else ():
                    if isinstance(v, int) and not isinstance(v, bool):
                        params[k] = hex(v)             # EEST's form of the same number
                        changed = True
    return changed


@contextmanager
def complete_dir(d: Path, files: list[Path] | None = None) -> Iterator[Path]:
    """complete_fixture for a runner that mounts a whole directory (Nethermind's nethtest reads `files`, names in `d`,
    from stdin): `d` itself when none of them needs completing, else a temporary directory with every one of them (the
    completed copies under their own names), removed on exit."""
    d = Path(d)
    files = sorted(d.glob("*.json")) if files is None else [Path(f) for f in files]
    with ExitStack() as stack:
        done = [(f, stack.enter_context(complete_fixture(f))) for f in files]
        if all(f == c for f, c in done):
            yield d
            return
        tmp = Path(tempfile.mkdtemp(prefix="fx-complete-dir-"))
        try:
            os.chmod(tmp, 0o755)        # mkdtemp's 0700: the runner container's user could not read a mounted dir
            for f, c in done:
                shutil.copyfile(c, tmp / f.name)
                os.chmod(tmp / f.name, 0o644)
            yield tmp
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


@contextmanager
def complete_fixture(path: Path) -> Iterator[Path]:
    """The fixture file a client's runner container mounts as /fx/f.json: `path` itself, or, when one of its accounts
    lacks a default field, a completed copy (complete_accounts) under TMPDIR (the Docker VM sees it, runtime.preflight),
    removed on exit. Every client reads the same complete fixture; its case names are the file's (fixture_names)."""
    path = Path(path)
    try:
        st = path.stat()
        key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    except OSError:
        yield path
        return
    if _COMPLETE.get(key):
        yield path
        return
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        yield path                                    # not JSON: the runner reports it as it always did
        return
    if not complete_accounts(doc):
        _COMPLETE[key] = True
        yield path
        return
    tmp = Path(tempfile.mkdtemp(prefix="fx-complete-"))
    try:
        os.chmod(tmp, 0o755)            # readable by the runner container's user, as the original fixture is
        out = tmp / path.name
        out.write_text(json.dumps(doc))
        os.chmod(out, 0o644)
        yield out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def load_entries(fixtures: Path, exclude: tuple[str, ...] = ()) -> tuple[list[Entry], dict[str, dict[str, dict]]]:
    """Entries whose fork is in ALLOWED_FORKS and that `exclude` (config.hidden_exclude) does not name, plus
    {relpath: {name: body}} (filtered)."""
    entries: list[Entry] = []
    files: dict[str, dict[str, dict]] = {}
    kinds = dict(KINDS)
    if not (fixtures / "blockchain_tests").is_dir() and (fixtures / "blockchain_tests_engine").is_dir():
        # engine-only tasks (X4: the exit pressure reaches the block only through engine_newPayloadV5)
        kinds = {"state_tests": "state", "blockchain_tests_engine": "block"}
    for sub, kind in kinds.items():
        for p in sorted((fixtures / sub).rglob("*.json")):
            rel = str(p.relative_to(fixtures))
            for name, body in json.loads(p.read_text()).items():
                if not isinstance(body, dict) or name == "_info":
                    continue
                forks = _forks(kind, body)
                if not forks or (exclude and excluded(name, exclude)):
                    continue
                entries.append(Entry(name, kind, rel, group_id(name), forks))
                files.setdefault(rel, {})[name] = body
    return entries, files
