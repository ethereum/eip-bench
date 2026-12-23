"""Parse the JSON report `evm statetest` / `evm blocktest` prints on stdout.

`evm blocktest` writes diagnostics to stdout BEFORE its report when a block that should be invalid is accepted
("block (index N) insertion should have failed due to: ..." followed by a header dump). A plain `json.loads(stdout)`
then fails and the caller used to count every fixture of the file as failed, including the ones that passed
(found 2026-11-10 while validating S13: stock geth lost 127 of 143 passing fixtures this way). The report is the
last top-level JSON array on stdout; it is accepted only if every entry names a test of the fixture file, so other
output can never be mistaken for results.
"""
from __future__ import annotations

import json


def parse_report(stdout: str, expected_names: set[str] | None = None) -> list[dict]:
    """The evm report (list of {"name", "pass", ...}); ValueError if there is none.

    When `expected_names` is given, a report is accepted only if every entry names one of them AND no name is
    repeated: a candidate evm must not pad its own denominator or report a fixture twice (issue #15 item 5)."""
    def ok(x: object) -> bool:
        if not (isinstance(x, list) and all(isinstance(t, dict) and "name" in t and "pass" in t for t in x)):
            return False
        if expected_names is None:
            return True
        names = [t["name"] for t in x]
        return all(n in expected_names for n in names) and len(names) == len(set(names))
    try:
        x = json.loads(stdout)
        if ok(x):
            return x
    except ValueError:
        pass
    dec = json.JSONDecoder()
    pos = len(stdout)
    while True:   # candidate starts of the report: a '[' at the start of a line, last one first
        pos = stdout.rfind("[", 0, pos)
        if pos < 0:
            break
        if pos == 0 or stdout[pos - 1] == "\n":
            try:
                x, end = dec.raw_decode(stdout, pos)
            except ValueError:
                x, end = None, -1
            if x is not None and not stdout[end:].strip() and ok(x):
                return x
    raise ValueError("no evm report on stdout")


def fixture_names(path) -> set[str]:
    with open(path) as f:
        return set(json.load(f))
