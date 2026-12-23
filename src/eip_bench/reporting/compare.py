"""Model comparison: the boards of several models' report rows (audit M2 #319, M4 #321, H1 #312).

    python -m eip_bench compare <report.json | score.json | log.eval>... [--json] [--min-coverage 0.5]

A cell is one bucket, layer (el, cl, cross), client pair and effort, and models are compared only within a cell: scores
of two client pairs or of two efforts are never averaged together. A model's score is partly a property of the client
it ran on (the same model on the same task scores 5 to 15 points differently by client, M4), so every pair has its own
cells and the client effect is reported apart (`client_effect`). The effort of a cell is the one the agent ran at
(row["effort"]): a model whose harness ran another level than the one asked for (runtime.effort.PI_INSTEAD runs DeepSeek
and Qwen at high when medium is asked) is in the cell of the level it ran at, marked with the level asked for, never
dropped.

Within a cell, the models are ranked on the tasks every one of them has a scored row for (the common task set). A mean
over the rows each model happens to have scores models on different tasks (M2): one that missed the hard tasks of a
cell would rank above one that attempted them all. Every cell lists its coverage: the tasks each model has a scored
row for, the tasks in common, and each task left out with the models that have no scored row for it (no row, or an
infra row). A cell whose common set holds less than `min_coverage` of its tasks (every task with a row in it, default
half) is not ranked: it gets its coverage and no score, as a ranking on a few tasks would stand for the whole cell.

Infra rows, headline versions and test sets are handled as summary.summarize handles them: a row with a scorer
infrastructure error (summary.row_infra) is not a scored row (it is listed, to rescore), rows of two headline versions
raise ValueError (summary.headline_version), and so do rows of two test sets (summary.testset_version: other hidden
tests). A ranked row scored on other task inputs than its test set pins (summary.off_testset) is listed, to rescore.
A model's numbers in a ranked cell are summarize's over its rows of the common set: the mean score, the EIPs fully
solved and the hidden tests passed out of their fixed totals.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from ..clients import DEFAULT_CL, DEFAULT_EL
from ..config import BUCKETS, LAYERS, task_bucket, task_layers
from ..runtime.effort import LEVELS, NONE
from .summary import (
    cell_clients,
    headline_version,
    load_totals,
    off_testset,
    retired_rules,
    row_infra,
    row_key,
    summarize,
    testset_version,
)

MIN_COVERAGE = 0.5      # the share of a cell's tasks its common set must hold for the cell to be ranked
DEFAULT_PAIR = (DEFAULT_EL, DEFAULT_CL)
EFFORTS = (*LEVELS, NONE)   # the order of a bucket's cells of one layer and pair ("default": no level was passed)


class Cell(NamedTuple):
    bucket: str
    layer: str                   # el, cl or cross
    clients: tuple[str, str]     # (EL client, CL client)
    effort: str | None           # the level the agent ran at (None: the row records none)


def pair(row: dict) -> tuple[str, str]:
    """The client pair of a row, as summary.row_key reads it (summary.cell_clients): its `clients`, with the default CL
    client for an EL-only task, geth + Prysm when it records none. The rows of an EL-only task and EL client under two
    CL clients are rows of one pair (L2, #329)."""
    cl = cell_clients(row) or {}
    return cl.get("el") or DEFAULT_EL, cl.get("cl") or DEFAULT_CL


def cell_of(row: dict) -> Cell:
    """The cell of a row: its bucket and layer (the row's own, else the checkout's), its client pair and the effort
    its agent ran at."""
    task = row["task"]
    layers = sorted(row.get("layers") or task_layers(task))
    layer = next((k for k, v in LAYERS.items() if sorted(v) == layers), "+".join(layers))
    return Cell(row.get("bucket") or task_bucket(task), layer, pair(row), row.get("effort"))


def _index(xs: tuple, x) -> int:
    return xs.index(x) if x in xs else len(xs)


def _pair_order(p: tuple[str, str]) -> tuple:
    """geth + Prysm first, then the pairs with one other client, then those with two."""
    return (p[0] != DEFAULT_EL) + (p[1] != DEFAULT_CL), p


def _order(c: Cell) -> tuple:
    return (_index(BUCKETS, c.bucket), c.bucket, _index(tuple(LAYERS), c.layer), c.layer, _pair_order(c.clients),
            _index(EFFORTS, c.effort) + (c.effort is None), c.effort or "")


def not_scored(row: dict, totals: dict) -> list[str]:
    """Why a row is not a scored row: the components with a scorer infrastructure error (summary.row_infra), or
    ["no score"] for a row without a score. Empty for a scored row."""
    return row_infra(row, totals) or ([] if row.get("score") is not None else ["no score"])


def compare(rows: list[dict], totals: dict | None = None, min_coverage: float = MIN_COVERAGE) -> dict:
    """The comparison of `rows` (report rows of one or more models): one entry per cell (`cells`), ranked on its
    common task set when that holds at least `min_coverage` of the cell's tasks, and the client effect.
    `totals`: fixed per-task denominators (default: every tasks/*/tests.json).

    Raises ValueError on rows of two headline versions or of two test sets, a row that records no model, a row of a
    task this checkout does not have (rows of earlier versions are not supported), and two rows of one model, task,
    client pair and effort: which of two attempts a board shows is the caller's choice, never a silent one."""
    if not 0 <= min_coverage <= 1:
        raise ValueError(f"min_coverage {min_coverage}: expected a share of the cell's tasks, from 0 to 1")
    totals = totals if totals is not None else load_totals()
    version = headline_version(rows, "a comparison")
    testset = testset_version(rows, "a comparison")
    cells: dict[Cell, dict[str, dict[str, dict]]] = {}    # cell -> model -> task -> row
    seen: dict[tuple, dict] = {}                           # (model, task, client pair, effort) -> row
    why: dict[int, list[str]] = {}                         # id(row) -> not_scored(row)
    for r in rows:
        if not r.get("model"):
            raise ValueError(f"a row of {row_key(r)} records no model: every row of a comparison must name its model "
                             "(eip_bench report --model fills the rows of a report JSON)")
        if r["task"] not in totals:
            raise ValueError(f"a row of {r['model']} names {r['task']!r}, a task this checkout does not have (rows of "
                             "earlier versions are not supported, rerun them)")
        if (old := seen.setdefault((r["model"], r["task"], pair(r), r.get("effort")), r)) is not r:
            raise ValueError(f"two rows of {r['model']} on {row_key(r)} at effort {r.get('effort')} (runs "
                             f"{old.get('run')} and {r.get('run')}): a comparison takes one row per model, task, client "
                             "pair and effort")
        cells.setdefault(cell_of(r), {}).setdefault(r["model"], {})[r["task"]] = r
        why[id(r)] = not_scored(r, totals)
    return {"headline": version, "testset": testset, "min_coverage": min_coverage, "rows": len(rows),
            "models": sorted({r["model"] for r in rows}),
            "cells": [_cell(c, cells[c], why, totals, min_coverage) for c in sorted(cells, key=_order)],
            **client_effect([r for r in rows if not why[id(r)]])}


def _cell(cell: Cell, by_model: dict[str, dict[str, dict]], why: dict[int, list[str]], totals: dict,
          min_coverage: float) -> dict:
    """One cell of the comparison: its coverage and, when its common set is large enough, the ranking on it."""
    infra = {m: {t: why[id(r)] for t, r in sorted(rows.items()) if why[id(r)]} for m, rows in by_model.items()}
    scored = {m: set(rows) - set(infra[m]) for m, rows in by_model.items()}
    tasks = set().union(*by_model.values())     # every task with a row in the cell, scored or not
    common = set.intersection(*scored.values())
    coverage = len(common) / len(tasks) if tasks else 0.0
    ranked = bool(common) and coverage >= min_coverage
    models = []
    for m, rows in by_model.items():
        asked = Counter(a for r in rows.values() if (a := r.get("effort_requested")) and a != r.get("effort"))
        e = {"model": m, "asked": dict(sorted(asked.items())), "rows": len(rows), "scored": sorted(scored[m]),
             "infra": infra[m]}
        if ranked:
            s = summarize([rows[t] for t in sorted(common)], totals)
            e.update(mean=s["averages"]["score"], solved=s["solved"], tests_passed=s["tests_passed"],
                     tests_total=s["tests_total"],
                     retired_rules={t: rules for t in sorted(common) if (rules := retired_rules(rows[t]))},
                     testset_mismatch={t: off for t in sorted(common) if (off := off_testset(rows[t]))})
        models.append(e)
    if ranked:   # by the mean score on the common set, ties sharing a rank
        models.sort(key=lambda e: (-e["mean"], e["model"]))
        for i, e in enumerate(models):
            tie = i and abs(e["mean"] - models[i - 1]["mean"]) < 1e-9
            e["rank"] = models[i - 1]["rank"] if tie else i + 1
        models = [{"rank": e.pop("rank"), "model": e.pop("model"), "score": round(e.pop("mean"), 4), **e}
                  for e in models]
    else:
        models.sort(key=lambda e: (-len(e["scored"]), e["model"]))
    left_out = {t: {"no_row": sorted(m for m in by_model if t not in by_model[m]),
                    "infra": sorted(m for m in by_model if t in infra[m])} for t in sorted(tasks - common)}
    return {"bucket": cell.bucket, "layer": cell.layer, "clients": {"el": cell.clients[0], "cl": cell.clients[1]},
            "effort": cell.effort, "tasks": sorted(tasks), "common": sorted(common), "coverage": round(coverage, 4),
            "ranked": ranked, "models": models, "left_out": left_out}


def client_effect(scored: list[dict]) -> dict:
    """The client effect of scored rows: for each model, effort and task with a row on geth + Prysm and on another
    client pair, the score on that pair minus the one on geth + Prysm (same model, task and effort, so nothing else
    differs). Averaged per bucket, layer and client pair over every model and task (`client_effect`, n: the model and
    task pairs, models: how many models they come from), and per model and effort as well
    (`client_effect_by_model`)."""
    by_task: dict[tuple, dict[tuple[str, str], dict]] = {}
    for r in scored:
        by_task.setdefault((r["model"], r.get("effort"), r["task"]), {})[pair(r)] = r
    diffs: dict[tuple, list[tuple[str, str | None, float]]] = {}    # (bucket, layer, pair) -> (model, effort, diff)
    for (model, effort, _), pairs in by_task.items():
        if (base := pairs.get(DEFAULT_PAIR)) is None:
            continue
        for p, r in pairs.items():
            if p != DEFAULT_PAIR:
                c = cell_of(r)
                diffs.setdefault((c.bucket, c.layer, p), []).append((model, effort, r["score"] - base["score"]))

    def mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4)

    def where(k: tuple) -> dict:
        return {"bucket": k[0], "layer": k[1], "clients": {"el": k[2][0], "cl": k[2][1]}}
    order = sorted(diffs, key=lambda k: _order(Cell(*k, None)))
    overall = [{**where(k), "n": len(diffs[k]), "models": len({m for m, _, _ in diffs[k]}),
                "mean": mean([d for _, _, d in diffs[k]])} for k in order]
    by_model = []
    for k in order:
        per: dict[tuple, list[float]] = {}
        for m, effort, d in diffs[k]:
            per.setdefault((m, effort), []).append(d)
        by_model += [{**where(k), "model": m, "effort": effort, "n": len(xs), "mean": mean(xs)}
                     for (m, effort), xs in sorted(per.items(), key=lambda x: (x[0][0], _index(EFFORTS, x[0][1])))]
    return {"client_effect": overall, "client_effect_by_model": by_model}


def load_rows(paths) -> list[dict]:
    """The report rows in `paths`: JSON files (a list of rows as eip_bench report writes them, or one row, as a results
    backup's score.json) and .eval logs. The logs are read together by headline.rows_from_logs (per_model: one row per
    model, effort asked for, task and client pair, the first valid attempt of each)."""
    rows, logs = [], []
    for p in map(Path, paths):
        if p.suffix == ".eval":
            logs.append(p)
            continue
        data = json.loads(p.read_text())
        got = data if isinstance(data, list) else [data]
        if not all(isinstance(x, dict) and x.get("task") for x in got):
            raise ValueError(f"{p}: not report rows (a JSON list of rows, or one row, each naming its task)")
        rows += got
    if logs:
        from .headline import rows_from_logs
        rows += rows_from_logs(logs, per_model=True)
    return rows


def _pair(c: dict) -> str:
    return f"{c['el']} + {c['cl']}"


def _title(cell: dict) -> str:
    effort = f"effort {cell['effort']}" if cell["effort"] else "effort not recorded"
    return f"{cell['bucket']} / {cell['layer']} / {_pair(cell['clients'])} / {effort}"


def _name(m: dict) -> str:
    """A model's name in a cell, with the effort asked for when its harness ran another one."""
    asked = [f"asked {lvl}" + ("" if n == m["rows"] else f" for {n} of {m['rows']} rows") for lvl, n in m["asked"].items()]
    return m["model"] + (f" ({', '.join(asked)})" if asked else "")


def _tasks(n: int) -> str:
    return f"{n} task" + ("" if n == 1 else "s")


def _render_cell(cell: dict) -> list[str]:
    n, k = len(cell["common"]), len(cell["tasks"])
    if cell["ranked"]:
        out = [f"Ranked on the {_tasks(n)} every model here has a scored row for, of the {_tasks(k)} with a row in this "
               "cell.",
               "", "| rank | model | score | solved | hidden tests passed | scored tasks | infra (rescore) |",
               "|---|---|---|---|---|---|---|"]
        for m in cell["models"]:
            tests = f"{m['tests_passed']}/{m['tests_total']} ({100 * m['tests_passed'] / max(m['tests_total'], 1):.1f}%)"
            out.append(f"| {m['rank']} | {_name(m)} | {m['score']:.3f} | {m['solved']}/{n} | {tests} "
                       f"| {len(m['scored'])} | {len(m['infra'])} |")
    else:
        reason = (f"no task in common, of the {_tasks(k)} with a row in this cell" if not n else
                  f"{_tasks(n)} in common, of the {_tasks(k)} with a row in this cell ({100 * cell['coverage']:.0f}%, "
                  "below the minimum share)")
        out = [f"Not ranked: {reason}.", "", "| model | scored tasks | infra (rescore) |", "|---|---|---|"]
        out += [f"| {_name(m)} | {len(m['scored'])} | {len(m['infra'])} |" for m in cell["models"]]
    if cell["left_out"]:
        comps = {(m["model"], t): "+".join(c) for m in cell["models"] for t, c in m["infra"].items()}

        def who(t: str, w: dict) -> str:
            infra = {comps[m, t] for m in w["infra"]}
            if len(w["infra"]) == len(cell["models"]) > 1 and len(infra) == 1:
                return f"every model infra: {infra.pop()}"
            return ", ".join([*w["no_row"], *(f"{m} infra: {comps[m, t]}" for m in w["infra"])])
        out += ["", "Tasks not in common, with the models that have no scored row for them (no row, or a row with a "
                "scorer infrastructure error and its components, to rescore): "
                + ", ".join(f"{t} ({who(t, w)})" for t, w in cell["left_out"].items()) + "."]
    retired = [f"{m['model']} {t} ({', '.join(v)})" for m in cell["models"] for t, v in (m.get("retired_rules") or {}).items()]
    if retired:
        out += ["", "Ranked rows scored under rules the scorers no longer apply (rescore them): " + ", ".join(retired) + "."]
    off = [f"{m['model']} {t} ({', '.join(v)})" for m in cell["models"] for t, v in (m.get("testset_mismatch") or {}).items()]
    if off:
        out += ["", "Ranked rows scored on other task inputs than their test set pins (rescore them): " + ", ".join(off) + "."]
    return out


def _render_effect(c: dict) -> list[str]:
    if not c["client_effect"]:
        return ["No model has a task scored on geth + prysm and on another client pair at the same effort."]
    out = ["The score of a model on a task on another client pair minus its score on the same task on geth + prysm, at "
           "the same effort, averaged over every model and task scored on both (n: the model and task pairs). Each "
           "pair keeps its own cells above: this is how far a pair's scores sit from geth + prysm, not a correction.",
           "", "| bucket | layer | client pair | n | models | mean change |", "|---|---|---|---|---|---|"]
    out += [f"| {e['bucket']} | {e['layer']} | {_pair(e['clients'])} | {e['n']} | {e['models']} | {e['mean']:+.3f} |"
            for e in c["client_effect"]]
    out += ["", "### Client effect by model", "", "| bucket | layer | client pair | model | effort | n | mean change |",
            "|---|---|---|---|---|---|---|"]
    out += [f"| {e['bucket']} | {e['layer']} | {_pair(e['clients'])} | {e['model']} | {e['effort'] or 'not recorded'} "
            f"| {e['n']} | {e['mean']:+.3f} |" for e in c["client_effect_by_model"]]
    return out


def render(c: dict) -> str:
    """Markdown of a comparison (`compare`)."""
    ts = f", test set {c['testset']['version']}" if c.get("testset") else ""
    lines = [f"# Model comparison (headline {c['headline'] or '-'}{ts})", "",
             f"{c['rows']} rows of {len(c['models'])} models" + (f": {', '.join(c['models'])}." if c["models"] else "."),
             "",
             "Each cell is one bucket, layer, client pair and effort, the effort the agent ran at (a model whose "
             "harness ran another level than the one asked for is in the cell of the level it ran at, marked with the "
             "level asked for). Scores of two cells are never averaged together. Within a cell, the models are ranked "
             "only on the tasks every one of them has a scored row for (its common task set), and a cell whose common "
             f"set holds less than {100 * c['min_coverage']:.0f}% of its tasks (every task with a row in it) is not ranked "
             "(--min-coverage). A row with a scorer infrastructure error is not a scored row: it is listed, to rescore."]
    for cell in c["cells"]:
        lines += ["", f"## {_title(cell)}", "", *_render_cell(cell)]
    lines += ["", "## Client effect", "", *_render_effect(c)]
    return "\n".join(lines) + "\n"
