"""Bench report (Markdown + JSON rows) from one or more Inspect logs of the eip_bench task.

    python -m eip_bench report <log.eval>... [--out DIR] [--name NAME]

Rows are rebuilt from the plugin results (eip_bench.reporting.headline). Plugins outside the headline are listed in their
own column.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .summary import render, row_key, summarize
from .usage import fmt_tokens

HEADER = ("| EIP | Direct (hidden) | Hive (all block fixtures) | Resource | Full node | RPC | Attacks "
          "| CL vectors | Pair devnet | Conformance | Score | Agent time | Scoring time | Input | Cache read | Cache write "
          "| Output | Cost | Other plugins |\n"
          "|" + "---|" * 19)


def _comp(c) -> str:
    if not c:
        return "-"
    if c.get("score") is None:
        return "error"
    return f"{c['score']:.3f}" + (f" ({', '.join(map(str, c['failed']))[:120]})" if c.get("failed") else "")


def row_line(x: dict) -> str:
    h = x["hive"]
    hv = h.get("skipped") or ("error" if h.get("score") is None else   # Hive infrastructure error: no score
                              f"{h['score']:.3f}" + (f" (failed: {', '.join(h['failed_groups'])})" if h.get("failed_groups") else ""))
    wall = f"{round((x.get('wall_s') or 0) / 60, 1)} min" + (f" (limit {round(x['time_limit_s'] / 60)})" if x.get("time_limit_s") else "")
    tok = x.get("tokens") or {}
    scoring = "-" if x.get("scoring_s") is None else f"{x['scoring_s'] / 60:.1f} min"
    other_parts = [f"{k} {v['value']}" for k, v in (x.get("plugins") or {}).items()]
    for lp in ("diff_fuzz", "perf_scale", "byzantine_security",
               "multi_node_devnet", "cross_interop", "multi_fork_lifecycle"):
        if x.get(lp) is not None:
            other_parts.append(f"{lp} {_comp(x[lp])}")
    other = ", ".join(other_parts) or "-"
    d = x.get("direct") or [None, None]
    return (f"| {row_key(x)} | {'-' if d[1] is None else f'{d[0]}/{d[1]}'} | {hv} "
            f"| {_comp(x.get('resource'))} | {_comp(x.get('fullnode'))} | {_comp(x.get('rpc'))} | {_comp(x.get('attacks'))} "
            f"| {_comp(x.get('cl'))} | {_comp(x.get('pair'))} | {x.get('score_conformance', x['score'])} | {x['score']} | {wall} "
            f"| {scoring} | {fmt_tokens(tok.get('input'))} | {fmt_tokens(tok.get('cache_read'))} "
            f"| {fmt_tokens(tok.get('cache_write'))} | {fmt_tokens(tok.get('output'))} | {fmt_usd(x.get('cost_usd'))} | {other} |")


def fmt_usd(v: float | None) -> str:
    return "-" if v is None else f"${v:,.2f}"


def enrich(rows: list[dict], args: dict, created: str, totals: dict | None = None) -> list[dict]:
    """Fields an external reader of the JSON rows needs without the checkout: the agent model and harness, the
    run date (`created`: when the eval was created, before any of its attempts started, so it dates no attempt and no
    scoring, which the row's `scored_at` does), the task's bucket, whether every hidden test passed, the hidden tests
    passed out of the task's fixed total, and the cost (eip_bench.reporting.pricing)."""
    from ..config import task_bucket
    from .pricing import cost, cost_by_kind
    from .summary import counts, load_totals
    totals = totals if totals is not None else load_totals()
    for x in rows:
        x.setdefault("model", args.get("agent_model") or None)
        x.setdefault("harness", args.get("harness") or "claude")
        x.setdefault("created", created)
        try:
            x["bucket"] = task_bucket(x["task"])
        except Exception:  # noqa: BLE001  a task this checkout does not know
            x["bucket"] = None
        c = counts(x, totals)
        x["tests_passed"], x["tests_total"] = sum(p for p, _ in c.values()), sum(t for _, t in c.values())
        x["solved"] = None if x.get("score") is None else bool(c and all(p == t for p, t in c.values()))
        x["cost_usd"] = cost(x.get("model"), x.get("tokens"))
        x["cost_by_kind"] = cost_by_kind(x.get("model"), x.get("tokens"))
    return rows


def placement_line(rows: list) -> str:
    """Where the agents ran (each attempt's result.json `agent_sandbox`), with every container limit of the rows (one
    for every agent since #322, config.AGENT_LIMITS, but older rows ran under others), and the rows whose limits an
    environment override set (`limits_env`)."""
    from collections import Counter
    sb = [x.get("agent_sandbox") or {"mode": "host"} for x in rows]
    dock = [x for x in sb if x.get("mode") == "docker"]
    if dock and len(dock) == len(sb):
        d = dock[0]
        lim = Counter(f"{x['cpus']} CPUs / {x.get('memory')}" if x.get("cpus") else "limits not recorded" for x in dock)
        limits = ", ".join(k if len(lim) == 1 else f"{k} ({n} row{'s' * (n != 1)})" for k, n in lim.most_common())
        over = sum(1 for x in dock if x.get("limits_env"))
        env = f", {over} row{'s' * (over != 1)} under an environment override of the repo's limits" if over else ""
        return (f"Sandboxed agent (Docker): one container per attempt, {d.get('image')} ({(d.get('image_id') or '')[:19]}), "
                f"{limits}, {d.get('pids')} pids, internal network with allowlisted model-API egress only{env}")
    if dock:
        return f"Mixed agent placement: {len(dock)} sandboxed agent (Docker), {len(sb) - len(dock)} host-local agent (not leak-proof)"
    return "Host-local agent (smoke, not leak-proof)"


def render_report(rows: list[dict], title: str) -> str:
    from .headline import HEADLINE
    s = summarize(rows)     # rows of more than one headline version raise ValueError
    version = s["headline"] or HEADLINE
    empty = "" if version == "v1" else ", 0 for an empty patch"
    lines = [f"# {title}", "", f"{placement_line(rows)}; k=1.", "",
             f"Score = mean of the components the EIP has{empty} (headline {version}). "
             "Conformance = mean(direct, Hive, CL vectors).", "", HEADER]
    lines += [row_line(x) for x in rows]
    lines += ["", "## Headline scores", "", render(s)]
    return "\n".join(lines) + "\n"


def write(logs: list[Path], out_dir: Path, name: str | None = None, model: str | None = None,
          harness: str | None = None) -> Path:
    """Report of Inspect logs (.eval), or of earlier report rows (.json: e.g. a report from before the usage columns;
    tokens are read again from the run dirs' transcripts where they still exist, the model comes from `model` or the
    run's result.json)."""
    if all(Path(p).suffix == ".json" for p in logs):
        rows, args, created = _rows_from_json(logs, model, harness)
    else:
        from inspect_ai.log import read_eval_log

        from .headline import rows_from_logs
        rows = rows_from_logs(logs)
        h = read_eval_log(str(logs[-1]), header_only=True)
        args, created = dict(h.eval.task_args or {}), h.eval.created
        if model:
            args["agent_model"] = model
    enrich(rows, args, created)
    title = f"eip-bench: {args.get('harness') or 'claude'} {args.get('agent_model') or ''}, {created[:10]}".rstrip()
    if len(efforts := {x.get("effort") for x in rows}) == 1 and None not in efforts:   # no effort recorded: the model default
        title += f", {efforts.pop()} effort"
    ec, cc = args.get("el_client") or "geth", args.get("cl_client") or "prysm"
    if (ec, cc) != ("geth", "prysm"):
        title += f" ({ec} + {cc})"
    name = name or Path(logs[-1]).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(rows, indent=1))   # not with_suffix: a name may hold dots (gpt-5.6-luna)
    (out_dir / f"{name}.md").write_text(render_report(rows, title))
    return out_dir / f"{name}.md"


def _rows_from_json(paths: list[Path], model: str | None, harness: str | None) -> tuple[list[dict], dict, str]:
    import datetime

    from .headline import headline_v2
    from .summary import COMPONENTS
    from .usage import run_usage
    rows, created = [], None
    for p in paths:
        for x in json.loads(Path(p).read_text()):
            x = dict(x)
            if not any(k in x for k in COMPONENTS):   # no component at all: never scored (pending), no report row
                print(f"[report] {x.get('task')}: a row of {p} was never scored ({x.get('run')}): left out",
                      file=sys.stderr, flush=True)
                continue
            res = Path(x.get("run") or "/nonexistent") / "result.json"
            r = json.loads(res.read_text()) if res.is_file() else {}
            m = model or x.get("model") or r.get("model")
            x["model"], x["harness"] = m, harness or x.get("harness") or r.get("harness")
            if not x.get("tokens") and x.get("run") and Path(x["run"]).is_dir():
                x["tokens"] = run_usage(Path(x["run"]), m)
            created = created or x.get("created")
            rows.append(headline_v2(x))
    # the run date: the earliest attempt's start (run dirs end in its epoch, <task>-<harness>-split<n>-<epoch>), else
    # the file's mtime
    import re
    starts = [int(m.group(1)) for x in rows if (m := re.search(r"-(\d{10})$", str(x.get("run") or "")))]
    when = min(starts) if starts else Path(paths[-1]).stat().st_mtime
    created = created or datetime.datetime.fromtimestamp(when, datetime.timezone.utc).isoformat()
    return rows, {"agent_model": model or (rows[0].get("model") if rows else None),
                  "harness": harness or (rows[0].get("harness") if rows else None)}, created
