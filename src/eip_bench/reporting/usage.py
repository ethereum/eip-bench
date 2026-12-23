"""Token usage of an agent run, read from the transcripts it left in the run dir.

Formats:
  * Claude Code session JSONL (TUI mode) and `claude -p` stream-json: one `assistant` record per content block, all
    blocks of one API response share `message.id` and carry the same `message.usage`; counted once per id (last seen).
  * Codex `exec --json`: `turn.completed` events with a per-turn `usage`; `input_tokens` already includes
    `cached_input_tokens`, so uncached input = input - cached.
  * Antigravity `agy -p --output-format stream-json`: a `step_update` event per finished model response
    (`agent_response` step) with its `usage`: `input_tokens` is the uncached input, `cache_read_tokens` the cached part,
    `output_tokens` includes `thinking_tokens`; counted once per (conversation, step) (last seen).
  * Pi `--mode json`: a `message_end` event per assistant message with pi's normalised `usage` (`input` uncached,
    `cacheRead`, `cacheWrite`, `output` including reasoning); a failed request (no tokens) is not counted.
Subagent transcripts (run_dir/transcript-subagents/*.jsonl, Claude Agent tool) are part of the run and are added.

Buckets: `input` (uncached input), `cache_read`, `cache_write` (Claude cache creation; Codex `cache_write_input_tokens`),
`output` (includes reasoning/thinking tokens) and `total` = their sum. `requests` = API responses / Codex turns.
With the agent's model, `cost_usd` is the run's cost at `eip_bench.reporting.pricing`, summed per request (Claude long-context
rates apply per request); None for a model without a price.
"""
from __future__ import annotations

import json
from pathlib import Path

KEYS = ("input", "cache_read", "cache_write", "output")


def _empty() -> dict:
    return {k: 0 for k in KEYS} | {"requests": 0}


def file_usage(path: Path, model: str | None = None) -> dict:
    from .pricing import price
    out = _empty() | {"cost_usd": 0.0 if price(model) else None,
                      "cost_by_kind": {k: 0.0 for k in KEYS} if price(model) else None}
    by_id: dict[str, dict] = {}
    agy_steps: dict[tuple, dict] = {}
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            t = d.get("type")
            if t == "assistant" and isinstance(d.get("message"), dict):
                m = d["message"]
                if isinstance(m.get("usage"), dict):
                    by_id[m.get("id") or f"_{len(by_id)}"] = m["usage"]
            elif t == "turn.completed" and isinstance(d.get("usage"), dict):
                u = d["usage"]
                cached = int(u.get("cached_input_tokens") or 0)
                t = {"input": max(int(u.get("input_tokens") or 0) - cached, 0), "cache_read": cached,
                     "cache_write": int(u.get("cache_write_input_tokens") or 0), "output": int(u.get("output_tokens") or 0)}
                _add(out, t, model, tiered=False)
            elif (t == "message_end" and isinstance(d.get("message"), dict) and d["message"].get("role") == "assistant"
                  and isinstance(d["message"].get("usage"), dict)):   # pi
                u = d["message"]["usage"]
                t = {"input": int(u.get("input") or 0), "cache_read": int(u.get("cacheRead") or 0),
                     "cache_write": int(u.get("cacheWrite") or 0), "output": int(u.get("output") or 0)}
                if any(t.values()):
                    _add(out, t, model, tiered=True)
            elif (d.get("event") == "step_update" and isinstance(d.get("step_update"), dict)
                  and isinstance(d["step_update"].get("usage"), dict)):   # agy
                su = d["step_update"]
                agy_steps[(su.get("conversation_id"), su.get("step_index"))] = su["usage"]
    for u in agy_steps.values():
        _add(out, {"input": int(u.get("input_tokens") or 0), "cache_read": int(u.get("cache_read_tokens") or 0),
                   "cache_write": 0, "output": int(u.get("output_tokens") or 0)}, model, tiered=True)
    for u in by_id.values():
        _add(out, {"input": int(u.get("input_tokens") or 0), "cache_read": int(u.get("cache_read_input_tokens") or 0),
                   "cache_write": int(u.get("cache_creation_input_tokens") or 0), "output": int(u.get("output_tokens") or 0)},
             model, tiered=True)
    return out


def _add(out: dict, t: dict, model: str | None, tiered: bool) -> None:
    from .pricing import request_cost_by_kind
    for k in KEYS:
        out[k] += t[k]
    out["requests"] += 1
    if out["cost_usd"] is not None:
        by = request_cost_by_kind(model, t, tiered=tiered)
        out["cost_usd"] += sum(by.values())
        for k in KEYS:
            out["cost_by_kind"][k] += by[k]


def run_usage(run: Path, model: str | None = None) -> dict | None:
    """Summed usage of run/transcript.jsonl and its subagent transcripts; None if there is no transcript or no usage."""
    run = Path(run)
    files = [run / "transcript.jsonl"] if (run / "transcript.jsonl").is_file() else []
    files += sorted((run / "transcript-subagents").glob("*.jsonl")) if (run / "transcript-subagents").is_dir() else []
    if not files:
        return None
    from .pricing import price
    priced = price(model) is not None
    tot = _empty() | {"cost_usd": 0.0 if priced else None, "cost_by_kind": {k: 0.0 for k in KEYS} if priced else None}
    for p in files:
        u = file_usage(p, model)
        for k in (*KEYS, "requests"):
            tot[k] += u[k]
        if priced:
            tot["cost_usd"] += u["cost_usd"]
            for k in KEYS:
                tot["cost_by_kind"][k] += u["cost_by_kind"][k]
    if not tot["requests"]:
        return None
    tot["total"] = sum(tot[k] for k in KEYS)
    if priced:
        tot["cost_usd"] = round(tot["cost_usd"], 4)
        tot["cost_by_kind"] = {k: round(v, 4) for k, v in tot["cost_by_kind"].items()}
    return tot


def fmt_tokens(n: int | float | None) -> str:
    if n is None:
        return "-"
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"
