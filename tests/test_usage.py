import json

from eip_bench.reporting.usage import fmt_tokens, run_usage


def _w(p, recs):
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")


def test_claude_session_counts_each_response_once(tmp_path):
    u = {"input_tokens": 10, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 100, "output_tokens": 50}
    _w(tmp_path / "transcript.jsonl", [
        {"type": "user", "message": {"content": "hi"}},
        {"type": "assistant", "message": {"id": "m1", "usage": u}},      # two content blocks of one response
        {"type": "assistant", "message": {"id": "m1", "usage": u}},
        {"type": "assistant", "message": {"id": "m2", "usage": {**u, "output_tokens": 5}}},
    ])
    sub = tmp_path / "transcript-subagents"
    sub.mkdir()
    _w(sub / "a.jsonl", [{"type": "assistant", "message": {"id": "s1", "usage": u}}])
    got = run_usage(tmp_path)
    assert got == {"input": 30, "cache_read": 3000, "cache_write": 300, "output": 105, "requests": 3, "total": 3435,
                   "cost_usd": None, "cost_by_kind": None}


def test_codex_input_includes_cached(tmp_path):
    _w(tmp_path / "transcript.jsonl", [
        {"type": "thread.started"},
        {"type": "turn.completed", "usage": {"input_tokens": 1000, "cached_input_tokens": 900, "output_tokens": 20}},
    ])
    assert run_usage(tmp_path) == {"input": 100, "cache_read": 900, "cache_write": 0, "output": 20, "requests": 1,
                                   "total": 1020, "cost_usd": None, "cost_by_kind": None}


def test_no_transcript_or_no_usage(tmp_path):
    assert run_usage(tmp_path) is None
    (tmp_path / "transcript.jsonl").write_text("not json\n")
    assert run_usage(tmp_path) is None


def test_fmt():
    assert fmt_tokens(None) == "-" and fmt_tokens(41_000_000) == "41.00M" and fmt_tokens(296_052) == "296k"


def test_cost_per_request_with_long_context_tier(tmp_path):
    # claude-haiku-5-5: $0.10 in / $0.01 cache read / $0.125 cache write / $0.50 out; prompts over 100K tokens at
    # $0.50 / $0.05 / $0.625 / $2.50
    small = {"input_tokens": 1000, "cache_read_input_tokens": 50_000, "cache_creation_input_tokens": 0, "output_tokens": 2000}
    big = {"input_tokens": 1000, "cache_read_input_tokens": 150_000, "cache_creation_input_tokens": 0, "output_tokens": 2000}
    _w(tmp_path / "transcript.jsonl", [{"type": "assistant", "message": {"id": "a", "usage": small}},
                                       {"type": "assistant", "message": {"id": "b", "usage": big}}])
    got = run_usage(tmp_path, "claude-haiku-5-5")
    want = (1000 * 0.10 + 50_000 * 0.01 + 2000 * 0.50 + 1000 * 0.50 + 150_000 * 0.05 + 2000 * 2.50) / 1e6
    assert got["cost_usd"] == round(want, 4)
    assert abs(sum(got["cost_by_kind"].values()) - want) < 1e-4
    assert got["cost_by_kind"]["output"] == round((2000 * 0.50 + 2000 * 2.50) / 1e6, 4)


def test_codex_turn_is_never_tiered(tmp_path):
    # a Codex turn sums every request of the turn: 900K input says nothing about one prompt, so base rates apply
    _w(tmp_path / "transcript.jsonl", [
        {"type": "turn.completed", "usage": {"input_tokens": 900_000, "cached_input_tokens": 800_000, "output_tokens": 1000}}])
    got = run_usage(tmp_path, "gpt-6.1-sol")
    assert got["cost_usd"] == round((100_000 * 2.00 + 800_000 * 0.10 + 1000 * 10.00) / 1e6, 4)


def test_unknown_model_has_no_cost():
    from eip_bench.reporting.pricing import cost, price
    assert cost("not-a-model", {"input": 5}) is None
    assert cost("claude-opus-5-5", {"input": 1_000_000, "output": 1_000_000}) == 24.0
    # a tiered model (long-context rates): the per-request cost usage.py recorded wins
    assert cost("claude-haiku-5-5", {"input": 1, "cost_usd": 3.5}) == 3.5
    # a flat-priced model: its token sums at the current table (a price correction reaches old rows, 2026-12-06)
    assert cost("claude-opus-5-5", {"input": 1_000_000, "cost_usd": 3.5}) == price("claude-opus-5-5")["input"]


def test_scorer_times_from_spans():
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace as N

    from eip_bench.reporting.headline import scorer_times
    t = datetime(2026, 11, 16, tzinfo=timezone.utc)
    ev = [N(event="span_begin", type="solver", id="s", name="attempt", timestamp=t),
          N(event="span_begin", type="scorer", id="g", name="gate", timestamp=t),
          N(event="span_end", id="g", timestamp=t + timedelta(seconds=120)),
          N(event="span_begin", type="scorer", id="d", name="diff_size", timestamp=t),
          N(event="span_end", id="d", timestamp=t + timedelta(milliseconds=5)),
          N(event="span_begin", type="scorer", id="p", name="pair", timestamp=t),
          N(event="span_end", id="p", timestamp=t + timedelta(seconds=30))]
    assert scorer_times(N(events=ev)) == {"scorer_s": {"gate": 120.0, "pair": 30.0}, "scoring_s": 150}
    assert scorer_times(N(events=None)) == {}


def test_enrich_rows_for_readers_without_a_checkout():
    from eip_bench.reporting.report import enrich
    row = {"task": "x", "gate": {"ok": True}, "direct": [3, 3], "hive": {"score": 1.0, "passed": 2, "total": 2},
           "score": 1.0, "tokens": {"input": 1_000_000, "cache_read": 0, "cache_write": 0, "output": 0}}
    (r,) = enrich([dict(row)], {"agent_model": "claude-opus-5-5", "harness": "claude"}, "2026-11-16",
                  totals={"x": {"direct": 3, "hive": 2}})
    assert (r["model"], r["harness"], r["solved"], r["tests_passed"], r["tests_total"], r["cost_usd"]) == \
        ("claude-opus-5-5", "claude", True, 5, 5, 4.0)
    (r,) = enrich([dict(row, direct=[2, 3])], {"agent_model": "claude-opus-5-5"}, "2026-11-16",
                  totals={"x": {"direct": 3, "hive": 2}})
    assert r["solved"] is False and r["tests_passed"] == 4


def test_gemini_and_deepseek_prices():
    # list prices published 2026-12-04 (pricing.py): the cost of a token sum is never guessed, so these must be set
    from eip_bench.reporting import pricing
    toks = {"input": 1_000_000, "cache_read": 10_000_000, "cache_write": 0, "output": 100_000}
    assert round(pricing.cost("gemini-4-carbon", toks), 4) == round(4.00 + 10 * 0.20 + 0.1 * 20.00, 4)
    assert round(pricing.cost("gemini-4-neon", toks), 4) == round(3.00 + 10 * 0.15 + 0.1 * 15.00, 4)
    assert round(pricing.cost("deepseek-v4.1-flash", toks), 4) == round(0.30 + 10 * 0.006 + 0.1 * 1.20, 4)
    assert pricing.cost("qwen3.8-27b", toks) is None   # no published list price: no cost
