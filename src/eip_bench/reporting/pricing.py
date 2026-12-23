"""Hardcoded API prices (USD per 1M tokens) of the agent models, for the cost columns of the report.

Standard tier, list prices as published on 2026-11-16:
  * Claude: platform.claude.com/docs/en/about-claude/pricing. Cache writes are the 5-minute writes (1.25x input).
    Claude Haiku 5.5 bills a request whose prompt exceeds 100K tokens at its long-context rates.
    Claude Opus 5.6 / Sonnet 5.6: the same page as published on 2026-12-22 (the rates of Opus 5.5 / Sonnet 5.5; no
    long-context rate: the 1M window bills at standard pricing).
  * OpenAI: developers.openai.com/api/docs/pricing. Cache writes are the 30-minute writes. A request whose input
    exceeds 272K tokens is billed at the long-context rates. gpt-6.2-sol / gpt-6.2-astra: the Standard table as
    published on 2026-11-25. gpt-6.3-astra: the Standard table and its model page as published on 2026-12-12 (the same
    rates as gpt-6.2-astra: $8 input, $0.40 cached input, $10 30-minute cache writes, $40 output; above 272K input
    tokens $16 / $0.80 / $20 / $60 for the whole request).
  * Google: ai.google.dev/gemini-api/docs/pricing (served from aistudio.google.com/docs/pricing), the Standard paid
    tier as published on 2026-12-04. Output includes thinking tokens; Gemini 4 has implicit caching only, so the
    cache reads are the "context caching price" and there is no cache-write price (cache writes bill as input).
    One flat rate at every prompt size.
  * DeepSeek: api-docs.deepseek.com/quick_start/pricing, as published on 2026-12-04: deepseek-v4.1-flash is the API's
    `deepseek-flash` (DeepSeek-V4.1-Flash-1017). The PEAK rates (the off-peak hours bill half): cache-miss input,
    cache-hit input as cache reads, no cache-write price (cache writes bill as input).
  * Qwen (OpenRouter): qwen4-35b-a3b at the model's OpenRouter list price for qwen/qwen4-35b-a3b, as published on
    2026-12-06 ($0.06 input / $0.003 cache read / $0.36 output; the first-party Alibaba endpoint bills the same), no
    cache-write price (cache writes bill as input). The 2026-12-05 table used the cheapest PrimeIntellect fp8 endpoint
    ($0.03 / $0.18), but the price-sorted fp8/bf16 routing (sandbox/pi/models.json) falls back across endpoints: a
    36-request sample of OpenRouter generations (2026-12-06) went PrimeIntellect 18 (its $0.06 tier), Venice 13 (no
    cache discount), AkashML 3, Featherless 2 and billed 1.69x that endpoint's price (0.85x the list price); the key's
    total spend per attempt matches the list price. Like every other model, oMLX-served (local) attempts are priced
    at the same list price.

The buckets are those of `eip_bench.reporting.usage`: `input` (uncached input), `cache_read`, `cache_write`, `output` (output
includes reasoning / thinking tokens). OpenAI models without a published cache-write price bill their cache writes
as input. A model missing here has no cost (None), never a guessed one.
"""
from __future__ import annotations

KEYS = ("input", "cache_read", "cache_write", "output")


def _p(i: float, cr: float, cw: float, o: float, long: dict | None = None) -> dict:
    return {"input": i, "cache_read": cr, "cache_write": cw, "output": o, **({"long": long} if long else {})}


def _long(threshold: int, i: float, cr: float, cw: float, o: float) -> dict:
    return {"threshold": threshold, **_p(i, cr, cw, o)}


PRICES: dict[str, dict] = {
    # Anthropic
    "claude-fable-5-2": _p(8.00, 0.20, 10.00, 40.00),
    "claude-mythos-5-2": _p(8.00, 0.20, 10.00, 40.00),
    "claude-fable-5-1": _p(10.00, 0.25, 12.50, 50.00),
    "claude-mythos-5-1": _p(10.00, 0.25, 12.50, 50.00),
    "claude-fable-5": _p(10.00, 1.00, 12.50, 50.00),
    "claude-opus-5-6": _p(4.00, 0.20, 5.00, 20.00),
    "claude-opus-5-5": _p(4.00, 0.20, 5.00, 20.00),
    "claude-opus-5": _p(5.00, 0.50, 6.25, 25.00),
    "claude-opus-4-8": _p(5.00, 0.50, 6.25, 25.00),
    "claude-opus-4-7": _p(5.00, 0.50, 6.25, 25.00),
    "claude-opus-4-6": _p(5.00, 0.50, 6.25, 25.00),
    "claude-sonnet-5-6": _p(2.00, 0.10, 2.50, 10.00),
    "claude-sonnet-5-5": _p(2.00, 0.10, 2.50, 10.00),
    "claude-sonnet-5": _p(2.00, 0.20, 2.50, 10.00),
    "claude-sonnet-4-6": _p(3.00, 0.30, 3.75, 15.00),
    "claude-haiku-5-5": _p(0.10, 0.01, 0.125, 0.50, _long(100_000, 0.50, 0.05, 0.625, 2.50)),
    "claude-haiku-4-5": _p(1.00, 0.10, 1.25, 5.00),
    # OpenAI
    "gpt-6-astra": _p(10.00, 1.00, 12.50, 50.00, _long(272_000, 20.00, 2.00, 25.00, 75.00)),
    "gpt-6.3-astra": _p(8.00, 0.40, 10.00, 40.00, _long(272_000, 16.00, 0.80, 20.00, 60.00)),
    "gpt-6.2-astra": _p(8.00, 0.40, 10.00, 40.00, _long(272_000, 16.00, 0.80, 20.00, 60.00)),
    "gpt-6.2-sol": _p(2.00, 0.10, 2.50, 10.00, _long(272_000, 4.00, 0.20, 5.00, 15.00)),
    "gpt-6.1-sol": _p(2.00, 0.10, 2.50, 10.00, _long(272_000, 4.00, 0.20, 5.00, 15.00)),
    "gpt-6.1-terra": _p(1.00, 0.05, 1.25, 5.00, _long(272_000, 2.00, 0.10, 2.50, 7.50)),
    "gpt-6-sol": _p(2.00, 0.20, 2.50, 10.00, _long(272_000, 4.00, 0.40, 5.00, 15.00)),
    "gpt-6-luna": _p(0.10, 0.01, 0.125, 0.50, _long(272_000, 0.20, 0.02, 0.25, 0.75)),
    "gpt-5.6-sol": _p(4.00, 0.40, 5.00, 20.00, _long(272_000, 8.00, 0.80, 10.00, 30.00)),
    "gpt-5.6-terra": _p(2.00, 0.20, 2.50, 12.00, _long(272_000, 4.00, 0.40, 5.00, 18.00)),
    "gpt-5.6-luna": _p(0.20, 0.02, 0.25, 1.20, _long(272_000, 0.40, 0.04, 0.50, 1.80)),
    "gpt-5.5": _p(5.00, 0.50, 5.00, 30.00, _long(272_000, 10.00, 1.00, 10.00, 45.00)),
    "gpt-5.4": _p(2.50, 0.25, 2.50, 15.00, _long(272_000, 5.00, 0.50, 5.00, 22.50)),
    "gpt-5.4-mini": _p(0.75, 0.075, 0.75, 4.50),
    "gpt-5.2": _p(1.75, 0.175, 1.75, 14.00),
    "gpt-5.1": _p(1.25, 0.125, 1.25, 10.00),
    "gpt-5": _p(1.25, 0.125, 1.25, 10.00),
    "gpt-5-mini": _p(0.25, 0.025, 0.25, 2.00),
    # Google
    "gemini-4-carbon": _p(4.00, 0.20, 4.00, 20.00),
    "gemini-4-neon": _p(3.00, 0.15, 3.00, 15.00),
    # DeepSeek (peak)
    "deepseek-v4.1-flash": _p(0.30, 0.006, 0.30, 1.20),
    "deepseek-v4.1-flash-v1214": _p(0.30, 0.006, 0.30, 1.20),   # DeepSeek-V4.1-Flash-1214, the same API rates
    # Qwen (OpenRouter, the cheapest fp8/bf16 endpoint)
    "qwen4-35b-a3b": _p(0.06, 0.003, 0.06, 0.36),
}


def price(model: str | None) -> dict | None:
    return PRICES.get(model or "")


def request_cost_by_kind(model: str | None, u: dict, tiered: bool = True) -> dict | None:
    """USD of one request per bucket ({input, cache_read, cache_write, output}); the long-context rates apply when
    its prompt (uncached input + cache reads + cache writes) exceeds the model's threshold (`tiered=False` for a Codex
    turn, which sums every request of the turn)."""
    p = price(model)
    if p is None:
        return None
    lg = p.get("long")
    if tiered and lg and sum(int(u.get(k) or 0) for k in KEYS[:3]) > lg["threshold"]:
        p = lg
    return {k: int(u.get(k) or 0) * p[k] / 1e6 for k in KEYS}


def _flat(p: dict | None) -> bool:
    """A model priced at one rate at every prompt size: its per-request costs add up to its token sums at the same
    rates, so its rows are re-priced at the CURRENT table (a price correction reaches every row)."""
    return p is not None and not p.get("long")


def cost_by_kind(model: str | None, tokens: dict | None) -> dict | None:
    """USD per bucket of a run: the token sums at the current rates for a flat-priced model; for a tiered one the
    per-request split `eip_bench.reporting.usage` recorded, else (the model had no price when the run was recorded) the
    sums at the base rates."""
    if not tokens:
        return None
    p = price(model)
    if tokens.get("cost_by_kind") and not _flat(p):
        return tokens["cost_by_kind"]
    return None if p is None else {k: round(int(tokens.get(k) or 0) * p[k] / 1e6, 4) for k in KEYS}


def cost(model: str | None, tokens: dict | None) -> float | None:
    """USD of a run: its token sums at the current rates for a flat-priced model (_flat); for a tiered one the
    per-request cost `eip_bench.reporting.usage` recorded, else (the model had no price when the run was recorded) the
    sums at the base rates."""
    if not tokens:
        return None
    p = price(model)
    if tokens.get("cost_usd") is not None and not _flat(p):
        return tokens["cost_usd"]
    return None if p is None else sum(int(tokens.get(k) or 0) * p[k] for k in KEYS) / 1e6
