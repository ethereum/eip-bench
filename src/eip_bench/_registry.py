"""Inspect entry point (`inspect_ai` group): makes `eip_bench/eip_bench` and `eip_bench/<plugin>` resolvable by name."""
from .plugins.protocol import load_plugins
from .runtime.benchmark import eip_bench  # noqa: F401

load_plugins()
