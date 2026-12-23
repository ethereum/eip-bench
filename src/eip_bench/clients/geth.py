"""geth (go-ethereum): the default EL client (shared ELAdapter hooks + geth gate/direct/attacks/devnet)."""
from __future__ import annotations

from pathlib import Path

from .adapter import ELAdapter, PromptFacts, format_direct_result

FACTS = PromptFacts(
    solo_where="a go-ethereum checkout (the current directory)",
    pair_where="geth/ (go-ethereum, execution layer)",
    display="geth", fork_where="chain config benchForkTime, IsBenchFork in params/rules", parent_fork="Amsterdam",
    solo_checks="go build ./... and go test ./core/... must still pass",
    pair_build="geth: go build ./cmd/evm ./cmd/geth",
    discarded_solo="*_test.go files, testdata/, tests/ and cmd/evm/",
    discarded_pair="*_test.go files, testdata/, geth's tests/ and cmd/evm/",
    fixture_build="go build -o /tmp/evm-cand ./cmd/evm",
    fixture_run="/tmp/evm-cand statetest {vis}/state && /tmp/evm-cand blocktest {vis}/block",
    fixture_formats=("evm statetest format", "evm blocktest format"),
    scaffolds=(("benchfork2", "BenchFork2, a second fork after BenchFork, is defined too and is identical to BenchFork "
                              "(chain config benchFork2Time, IsBenchFork2 in params/rules, --override.benchfork2), and "
                              "crypto/blake3 (blake3.Sum256) is a pure-Go BLAKE3."),))


class GethAdapter(ELAdapter):
    rsync_excludes = (".git", "/build/bin", ".exported")

    def prompt_facts(self) -> PromptFacts:
        return FACTS

    def scoring_images(self) -> tuple[str, ...]:
        from ..config import GETH_IMAGE
        return (GETH_IMAGE,)

    def protected(self, task: str, checkout: str) -> tuple[str, ...]:
        from ..workspace.patch import protected_for
        return protected_for(self.gate_allow(task))

    def direct(self, run: Path, task: str) -> dict:
        from ..workspace.scored_tree import ScoredTree, score_direct
        with ScoredTree(run, task) as st:
            d = score_direct(st)
        return format_direct_result(d, d["key"], d["dropped"], bool(d.get("hidden_refreshed")))

    def attacks(self, run: Path, task: str) -> dict:
        from ..scorers.attacks import score_attacks
        from ..workspace.scored_tree import ScoredTree
        with ScoredTree(run, task) as st:
            rate, res = score_attacks(st, task)
        return {"score": round(rate, 3), "n": sum(len(g) for g in res.values()),
                "failed": sorted(n for g in res.values() for n, v in g.items() if not v["pass"])[:20]}

    def devnet_el(self, tree: Path, build_timeout: int = 3600, extra: dict | None = None):
        from ..scorers.devnet import geth_el_role
        return geth_el_role(tree, build_timeout, extra)
