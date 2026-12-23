"""The adapter of a client: one hook per thing the harness does with it.

An adapter author subclasses `Adapter`, points the client's registry entry at it (`adapter_ref="module:Class"`) and
implements the hooks the client supports. Every hook left out raises ClientNotSupported, which the plugin worker turns
into the component's infra result ("<component> is not supported on <client> yet", `not_supported: <client>`): the
attempt is not scored, never scored 0.

Hooks (`run` is a finished run dir, `task` a task name; every hook that runs candidate code uses the GATED tree,
eip_bench.workspace.scored_tree.ScoredTree(run, task, <checkout>), whose base is clients.base_tree and whose protected paths are
`protected()`):

    prompt_facts()                 how the agent prompt names the client, its fork, its builds and its fixture runner
    rsync_excludes, cache_dirs     workspace copy excludes; build caches left out of the agent's diff
    workspace_files()              files the harness writes into the run dir next to the checkouts (no diff has them)
    covers_scaffold(task, patch)   a default-client task scaffold this client does not need (task_unsupported)
    protected(task, checkout)      protected globs (tests, test harnesses, fixture runners), with the
                                   task.yaml exceptions; what the scored tree drops
    direct(run, task)              EL: hidden EEST state + block fixtures (run/hidden) -> {"score", "passed", "total",
                                   "failed", "by_kind", "key", "dropped"}
    hive(run, task)                EL: Hive consume (client `Client.hive_client`) -> {"score", "passed", "total", ...}
    resource / fullnode / attacks  EL: the system components (fullnode returns {"fullnode": ..., "rpc": ...})
    cl(run, task)                  CL: hidden consensus-spec vectors -> {"score", "n", "passed", "failed", ...}
    devnet_el(tree, build_timeout, extra)   EL: build the devnet image of the gated tree `tree`, return its
                                   eip_bench.devnet.roles.ELRole (CandidateBuildError: the candidate's outcome)
    devnet_cl(tree, build_timeout, extra)   CL: the same for the CL role (eip_bench.devnet.roles.CLRole)
    pair(run, task, el)            CL: the devnet scenarios on this CL + the EL client `el`; the default runs
                                   el.adapter.devnet_el + self.devnet_cl on the shared devnet (components.pair_devnet)
    preflight()                    environment checks before a run (images, toolchains); a list of problems
    scoring_images()               the Docker images its scoring hooks run in, by tag (each row's provenance records
                                   their ids)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import Client, ClientNotSupported


@dataclass(frozen=True)
class PromptFacts:
    """What the agent prompt says about one client. `fixture_build` / `fixture_run` ({vis}: the visible fixtures dir)
    give the command that runs the visible EL fixtures; None: the prompt only says where they are."""
    solo_where: str           # EL-only task: "You are working in {solo_where}."
    pair_where: str           # CL / cross task: "{pair_where}" in the list of checkouts
    display: str
    fork_where: str           # where BenchFork is defined ("chain config benchForkTime, IsBenchFork in params/rules")
    parent_fork: str          # "Amsterdam" / "Gloas"
    solo_checks: str          # "go build ./... and go test ./core/... must still pass"
    pair_build: str           # "geth: go build ./cmd/evm ./cmd/geth"
    discarded_solo: str       # "*_test.go files, testdata/, tests/ and cmd/evm/"
    discarded_pair: str       # "*_test.go files, testdata/, geth's tests/ and cmd/evm/"
    fixture_build: str | None = None
    fixture_run: str | None = None
    fixture_formats: tuple[str, str] = ("EEST state test format", "EEST blockchain test format")
    # (scaffold, what it gives the checkout): said when the task's base for this client carries that scaffold. For a
    # default client, a shared patch of the task's task.yaml base (geth's benchfork2: a second fork; Prysm's benchfork:
    # BenchFork on the Gloas types). For any other client, a default client's task scaffold (clients.default_scaffolds)
    # that the task's <client>-base.patch stands in for (Nethermind's benchfork2, the same patch in every such task).
    # The same sentence for every task with that base, never a task's own text; none when the default client's base
    # has a task-specific scaffold of its own (a <dir>/*.patch such as prysm-base.patch), which may change what the
    # shared one gives.
    scaffolds: tuple[tuple[str, str], ...] = ()

    def scaffold_facts(self, patches) -> str:
        if any(str(p).endswith(".patch") for p in patches):
            return ""
        return "".join(f" {fact}" for name, fact in self.scaffolds if name in patches)


class Adapter:
    """Base adapter: generic workspace and prompt, every scoring hook unsupported."""

    rsync_excludes: tuple[str, ...] = (".git", ".exported")

    def __init__(self, client: Client):
        self.client = client

    @property
    def cache_dirs(self) -> tuple[str, ...]:
        from ..workspace.patch import CACHE_DIRS
        return CACHE_DIRS

    def unsupported(self, what: str, why: str = "") -> ClientNotSupported:
        return ClientNotSupported(self.client.name, what, why)

    # ---- attempt
    def prompt_facts(self) -> PromptFacts:
        c = self.client
        el = c.layer == "el"
        others = [r.name for r in c.extra]
        where = (f"a {c.display} checkout ({c.checkout}/) with {', '.join(f'{o}/' for o in others)} next to it in the "
                 f"current directory") if others else f"a {c.display} checkout (the current directory)"
        return PromptFacts(
            solo_where=where,
            pair_where=f"{c.checkout}/ ({c.display}, {'execution' if el else 'consensus'} layer"
                       + (f"; with {', '.join(f'{o}/' for o in others)} next to it)" if others else ")"),
            display=c.display, fork_where="the BenchFork scaffold of this client", parent_fork="Amsterdam" if el else "Gloas",
            solo_checks="the client must still build and its existing tests must still pass",
            pair_build=f"{c.display}: its normal build", discarded_solo=f"{c.display}'s test files, test data and test harnesses",
            discarded_pair=f"{c.display}'s test files, test data and test harnesses")

    def workspace_files(self) -> dict[str, str]:
        """Files the harness writes into an attempt's run dir next to this client's checkouts (path relative to the run
        dir -> text): part of no checkout, so of no diff, and never scored (the scoring images carry their own copy).
        Reth: the cargo config that builds its checkouts against alloy/ and reth-core/. Default: none."""
        return {}

    def covers_scaffold(self, task: str, patch: str) -> bool:
        """True when the task-specific scaffold `patch` of the default client (a task.yaml base patch, e.g. Prysm's
        prysm-base.patch) has nothing this client needs, so the task runs on it without a <client>-base.patch
        (clients.task_unsupported). Default: every such scaffold is needed."""
        return False

    # ---- gate and the gated tree
    def gate_allow(self, task: str) -> tuple[str, ...]:
        """The task.yaml exact-path exceptions to this client's protected paths (`gate_allow` for geth, else
        `<client>_gate_allow`): files the gate keeps although they lie under a path it discards. The prompt names them
        (a gate fact, the same wording for every task), so an agent knows that its changes there count."""
        from ..config import task_config
        key = "gate_allow" if self.client.name == "geth" else f"{self.client.name}_gate_allow"
        return tuple(task_config(task).get(key) or ())

    def protected(self, task: str, checkout: str) -> tuple[str, ...]:
        raise self.unsupported("protected paths")

    def check_patch(self, patch: bytes, protected: tuple[str, ...]) -> None:
        """Optional client-specific patch safety check (e.g., forbidden MSBuild hooks). Raise CandidateError."""

    # ---- EL components
    def direct(self, run: Path, task: str) -> dict:
        raise self.unsupported("direct")

    def hive(self, run: Path, task: str) -> dict:
        raise self.unsupported("hive")

    def resource(self, run: Path, task: str) -> dict:
        raise self.unsupported("resource")

    def fullnode(self, run: Path, task: str) -> dict:
        raise self.unsupported("fullnode")

    def attacks(self, run: Path, task: str) -> dict:
        raise self.unsupported("attacks")

    # ---- Large-bucket EL / system plugins (issue #105)
    def diff_fuzz(self, run: Path, task: str) -> dict:
        raise self.unsupported("diff_fuzz")

    def perf_scale(self, run: Path, task: str) -> dict:
        raise self.unsupported("perf_scale")

    def byzantine_security(self, run: Path, task: str) -> dict:
        raise self.unsupported("byzantine_security")

    # ---- CL components
    def cl(self, run: Path, task: str) -> dict:
        raise self.unsupported("cl")

    # ---- the pair devnet (eip_bench.devnet.roles)
    def devnet_el(self, tree: Path, build_timeout: int = 3600, extra: dict | None = None):
        """EL: the devnet ELRole of the gated tree `tree` (its image built; `extra` gets build stats)."""
        raise self.unsupported("pair", f"the devnet has no {self.client.display} EL role (devnet_el)")

    def devnet_cl(self, tree: Path, build_timeout: int = 3600, extra: dict | None = None):
        """CL: the devnet CLRole of the gated tree `tree`."""
        raise self.unsupported("pair", f"the devnet has no {self.client.display} CL role (devnet_cl)")

    def _devnet_dispatch(self, name: str, run: Path, task: str, el: Client, runner_name: str) -> dict:
        if type(self).devnet_cl is Adapter.devnet_cl:
            raise self.unsupported(name, f"the devnet has no {self.client.display} CL role (devnet_cl)")
        if type(el.adapter).devnet_el is Adapter.devnet_el:
            raise ClientNotSupported(el.name, name, f"the devnet has no {el.display} EL role (devnet_el)")
        from ..plugins import components
        return getattr(components, runner_name)(run, task, el, self.client)

    def pair(self, run: Path, task: str, el: Client) -> dict:
        """Devnet scenarios on this CL client + the EL client `el`. An adapter overrides it to pass a `scenarios`
        subset (listing what it skips and why) when the shared devnet raises ClientNotSupported for client-specific
        scenarios (eip_bench.devnet.roles.unsupported_scenarios)."""
        return self._devnet_dispatch("pair", run, task, el, "pair_devnet")

    def multi_node_devnet(self, run: Path, task: str, el: Client) -> dict:
        return self._devnet_dispatch("multi_node_devnet", run, task, el, "multi_node_devnet_run")

    def cross_interop(self, run: Path, task: str, el: Client) -> dict:
        return self._devnet_dispatch("cross_interop", run, task, el, "cross_interop_devnet")

    def multi_fork_lifecycle(self, run: Path, task: str, el: Client) -> dict:
        return self._devnet_dispatch("multi_fork_lifecycle", run, task, el, "multi_fork_lifecycle_run")

    def preflight(self) -> list[str]:
        return []

    def scoring_images(self) -> tuple[str, ...]:
        return ()


def format_direct_result(d: dict, key: str, dropped, refreshed: bool = False) -> dict:
    """Standard report-row dict for an EL `direct` component."""
    return {
        "score": round(d["hidden_pass"] / (d["hidden_total"] or 1), 3),
        "passed": d["hidden_pass"],
        "total": d["hidden_total"],
        "failed": d["failed"],
        "by_kind": d["by_kind"],
        "key": key,
        "dropped": dropped,
        **({"hidden_refreshed": True} if refreshed else {}),
    }


class ELAdapter(Adapter):
    """Shared implementation of the 9 EL scoring hooks for EL client adapters (geth, Nethermind, Reth).

    Subclasses provide small client-specific primitives:
      - `_el_tree(run, task)`: context manager yielding the gated tree/bundle (default `ScoredTree(run, task, checkout)`)
      - `_run_direct(tree, hf_path)`: runs hidden fixtures on `tree` and returns the direct report dict
      - `_hive_args(tree, has_blocks)`: `(src, client_kw)` for `scorers.hive.score_hive`
      - `_fixture_args(tree)`: `(src, evm, image)` for `resource` / `diff_fuzz` / `perf_scale` / `byzantine_security`
      - `_node_args(tree)`: `(src, kwargs)` for `fullnode` / `perf_scale` / `byzantine_security`
      - `_run_attack_pool(tree, task)`: `(pool_results, resource_evm)` for `attacks` (or override `attacks`)
    """

    def _el_tree(self, run: Path, task: str):
        from ..workspace.scored_tree import ScoredTree
        return ScoredTree(run, task, self.client.checkout)

    def _run_direct(self, tree, hf_path: Path) -> dict:
        raise self.unsupported("direct")

    def _hive_args(self, tree, has_blocks: bool) -> tuple[Path | None, dict | None]:
        return tree.path, None

    def _fixture_args(self, tree) -> tuple[object, object, str | None]:
        return tree, None, None

    def _resource_args(self, tree) -> tuple[object, object]:
        src, evm, _ = self._fixture_args(tree)
        return src, evm

    def _node_args(self, tree) -> tuple[Path | None, dict]:
        return tree.path, {}

    def _run_attack_pool(self, tree, task: str) -> tuple[dict, object]:
        raise self.unsupported("attacks")

    def _run_with_node(self, run: Path, task: str, scorer_fn):
        with self._el_tree(run, task) as tree:
            src, kw = self._node_args(tree)
            if src is not None:
                return scorer_fn(src, task, **kw)
        return scorer_fn(None, task, **kw)

    def _run_checks_scorer(self, run: Path, task: str, load_cfg, scorer_fn, node_kind: str) -> dict:
        from ..plugins.components import format_checks_result
        cfg = load_cfg(task)
        need_node = any(c.get("kind") == node_kind for c in cfg.get("checks") or ())
        with self._el_tree(run, task) as tree:
            src, evm, img = self._fixture_args(tree)
            if src is not None:
                return format_checks_result(scorer_fn(src, task))
            kw: dict = {"evm": evm, "client": self.client.name}
            if img is not None:
                kw["image"] = img
            kw["node_image"] = self._node_args(tree)[1].get("image") if need_node else None
        return format_checks_result(scorer_fn(None, task, **kw))

    def direct(self, run: Path, task: str) -> dict:
        from ..workspace.scored_tree import hidden_fixtures
        with hidden_fixtures(run, task) as hf, self._el_tree(run, task) as tree:
            d = self._run_direct(tree, hf.path)
            return format_direct_result(d, tree.key, tree.dropped, bool(hf.refreshed))

    def hive(self, run: Path, task: str) -> dict:
        from ..config import eest_tree, fixtures_dir, hidden_exclude
        from ..hive.runner import use_specs
        from ..scorers.hive import MEMORY_BYTES, group_fields, score_hive
        from ..workspace.fixtures import hive_fixtures, load_entries
        fx, exclude = fixtures_dir(task), hidden_exclude(task)
        use_specs(eest_tree(task))
        entries, _ = load_entries(fx, exclude)
        blocks = [e for e in entries if e.kind == "block"]
        with hive_fixtures(fx, exclude) as hfx, self._el_tree(run, task) as tree:
            src, client_kw = self._hive_args(tree, bool(blocks))
            kw = {"client_kw": client_kw} if client_kw is not None else {}
            res = score_hive(src, hfx, blocks, task=task, memory_bytes=MEMORY_BYTES, test_timeout=90, **kw)
        return {
            "score": res.score, "passed": sum(res.per_fixture.values()), "total": len(res.per_fixture),
            "seconds": round(res.seconds), "error": res.extra.get("error"), "skipped": res.extra.get("skipped"),
            "failures": {k: {t: str(v)[:400] for t, v in list(fs.items())[:20]}
                         for k, fs in res.extra.items() if k.endswith("_failures") and fs},
            **({"build_error": res.extra["build_error"]} if res.extra.get("build_error") else {}),
            **group_fields(res.per_group, res.extra.get("skipped")),
        }

    def resource(self, run: Path, task: str) -> dict:
        from ..config import task_data
        from ..errors import HarnessError
        from ..scorers.resource import score_resource
        fx = task_data(task, "fixtures-resource")
        files = [f for k in ("state_tests", "blockchain_tests") for f in sorted((fx / k).rglob("*.json"))] if fx.is_dir() else []
        if not files:
            raise HarnessError(f"no resource fixtures in {fx}")
        with self._el_tree(run, task) as tree:
            src, evm = self._resource_args(tree)
            if src is not None:
                r = score_resource(src, files)
            else:
                r = None
        if r is None:
            r = score_resource(None, files, evm=evm)
        bad = {n: o for n, o in r.per_fixture.items() if o != "pass"}
        return {"score": round(r.score, 3), "n": len(r.per_fixture), "budget_s": r.budget_s,
                "counts": r.extra.get("counts"), "failed": dict(sorted(bad.items())[:20])}

    def attacks(self, run: Path, task: str) -> dict:
        from ..scorers.attacks import pool_files
        from ..scorers.resource import score_resource
        with self._el_tree(run, task) as tree:
            res, evm = self._run_attack_pool(tree, task)
        files = [f for _, _, f in pool_files(task)]
        cap = score_resource(None, files, evm=evm).passed if files else {}
        for g in res.values():
            for n, v in g.items():
                if not cap.get(n, False) and v["pass"]:
                    v.update({"pass": False, "error": "resource caps (oom/timeout/crash under 1 GiB)"})
        flat = [v["pass"] for g in res.values() for v in g.values()]
        return {"score": round(sum(flat) / len(flat), 3) if flat else 1.0, "n": len(flat),
                "failed": sorted(n for g in res.values() for n, v in g.items() if not v["pass"])[:20]}

    def fullnode(self, run: Path, task: str) -> dict:
        from ..plugins.components import fullnode_parts
        from ..scorers.fullnode import score_fullnode
        return fullnode_parts(self._run_with_node(run, task, score_fullnode), task)

    def diff_fuzz(self, run: Path, task: str) -> dict:
        from ..plugins.components import format_diff_fuzz
        from ..scorers.diff_fuzz import score_diff_fuzz
        with self._el_tree(run, task) as tree:
            src, evm, img = self._fixture_args(tree)
            if src is not None:
                return format_diff_fuzz(score_diff_fuzz(src, task))
        kw = {"evm": evm, **({"image": img} if img is not None else {})}
        return format_diff_fuzz(score_diff_fuzz(None, task, **kw))

    def perf_scale(self, run: Path, task: str) -> dict:
        from ..scorers.perf_scale import load_config, score_perf_scale
        return self._run_checks_scorer(run, task, load_config, score_perf_scale, "race_node")

    def byzantine_security(self, run: Path, task: str) -> dict:
        from ..scorers.byzantine_security import load_config, score_byzantine_security
        return self._run_checks_scorer(run, task, load_config, score_byzantine_security, "conservation")
