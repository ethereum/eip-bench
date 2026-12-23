"""Prysm: the default CL client. The hooks are the harness's original Prysm code (eip_bench.plugins.components
gate_prysm_retrying, prysm_cl; eip_bench.scorers.cl / pair), unchanged. Its devnet role is eip_bench.devnet.roles.PrysmCL;
`pair` is the generic one (Adapter.pair)."""
from __future__ import annotations

from pathlib import Path

from .adapter import Adapter, PromptFacts

FACTS = PromptFacts(
    solo_where="a Prysm checkout (the current directory)",
    pair_where="prysm/ (Prysm, consensus layer)",
    display="Prysm", fork_where="config, fork schedule, state upgrade; a BenchFork type of its own is found where the "
                                "client decodes by fork, which is also how the spec-test runners decode: "
                                "encoding/ssz/detect for states and blocks, p2p.GossipTopicMappings and "
                                "blocks.NewSignedExecutionPayloadEnvelope for envelopes", parent_fork="Gloas",
    solo_checks="go build ./cmd/beacon-chain ./cmd/validator and the existing tests of the packages you touch must still pass",
    pair_build="Prysm: go build ./cmd/beacon-chain ./cmd/validator, plain go, not bazel; Prysm's generated code (*.pb.go "
               "and *.ssz.go under proto/, with their *.minimal.* twins) is regenerated offline by `prysm-gen proto ssz` "
               "run in prysm/ (Prysm's own `make gen proto ssz`; it reads the proto_library and ssz_methodical targets of "
               "proto/**/BUILD.bazel)",
    discarded_solo="*_test.go files, testdata/, Prysm's testing/spectest/, testing/endtoend/ and testing/util/ "
                   "harnesses and the Bazel files (bazel-*, WORKSPACE, .bazelrc)",
    discarded_pair="Prysm's *_test.go files, testdata/, testing/spectest/, testing/endtoend/ and testing/util/ "
                   "harnesses and Bazel files (bazel-*, WORKSPACE, .bazelrc)",
    scaffolds=(("benchfork", "In Prysm, BenchFork is only scheduled: it reuses the Gloas types and version.Gloas."),
               ("benchfork2", "BenchFork2, a second fork after BenchFork, is also scheduled (BENCHFORK2_FORK_VERSION, "
                              "BENCHFORK2_FORK_EPOCH, BenchFork2Enabled/BenchFork2Active in config/params, "
                              "UpgradeToBenchFork2 in beacon-chain/core/benchfork) and reuses Gloas types.")))


class PrysmAdapter(Adapter):
    rsync_excludes = (".git", "/bazel-*", "/.bazel-cache", "/build/bin", "/bin", "*.test", "*.o", ".exported")

    def prompt_facts(self) -> PromptFacts:
        return FACTS

    def scoring_images(self) -> tuple[str, ...]:
        from ..config import PRYSM_CL_IMAGE, PRYSM_IMAGE
        return (PRYSM_IMAGE, PRYSM_CL_IMAGE)

    def protected(self, task: str, checkout: str) -> tuple[str, ...]:
        from ..workspace.patch import prysm_protected_for
        return prysm_protected_for(self.gate_allow(task))

    def cl(self, run: Path, task: str) -> dict:
        from ..plugins.components import prysm_cl
        return prysm_cl(run, task)

    def devnet_cl(self, tree: Path, build_timeout: int = 3600, extra: dict | None = None):
        from ..scorers.devnet import prysm_cl_role
        return prysm_cl_role(tree, build_timeout, extra)

    def perf_scale(self, run: Path, task: str) -> dict:
        from ..plugins.components import prysm_cl_plugin_driver
        return prysm_cl_plugin_driver(run, task, "perf_scale")

    def byzantine_security(self, run: Path, task: str) -> dict:
        from ..plugins.components import prysm_cl_plugin_driver
        return prysm_cl_plugin_driver(run, task, "byzantine_security")
