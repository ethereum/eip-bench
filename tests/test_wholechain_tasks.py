"""Tasks whose hidden CL vectors are whole-chain only (task.yaml `cl_vectors_dir`): no task scaffold in the agent's
Prysm base, the shared whole-chain spec-test runners instead, vectors read from their own work-dir directory, and
runnable on every CL client (no <client>-base.patch needed). Offline."""
import json
import re

from eip_bench import clients as C
from eip_bench.config import WORK, all_tasks, task_config, task_data, task_dir
from eip_bench.scorers.cl_spectest import RUNNERS
from eip_bench.workspace.base_trees import task_base_specs

# the whole-chain handler dirs the client runners load (kit cl_vectors_wholechain.py keeps the same lists)
STANDARD = {"sanity/blocks", "sanity/slots", "fork/fork", "finality/finality", "random/random", "transition/core"}
FORK_CHOICE_HANDLERS = {"deposit_with_reorg", "ex_ante", "filter_node_tree_variants", "get_head",
                        "get_parent_payload_status", "get_proposer_head", "on_attestation", "on_block",
                        "on_execution_payload_envelope", "on_merge_block", "on_payload_attestation_message",
                        "payload_data_availability", "payload_timeliness", "reorg", "should_apply_proposer_boost",
                        "withholding"}

WHOLECHAIN = [t for t in all_tasks() if task_config(t).get("cl_vectors_dir")]


def test_some_tasks_are_wholechain():
    assert len(WHOLECHAIN) >= 3


def test_vectors_dir_follows_task_yaml():
    for t in WHOLECHAIN:
        assert task_data(t, "cl-vectors") == WORK / task_config(t)["cl_vectors_dir"] / t
        assert task_data(t, "fixtures") == WORK / "fixtures" / t          # only the CL vectors move
    assert task_data("slashing-quotient-correlation", "cl-vectors") == WORK / "cl-vectors" / "slashing-quotient-correlation"


def test_no_task_scaffold_and_shared_runners():
    prysm = C.get("prysm")
    assert "spectest-wholechain" in prysm.shared_patches
    for t in WHOLECHAIN:
        pl = task_base_specs(t)["prysm"]["patches"]
        assert pl == ["benchfork", "spectest-runners", "spectest-wholechain"], (t, pl)
        d = task_dir(t)
        assert not (d / "prysm-base.patch").exists() and not (d / "verifiers" / "cl_overlay.patch").exists(), t
        for client in ("lighthouse",):                              # nothing client-specific left to port
            assert C.task_unsupported(t, C.select(cl_client=client)) is None, (t, client)


# the one non-runner piece: the fork-aware envelope constructor the fork_choice runner wraps decoded envelopes with
# (the envelope counterpart of blocks.NewSignedBeaconBlock; Gloas envelopes only in the agent's checkout)
ENVELOPE_HOOK = {"consensus-types/blocks/execution_payload_envelope_versions.go", "consensus-types/blocks/BUILD.bazel"}


def test_wholechain_patch_is_runner_code_only():
    p = C.get("prysm").repo.patch_files[0].with_name("spectest-wholechain.patch")
    paths = re.findall(r"^diff --git a/(\S+) b/", p.read_text(), re.M)
    assert paths and all(x.startswith("testing/spectest/") or x in ENVELOPE_HOOK for x in paths)
    hook = p.read_text().split("diff --git a/consensus-types/blocks/execution_payload_envelope_versions.go", 1)[1]
    hook = hook.split("\ndiff --git", 1)[0]
    assert "case *ethpb.SignedExecutionPayloadEnvelope:" in hook and hook.count("case *ethpb.") == 1


def test_wholechain_patch_folds_forkchoice_epoch():
    """fork_choice reads the BenchFork fork epoch from meta.yaml (the former spectest-forkchoice-epoch.patch): a task
    lists exactly [benchfork, spectest-runners, spectest-wholechain]."""
    p = C.get("prysm").repo.patch_files[0].with_name("spectest-wholechain.patch").read_text()
    assert "func useVectorForkEpoch(" in p and "decodeAnchor(" in p


def test_vector_formats_are_standard_and_wired():
    """Every runner/handler a generated whole-chain vector set holds is a standard whole-chain format with a Prysm runner
    (checked where the vectors exist on this host)."""
    for t in WHOLECHAIN:
        m = task_data(t, "cl-vectors") / "manifest.json"
        if not m.is_file():
            continue
        man = json.loads(m.read_text())
        total_vectors = 0
        for p in man["counts"].values():
            for key, v in p.items():
                runner, handler = key.split("/")
                # a handler dir no client runner loads scores nothing (e.g. sanity/blocks_<x> from a pyspec test module
                # named test_blocks_<x>.py): only the standard dirs
                assert key in STANDARD or (runner == "fork_choice" and handler in FORK_CHOICE_HANDLERS), (t, key)
                assert (runner, handler) in RUNNERS or (runner, None) in RUNNERS, (t, key)
                total_vectors += v
        # no vector left (every old case was a value handed to the EL): the task has no cl component
        assert total_vectors == json.loads((task_dir(t) / "tests.json").read_text()).get("cl", 0), t
