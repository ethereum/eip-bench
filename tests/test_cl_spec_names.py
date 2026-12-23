"""eip_bench.scorers.cl_spec_names: the hidden Prysm spec-test runners' Go names resolved to the candidate's own declarations
by consensus-spec name, so an agent that follows only the client-neutral spec is scored like one told the names. Offline:
tiny synthetic trees."""
from pathlib import Path

from eip_bench.scorers import cl_spec_names as N

MOD = "github.com/OffchainLabs/prysm/v7"
RUNNER = f'''package operations

import (
\t"context"

\t"{MOD}/beacon-chain/core/requests"
\tenginev1 "{MOD}/proto/engine/v1"
\tethpb "{MOD}/proto/prysm/v1alpha1"
\t"{MOD}/testing/spectest/utils"
)

func run(ctx context.Context, s any) error {{
\t_ = &ethpb.SignedBeaconBlockBenchFork{{Block: &ethpb.BeaconBlockBenchFork{{}}}}
\t_ = &enginev1.RotationRequest{{}}
\t_ = utils.Helper
\treturn requests.ProcessRotationRequests(ctx, s, []*enginev1.RotationRequest{{}})
}}
'''


def _tree(root: Path, files: dict[str, str]) -> Path:
    (root / "go.mod").parent.mkdir(parents=True, exist_ok=True)
    (root / "go.mod").write_text(f"module {MOD}\n\ngo 1.26\n")
    for rel, src in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(src)
    return root


def _overlay(root: Path) -> Path:
    return _tree(root, {"testing/spectest/shared/benchfork/operations/operations.go": RUNNER,
                        "testing/spectest/utils/utils.go": "package utils\n\nvar Helper = 1\n"})


def test_names_the_tree_declares_add_nothing(tmp_path):
    tree = _tree(tmp_path / "t", {
        "proto/prysm/v1alpha1/benchfork.pb.go": "package eth\n\ntype SignedBeaconBlockBenchFork struct{}\n"
                                                 "type BeaconBlockBenchFork struct{}\n",
        "proto/engine/v1/benchfork.pb.go": "package enginev1\n\ntype RotationRequest struct{}\n",
        "beacon-chain/core/requests/rotations.go": "package requests\n\nfunc ProcessRotationRequests() error { return nil }\n"})
    files, rep = N.resolve(tree, _overlay(tmp_path / "o"))
    assert files == {} and rep == {"aliased": {}, "unresolved": {}}


def test_other_spellings_of_the_spec_names_get_aliases(tmp_path):
    tree = _tree(tmp_path / "t", {
        "proto/prysm/v1alpha1/benchfork.pb.go": "package eth\n\ntype (\n\tBenchforkSignedBeaconBlock struct{}\n"
                                                 "\tBeaconBlock_BenchFork struct{}\n)\n",
        "proto/prysm/v1alpha1/gloas.pb.go": "package eth\n\ntype SignedBeaconBlockGloas struct{}\n",
        "proto/engine/v1/benchfork.pb.go": "package enginev1\n\ntype RotationRequestBenchFork struct{}\n",
        "beacon-chain/core/requests/rotations.go": "package requests\n\n"
                                                   "func ProcessBenchForkRotationRequests() error { return nil }\n",
        "beacon-chain/core/requests/rotations_test.go": "package requests\n\nfunc ProcessRotationRequests() {}\n"})
    files, rep = N.resolve(tree, _overlay(tmp_path / "o"))
    assert rep["unresolved"] == {}
    assert rep["aliased"] == {"proto/prysm/v1alpha1.SignedBeaconBlockBenchFork": "BenchforkSignedBeaconBlock",
                              "proto/prysm/v1alpha1.BeaconBlockBenchFork": "BeaconBlock_BenchFork",
                              "proto/engine/v1.RotationRequest": "RotationRequestBenchFork",
                              "beacon-chain/core/requests.ProcessRotationRequests": "ProcessBenchForkRotationRequests"}
    eth = files[f"proto/prysm/v1alpha1/{N.GEN_FILE}"]
    assert eth.startswith("// Code generated") and "\npackage eth\n" in eth
    assert "type SignedBeaconBlockBenchFork = BenchforkSignedBeaconBlock" in eth
    assert "type BeaconBlockBenchFork = BeaconBlock_BenchFork" in eth
    assert "type RotationRequest = RotationRequestBenchFork" in files[f"proto/engine/v1/{N.GEN_FILE}"]
    req = files[f"beacon-chain/core/requests/{N.GEN_FILE}"]
    assert "package requests" in req and "var ProcessRotationRequests = ProcessBenchForkRotationRequests" in req
    assert not any(f.startswith("testing/") for f in files)      # the overlay's own packages are never touched


def test_a_fork_type_never_resolves_to_the_parent_fork(tmp_path):
    """BeaconBlockBenchFork must be the candidate's BenchFork type: the Gloas one, or two candidates, stay unresolved."""
    tree = _tree(tmp_path / "t", {
        "proto/prysm/v1alpha1/gloas.pb.go": "package eth\n\ntype SignedBeaconBlockGloas struct{}\n"
                                            "type BeaconBlockBenchfork struct{}\ntype BENCHFORKBeaconBlock struct{}\n",
        "proto/engine/v1/engine.pb.go": "package enginev1\n\ntype RotationRequest struct{}\n",
        "beacon-chain/core/requests/r.go": "package requests\n\nfunc ProcessRotationRequests() error { return nil }\n"})
    files, rep = N.resolve(tree, _overlay(tmp_path / "o"))
    assert rep["unresolved"] == {
        "proto/prysm/v1alpha1.BeaconBlockBenchFork": "ambiguous: BENCHFORKBeaconBlock, BeaconBlockBenchfork",
        "proto/prysm/v1alpha1.SignedBeaconBlockBenchFork": "no declaration of that consensus-spec name"}
    assert files == {}


def test_no_overlay_no_names(tmp_path):
    assert N.resolve(_tree(tmp_path / "t", {}), None) == ({}, {"aliased": {}, "unresolved": {}})
    assert N.spec_key("ProcessRotationRequests") == N.spec_key("process_rotation_request") == ("processrotationrequest", False)
    assert N.spec_key("ExecutionRequestsBenchFork") == N.spec_key("BenchForkExecutionRequests") == ("executionrequest", True)


def _requests_pkg() -> dict[str, str]:
    """The base tree's beacon-chain/core/requests: the package the runners call ProcessRotationRequests in."""
    return {"beacon-chain/core/requests/deposits.go": "package requests\n\nfunc ProcessDepositRequests() error { return nil }\n",
            "proto/prysm/v1alpha1/benchfork.pb.go": "package eth\n\ntype SignedBeaconBlockBenchFork struct{}\n"
                                                     "type BeaconBlockBenchFork struct{}\n",
            "proto/engine/v1/benchfork.pb.go": "package enginev1\n\ntype RotationRequest struct{}\n"}


def test_a_function_of_another_package_is_called_there(tmp_path):
    """The spec does not say which Go package processes the rotations: a tree that declares the function in
    beacon-chain/core/gloas (where the parent payload's requests are processed) has the runners' call moved there,
    their now unused requests import blanked. Nothing is generated in the requests package (no import cycle)."""
    tree = _tree(tmp_path / "t", {**_requests_pkg(),
        "beacon-chain/core/gloas/rotation.go": "package gloas\n\nfunc ProcessRotationRequests() error { return nil }\n"
                                               "func ProcessRotationRequest() error { return nil }\n"})
    files, rep = N.resolve(tree, _overlay(tmp_path / "o"))
    assert rep == {"aliased": {"beacon-chain/core/requests.ProcessRotationRequests":
                               "beacon-chain/core/gloas.ProcessRotationRequests"}, "unresolved": {}}
    src = files["testing/spectest/shared/benchfork/operations/operations.go"]
    assert set(files) == {"testing/spectest/shared/benchfork/operations/operations.go"}
    assert f'\teipbench_gloas "{MOD}/beacon-chain/core/gloas"\n' in src
    assert f'\t_ "{MOD}/beacon-chain/core/requests"\n' in src
    assert "return eipbench_gloas.ProcessRotationRequests(ctx, s, []*enginev1.RotationRequest{})" in src
    assert "requests." not in src and "_ = utils.Helper" in src


def test_a_wrapper_gives_way_to_the_package_it_wraps(tmp_path):
    """Two packages declare it and one imports the other (a wrapper delegating to the implementation): the imported
    one. Two unrelated packages: ambiguous, the runner left as it is."""
    wrapper = (f'package benchfork\n\nimport "{MOD}/beacon-chain/core/gloas"\n\n'
               "func ProcessRotationRequests() error { return gloas.ProcessRotationRequests() }\n")
    impl = "package gloas\n\nfunc ProcessRotationRequests() error { return nil }\n"
    tree = _tree(tmp_path / "t", {**_requests_pkg(), "beacon-chain/core/benchfork/rotation.go": wrapper,
                                  "beacon-chain/core/gloas/rotation.go": impl})
    _, rep = N.resolve(tree, _overlay(tmp_path / "o"))
    assert rep["aliased"] == {"beacon-chain/core/requests.ProcessRotationRequests":
                              "beacon-chain/core/gloas.ProcessRotationRequests"}
    tree2 = _tree(tmp_path / "t2", {**_requests_pkg(), "beacon-chain/core/gloas/rotation.go": impl,
                                    "beacon-chain/core/electra/rotation.go": impl.replace("gloas", "electra")})
    files, rep = N.resolve(tree2, _overlay(tmp_path / "o2"))
    assert files == {} and rep["unresolved"] == {"beacon-chain/core/requests.ProcessRotationRequests": (
        "ambiguous: beacon-chain/core/electra.ProcessRotationRequests, beacon-chain/core/gloas.ProcessRotationRequests")}


def test_only_calls_move_to_another_package(tmp_path):
    """A type the runners use (ethpb.BeaconBlockBenchFork) is never looked up elsewhere, and neither is text that only
    looks like a reference: a local variable named like an imported package (`b.Block.Body`, b also the import name
    of beacon-chain/core/blocks)."""
    runner = (f'package operations\n\nimport (\n\tb "{MOD}/beacon-chain/core/blocks"\n\tethpb "{MOD}/proto/prysm/v1alpha1"\n)\n\n'
              "func run() {\n\t_ = b.ProcessBlockHeader\n\t_ = &ethpb.BeaconBlockBenchFork{}\n}\n\n"
              "func attest(b *ethpb.SignedBeaconBlockBenchFork) { b.Block.Body = nil }\n")
    over = _tree(tmp_path / "o", {"testing/spectest/shared/phase0/operations/attestation.go": runner})
    tree = _tree(tmp_path / "t", {
        "beacon-chain/core/blocks/header.go": "package blocks\n\nfunc ProcessBlockHeader() {}\n",
        "proto/prysm/v1alpha1/gloas.pb.go": "package eth\n\ntype SignedBeaconBlockBenchFork struct{ Block any }\n",
        "proto/prysm/v1alpha2/benchfork.pb.go": "package eth2\n\ntype BeaconBlockBenchFork struct{}\n",
        "beacon-chain/state/block.go": "package state\n\nfunc Block() {}\n"})
    files, rep = N.resolve(tree, over)
    assert files == {}
    assert rep["unresolved"] == {"beacon-chain/core/blocks.Block": "no declaration of that consensus-spec name",
                                 "proto/prysm/v1alpha1.BeaconBlockBenchFork": "no declaration of that consensus-spec name"}
