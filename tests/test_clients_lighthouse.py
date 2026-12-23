"""The Lighthouse adapter (eip_bench.clients.lighthouse*), offline: which tasks it runs, its protected paths,
ef_tests output parsing, devnet role, overlay checks, and how the cl component classifies vectors."""
import contextlib
import hashlib
import re
import shutil
from pathlib import Path

import pytest
import yaml
from conftest import SyncStubBox

from eip_bench import clients as C
from eip_bench.clients import lighthouse as LH
from eip_bench.clients import lighthouse_spectest as LC
from eip_bench.scorers.cl_spectest import Vector
from eip_bench.workspace.patch import _is_protected

SPECTEST_ONLY, SCHEMA, PLAIN = "slashing-quotient-correlation", "request-outcome-receipts", "attester-seed-lookback"


def test_registry_entry():
    c = C.get("lighthouse")
    assert type(c.adapter).__name__ == "LighthouseAdapter" and c.agent_image == LH.AGENT_IMAGE
    assert c.repo.commit == LH.PIN and LH.IMAGE.endswith(LH.PIN[:12])
    f = c.adapter.prompt_facts()
    assert f.display == "Lighthouse" and f.parent_fork == "Gloas" and "BenchFork" in f.fork_where
    assert "#[cfg(test)]" in f.discarded_pair and "cargo build --release -p lighthouse" in f.pair_build
    assert "target" in c.adapter.cache_dirs and LH.OVERLAY.is_file()


def test_spectest_only_prysm_scaffolds_are_covered(monkeypatch):
    lh = C.select(cl_client="lighthouse")
    assert C.task_unsupported(PLAIN, lh) is None
    assert C.task_unsupported(SPECTEST_ONLY, lh) is None             # prysm-base.patch: testing/spectest/ only
    assert "prysm-base.patch" in C.task_unsupported(SCHEMA, lh)      # a schema scaffold: needs lighthouse-base.patch
    monkeypatch.setitem(C.CLIENTS, "toy-cl", C.Client("toy-cl", "cl", "Toy-cl", C.Repo("toy-cl", "https://example.invalid/t.git",
                                                                                     "0" * 40), "Toy", "none"))
    assert C.task_unsupported(SPECTEST_ONLY, C.select(cl_client="toy-cl")) is None
    a = C.get("lighthouse").adapter
    assert a.covers_scaffold(SPECTEST_ONLY, "prysm-base.patch") and not a.covers_scaffold(SCHEMA, "prysm-base.patch")
    assert not a.covers_scaffold(SPECTEST_ONLY, "no-such.patch")


@pytest.mark.parametrize("path,prot", [
    ("testing/ef_tests/src/handler.rs", True), ("testing/simulator/src/main.rs", True),
    ("beacon_node/beacon_chain/tests/store_tests.rs", True), ("consensus/fork_choice/tests/tests.rs", True),
    ("consensus/state_processing/src/per_block_processing/tests.rs", True),
    ("validator_client/slashing_protection/src/block_tests.rs", True),
    ("consensus/state_processing/src/per_block_processing.rs", False), ("consensus/types/src/fork/fork_name.rs", False),
    ("Cargo.toml", False), ("beacon_node/beacon_chain/src/test_utils.rs", False),
])
def test_protected_paths(path, prot):
    p = C.get("lighthouse").adapter.protected(SPECTEST_ONLY, "lighthouse")
    assert _is_protected(path, p) is prot


EF_OUT = """running 2 tests
EF-CASE PASS /lighthouse/testing/ef_tests/consensus-spec-tests/tests/minimal/benchfork/operations/attestation/pyspec_tests/a
EF-CASE FAIL /lighthouse/testing/ef_tests/consensus-spec-tests/tests/minimal/benchfork/operations/attestation/pyspec_tests/b
EF-CASE SKIP /lighthouse/testing/ef_tests/consensus-spec-tests/tests/minimal/benchfork/sanity/blocks/pyspec_tests/c
EF-CASE PASS /lighthouse/testing/ef_tests/consensus-spec-tests/tests/minimal/benchfork/operations/attestation/pyspec_tests/b
test ssz_static::x ... EF-CASE PASS /lighthouse/testing/ef_tests/consensus-spec-tests/tests/minimal/benchfork/ssz_static/T/ssz_one/case_8
okEF-CASE FAIL /lighthouse/testing/ef_tests/consensus-spec-tests/tests/minimal/benchfork/ssz_static/T/ssz_one/case_9
"""


def test_parse_cases_takes_the_worst_verdict():
    got = LC.parse_cases(EF_OUT)
    p = "minimal/benchfork/"
    assert got == {p + "operations/attestation/pyspec_tests/a": "PASS", p + "operations/attestation/pyspec_tests/b": "FAIL",
                   p + "sanity/blocks/pyspec_tests/c": "SKIP", p + "ssz_static/T/ssz_one/case_8": "PASS",
                   p + "ssz_static/T/ssz_one/case_9": "FAIL"}


def _vec(runner, handler, case="c", suite="pyspec_tests"):
    return Vector("minimal", runner, handler, suite, case)


def test_wired_sets():
    assert LC.lh_wired(_vec("operations", "attestation")) and LC.lh_wired(_vec("fork_choice", "gf_x10_anything"))
    assert LC.lh_wired(_vec("rewards", "curve")) and LC.lh_wired(_vec("ssz_static", "BeaconState", suite="ssz_random"))
    assert not LC.lh_wired(_vec("operations", "rotation_request"))
    assert not LC.lh_wired(_vec("ssz_static", "RotationRequest", suite="ssz_random"))
    assert not LC.lh_wired(_vec("finality_oracle", "finalized_root"))


def _tree(root: Path, ids: list[str]) -> Path:
    for i in ids:
        (root / i).mkdir(parents=True)
        (root / i / "meta.yaml").write_text("{}")
    return root


def _lh_container(sh_fn):
    def _mk(*a, **k):
        b = SyncStubBox(sh_fn=lambda _b, script, timeout: sh_fn(script, timeout))
        b.env = k.get("env", "")
        return b
    return _mk


def test_cl_classifies_vectors(tmp_path, monkeypatch):
    p = "minimal/benchfork/"
    ids = [p + "operations/attestation/pyspec_tests/a", p + "operations/attestation/pyspec_tests/b",
           p + "sanity/blocks/pyspec_tests/c", p + "operations/rotation_request/pyspec_tests/r",
           p + "networking/gossip_beacon_block/pyspec_tests/g", p + "sanity/slots/pyspec_tests/s"]
    vec = _tree(tmp_path / "v", ids)
    seen = []

    def run_vectors(box, binary, vids, timeout, filt=""):
        seen.append(sorted(vids))
        return {p + "operations/attestation/pyspec_tests/a": "PASS", p + "operations/attestation/pyspec_tests/b": "FAIL",
                p + "sanity/blocks/pyspec_tests/c": "SKIP"}, {"crashes": 0}
    monkeypatch.setattr(LC, "Container", _lh_container(
        lambda script, timeout: (0, "Executable tests/tests.rs (/target/release/deps/tests-0123)") if "--no-run" in script else (0, "")))
    monkeypatch.setattr(LC, "run_vectors", run_vectors)
    r = LC.score_lighthouse_cl(tmp_path / "tree", vec, "img")
    assert r.unwired == {"networking/gossip_beacon_block": 1}
    assert r.not_supported == [p + "operations/rotation_request/pyspec_tests/r"]
    assert r.skipped == [p + "sanity/blocks/pyspec_tests/c"]
    assert r.per_vector == {p + "operations/attestation/pyspec_tests/a": True, p + "operations/attestation/pyspec_tests/b": False,
                            p + "sanity/slots/pyspec_tests/s": False}
    assert r.extra["no_verdict"] == [p + "sanity/slots/pyspec_tests/s"] and round(r.score, 3) == 0.333
    assert seen == [sorted([p + "operations/attestation/pyspec_tests/a", p + "operations/attestation/pyspec_tests/b",
                            p + "sanity/blocks/pyspec_tests/c", p + "sanity/slots/pyspec_tests/s"])]


def test_cl_build_failure_fails_the_preset(tmp_path, monkeypatch):
    vec = _tree(tmp_path / "v", ["minimal/benchfork/operations/attestation/pyspec_tests/a"])
    monkeypatch.setattr(LC, "Container", _lh_container(
        lambda script, timeout: (101, "error: could not compile `types`") if "--no-run" in script else (0, "")))
    r = LC.score_lighthouse_cl(tmp_path / "tree", vec, "img")
    assert r.per_vector == {"minimal/benchfork/operations/attestation/pyspec_tests/a": False}
    assert "could not compile" in r.extra["build_errors"]["minimal"]


def test_cl_oom_build_is_infra(tmp_path, monkeypatch):
    from eip_bench.errors import HarnessError
    vec = _tree(tmp_path / "v", ["minimal/benchfork/operations/attestation/pyspec_tests/a"])
    monkeypatch.setattr(LC, "Container", _lh_container(
        lambda script, timeout: (137, "process didn't exit successfully (signal: 9, SIGKILL: kill)") if "--no-run" in script else (0, "")))
    with pytest.raises(HarnessError, match="was cut.*process killed"):
        LC.score_lighthouse_cl(tmp_path / "tree", vec, "img")


def test_run_vectors_isolates_after_a_crash(monkeypatch):
    p = "minimal/benchfork/operations/attestation/pyspec_tests/"
    vids = [p + "a", p + "b", p + "c"]
    calls = []

    def run_binary(box, binary, link_to, threads, timeout, filt=""):
        calls.append(link_to)
        if link_to == "/vectors":
            return 134, f"EF-CASE PASS /x/consensus-spec-tests/tests/{p}a\n"
        if link_to == "/work/iso1":
            return 134, ""
        if link_to == "/work/iso2":
            return 101, f"EF-CASE FAIL /x/consensus-spec-tests/tests/{p}b\n"
        return 137, ""
    monkeypatch.setattr(LC, "_run_binary", run_binary)
    monkeypatch.setattr(LC, "_iso_tree", lambda box, vs, n: f"/work/iso{n}")
    verdicts, info = LC.run_vectors(None, "bin", vids, 900)
    assert verdicts == {p + "a": "PASS", p + "b": "FAIL", p + "c": "FAIL"}
    assert calls == ["/vectors", "/work/iso1", "/work/iso2", "/work/iso3"] and info["isolated"] == 2


def test_lighthouse_role(tmp_path):
    from eip_bench.devnet.roles import CAP_PAUSE_VALIDATORS, CAP_VALIDATOR_GAS_LIMIT, LighthouseCL, role_from_spec
    r = LighthouseCL("img", gas_limit=36000000)
    assert role_from_spec(r.spec()).options == {"gas_limit": 36000000} and r.client == "lighthouse"
    assert {CAP_PAUSE_VALIDATORS, CAP_VALIDATOR_GAS_LIMIT} <= r.capabilities

    class D:
        w = tmp_path
        def name(self, role): return f"eipbench-pair-x-{role}"
        def write_keystores(self, dest, pw):
            dest.mkdir()
            out = []
            for i in range(2):
                (dest / f"keystore-{i}.json").write_text('{"pubkey": "%02x"}' % i)
                out.append(dest / f"keystore-{i}.json")
            return out
    (tmp_path / "config.yaml").write_text("PRESET_BASE: minimal\n")
    (tmp_path / "genesis.ssz").write_bytes(b"\0")
    r.prepare(D())
    assert sorted(p.name for p in (tmp_path / "lh").iterdir()) == ["config.yaml", "deposit_contract_block.txt", "genesis.ssz"]
    defs = (tmp_path / "lhvc" / "validator_definitions.yml").read_text()
    assert 'voting_public_key: "0x01"' in defs and "voting_keystore_path: /tmp/vc/keystore-1.json" in defs
    bn = r.beacon_args("http://e:8551", [])
    assert bn[:2] == ["--testnet-dir", "/w/lh"] and "bn" in bn and "--supernode" in bn and "http://e:8551" in bn
    vc = r.validator_cmd(D())[1]
    assert "http://eipbench-pair-x-beacon:3500" in vc and vc.startswith("cp -r /w/lhvc")
    entries = yaml.safe_load(defs)
    assert [e["gas_limit"] for e in entries] == [36000000, 36000000]
    assert "--gas-limit" not in vc and "--builder-proposals" not in vc
    shutil.rmtree(tmp_path / "lh")
    shutil.rmtree(tmp_path / "lhvc")
    LighthouseCL("img").prepare(D())
    assert all("gas_limit" not in e for e in yaml.safe_load((tmp_path / "lhvc" / "validator_definitions.yml").read_text()))


def test_pair_runs_the_scenarios_the_roles_support(tmp_path, monkeypatch):
    from eip_bench.devnet import scenarios as S
    from eip_bench.plugins import components
    from eip_bench.scorers import devnet as SP
    a = C.get("lighthouse").adapter

    class Sc:
        def __init__(self, name, requires=()):
            self.name, self.requires = name, requires
    monkeypatch.setattr(SP, "pair_cases", lambda task: (["a", "b", "c"], None))
    monkeypatch.setattr(S, "load_task", lambda task: None)
    monkeypatch.setattr(S, "SCENARIOS", {"a": Sc("a"), "b": Sc("b", ("cl:prysm",)), "c": Sc("c", ("pause_validators",))})
    seen = []
    monkeypatch.setattr(components, "pair_devnet", lambda run, task, el, cl, scenarios=None: seen.append(scenarios) or
                        {"score": 1.0, "n": len(scenarios or [])})
    r = a.pair(tmp_path, PLAIN, C.get("geth"))
    assert seen == [["a", "c"]] and r["not_supported"] == {"b": "lighthouse: needs cl:prysm"}
    monkeypatch.setattr(S, "SCENARIOS", {n: Sc(n, ("cl:prysm",)) for n in "abc"})
    with pytest.raises(C.ClientNotSupported, match="every scenario is client-specific"):
        a.pair(tmp_path, PLAIN, C.get("geth"))


def test_ssz_static_runs_in_the_fake_crypto_build():
    vs = [_vec("ssz_static", "BeaconState", suite="ssz_random"), _vec("operations", "attestation")]
    got = LC._builds(vs)
    assert set(got) == {("minimal", "fake"), ("minimal", "real")}
    assert [v.runner for v in got[("minimal", "fake")]] == ["ssz_static"]


# ------------------------------------------------------------------ the runner overlay reads vectors as Prysm's do

def _overlay_sections() -> dict[str, str]:
    """{path: its diff section} of the ef_tests runner overlay."""
    text = LH.OVERLAY.read_text()
    parts = re.split(r"(?m)^(?=diff --git )", text)[1:]
    return {re.match(r"diff --git a/(\S+) ", p).group(1): p for p in parts}


def test_overlay_touches_only_the_ef_tests_runner():
    assert all(p.startswith("testing/ef_tests/") for p in _overlay_sections())


def test_overlay_applies_to_the_lighthouse_base(tmp_path):
    from eip_bench.config import CACHE
    from eip_bench.workspace.scored_tree import apply_gated
    repo = C.get("lighthouse").repo
    h = hashlib.sha256()
    for pf in repo.patch_files:
        h.update(pf.name.encode() + b"\0" + pf.read_bytes())
    base = CACHE / "bases" / f"lighthouse-{repo.commit[:12]}+{h.hexdigest()[:12]}"
    if not (base / ".exported").is_file():
        pytest.skip("no exported Lighthouse base tree")
    shutil.copytree(base / "testing/ef_tests", tmp_path / "testing/ef_tests")
    apply_gated(tmp_path, LH.OVERLAY.read_bytes(), ())
    fc = (tmp_path / "testing/ef_tests/src/cases/fork_choice.rs").read_text()
    assert "fn fork_choice_spec<" in fc and "fork_epoch: Option<u64>," in fc
    ep = (tmp_path / "testing/ef_tests/src/cases/epoch_processing.rs").read_text()
    assert "build_all_committee_caches(spec).unwrap()" not in ep
    cache = (base / "consensus/state_processing/src/epoch_cache.rs").read_text()
    assert "spec.max_effective_balance_for_fork(spec.fork_name_at_epoch(epoch));" in cache
    assert "EffectiveBalanceOutOfBounds" in (base / "consensus/types/src/state/epoch_cache.rs").read_text()
    # a signature that is not a valid BLS point fails Lighthouse's SSZ decoding (blst decompresses it) and upstream's
    # decoder names that error InvalidBLSInput: the BLS rejection the overlay's runners take as the rejection
    sig = (base / "crypto/bls/src/generic_signature.rs").read_text()
    assert "Some(Sig::deserialize(bytes)?)" in sig
    assert 'BytesInvalid(message) if message.contains("Blst")' in (base / "testing/ef_tests/src/decode.rs").read_text()
    sb = (tmp_path / "testing/ef_tests/src/cases/sanity_blocks.rs").read_text()
    assert "matches!(e, Error::InvalidBLSInput(_))" in sb
    assert "fn decoding_rejects(" in fc and fc.count("Err(e) if !valid && decoding_rejects(&e) =>") == 2
    assert 'println!("EF-ERR {} {}", path.display()' in (tmp_path / "testing/ef_tests/src/handler.rs").read_text()
    fork = (tmp_path / "testing/ef_tests/src/cases/fork.rs").read_text()
    assert 'let metadata = if std::env::var_os("EF_TESTS_FORKS").is_none() {' in fork   # upstream's read: without it only
    assert "spec.benchfork_fork_epoch = Some(self.pre.current_epoch());" in fork
    # the fork choice checks the overlay adds ask the candidate's own HTTP API server on the case's chain: the base's
    # http_api (a workspace crate) builds its test server in every build (test_utils, not cfg(test)), on loopback (the
    # default listen address; port 0), on the harness's TestRuntime
    checks = re.search(r"pub struct Checks \{(.*?)\n\}", fc, re.S).group(1)
    assert set(re.findall(r"^    (\w+): ", checks, re.M)) == LH_FORK_CHOICE_CHECKS
    api = (base / "beacon_node/http_api/src/lib.rs").read_text()
    assert "\npub mod test_utils;\n" in api and "listen_addr: IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1))," in api
    api_tu = (base / "beacon_node/http_api/src/test_utils.rs").read_text()
    assert ("pub async fn create_api_server<T: BeaconChainTypes>(\n    chain: Arc<BeaconChain<T>>,\n"
            "    test_runtime: &TestRuntime,\n) -> ApiServer<T, impl Future<Output = ()> + use<T>> {") in api_tu
    assert ("    pub ctx: Arc<Context<T>>,\n    pub server: SFut,\n    pub listening_socket: SocketAddr,\n"
            "    pub network_rx: NetworkReceivers<T::EthSpec>,\n") in api_tu
    assert "let port = 0;" in api_tu and "listen_port: port," in api_tu
    assert "    pub runtime: TestRuntime,\n" in (base / "beacon_node/beacon_chain/src/test_utils.rs").read_text()
    assert 'http_api = { path = "beacon_node/http_api" }' in (base / "Cargo.toml").read_text()
    # an attestation step whose target is not in its slot's epoch is indexed by the base's beacon_chain lookup: the
    # shuffling of the attestation's slot's epoch on the target block's chain
    av = (base / "beacon_node/beacon_chain/src/attestation_verification.rs").read_text()
    assert ("pub fn obtain_indexed_attestation_and_committees_per_slot<T: BeaconChainTypes>(\n"
            "    chain: &BeaconChain<T>,\n    attestation: AttestationRef<T::EthSpec>,\n"
            ") -> Result<(IndexedAttestation<T::EthSpec>, CommitteesPerSlot), Error> {") in av
    assert "let attestation_epoch = attestation.data().slot.epoch(T::EthSpec::slots_per_epoch());" in av
    assert "chain.with_committee_cache(target.root, attestation_epoch, |cached_shuffling, _| {" in av
    assert "http_api = { workspace = true }" in (tmp_path / "testing/ef_tests/Cargo.toml").read_text()
    lock = tmp_path / "Cargo.lock"
    shutil.copy(base / "Cargo.lock", lock)
    LH.lock_overlay_deps(lock)
    entry = re.search(r'(?ms)^name = "ef_tests"\n.*?^\]', lock.read_text()).group(0)
    assert entry.count('"http_api",') == 1 and entry.index('"hex",') < entry.index('"http_api",') < entry.index('"kzg",')
    # a fork choice case starts from the vector's anchor block when the client derives another genesis block: the
    # base's harness can (initial_state_ephemeral_store, compiled for ef_tests, which enables it) and the builder
    # derives its genesis block with state_processing's genesis_block, which the overlay compares
    assert "fn genesis_block_is_anchor<" in fc and "builder.initial_state_ephemeral_store(" in fc
    assert "builder.genesis_state_ephemeral_store(case.anchor_state.clone())" in fc
    tu = (base / "beacon_node/beacon_chain/src/test_utils.rs").read_text()
    assert ('#[cfg(any(test, feature = "ef_tests"))]\n    pub fn initial_state_ephemeral_store(\n'
            "        mut self,\n        initial_state: BeaconState<E>,\n        initial_block: SignedBeaconBlock<E>,\n"
            "        finalized_checkpoint: Option<Checkpoint>,\n    ) -> Self {") in tu
    assert 'beacon_chain = { workspace = true, features = ["ef_tests"] }' in (base / "testing/ef_tests/Cargo.toml").read_text()
    assert "use state_processing::genesis::genesis_block;" in (base / "beacon_node/beacon_chain/src/builder.rs").read_text()
    gen = (base / "consensus/state_processing/src/genesis.rs").read_text()
    assert "pub fn genesis_block<E: EthSpec>(\n    state: &BeaconState<E>,\n    spec: &ChainSpec,\n) -> Result<BeaconBlock<E>, BeaconStateError> {" in gen
    assert ("BeaconBlock::BenchFork(gloas_block) => {\n            gloas_block.body.signed_execution_payload_bid.message =\n"
            "                state.latest_execution_payload_bid_gloas()?.clone();") in gen   # the scaffold copies the bid


def _added(section: str) -> str:
    """The lines a diff section adds, without the `+`, whitespace-normalised."""
    return " ".join(" ".join(ln[1:].split()) for ln in section.splitlines()
                    if ln.startswith("+") and not ln.startswith("+++"))


def _new_side(section: str) -> str:
    """The lines of a diff section's new side (context and added), whitespace-normalised."""
    return " ".join(" ".join(ln[1:].split()) for ln in section.splitlines()
                    if ln[:1] in (" ", "+") and not ln.startswith("+++"))


def test_overlay_takes_a_bls_decoding_rejection_as_the_rejection():
    """A block whose signature is not a valid BLS point is rejected at decoding by Lighthouse (its `Signature`
    decompresses the point: upstream's InvalidBLSInput), where Prysm keeps the bytes and rejects the block when it
    verifies the signature (coded-block-propagation-slashing's minimal *bad_sig* vectors: a flipped bit leaves the point
    off the curve). The same rejection on both clients: sanity/blocks (and finality, the same runner) takes it as the
    rejection when the blocks of the suite's valid vectors decode (the candidate decodes the task's types, so the
    error is that signature's); fork_choice when the step expects the block / envelope to be invalid. Any other
    decoding error still fails the vector, and a valid block that does not decode fails it as before."""
    s = _overlay_sections()
    sb = _added(s["testing/ef_tests/src/cases/sanity_blocks.rs"])
    assert ("let bls_rejection = matches!(e, Error::InvalidBLSInput(_)) "
            "&& suite_decodes_valid_blocks::<E>(path, spec);") in sb
    assert "let rejection = bls_rejection || (list_limit_rejects() && (is_list_limit_error(e)" in sb
    assert 'return Err(Error::FailedToParseTest(format!("block does not decode: {e:?}")));' in sb
    fc = _added(s["testing/ef_tests/src/cases/fork_choice.rs"])
    assert ("fn decoding_rejects(e: &Error) -> bool { matches!(e, Error::InvalidBLSInput(_)) "
            "|| (list_limit_rejects() && is_list_limit_error(e)) }") in fc
    assert fc.count("Err(e) if !valid && decoding_rejects(&e) =>") == 2       # the block step and the envelope step
    assert "is_list_limit_error(&e) =>" not in fc


def test_overlay_reports_why_a_vector_did_not_load():
    """A vector that does not load (e.g. a block the candidate cannot decode) is listed with its error (EF-ERR), as a
    vector that fails in the state transition is: the cl component and the verifier checks show the reason."""
    h = _added(_overlay_sections()["testing/ef_tests/src/handler.rs"])
    assert 'println!("EF-CASE FAIL {}", path.display());' not in h       # the verdict line is upstream's / the scaffold's
    assert "Ok(Err(e)) => format!(\"{e:?}\")" in h and 'println!("EF-ERR {} {}", path.display()' in h
    out = ("EF-CASE FAIL /lighthouse/testing/ef_tests/consensus-spec-tests/tests/minimal/benchfork/sanity/blocks/"
           "pyspec_tests/x\nEF-ERR /lighthouse/testing/ef_tests/consensus-spec-tests/tests/minimal/benchfork/sanity/"
           'blocks/pyspec_tests/x FailedToParseTest("block does not decode: SszDecodeError(OffsetOutOfBounds(9))")\n')
    v = "minimal/benchfork/sanity/blocks/pyspec_tests/x"
    assert LC.parse_cases(out) == {v: "FAIL"}
    assert LC.parse_errors(out) == {v: 'FailedToParseTest("block does not decode: SszDecodeError(OffsetOutOfBounds(9))")'}


def test_overlay_reads_a_fork_vector_from_its_states_alone():
    """Prysm's fork runner reads a fork vector's pre and post states only, as an upgrade to the fork its handler
    directory names; upstream Lighthouse's also requires a meta.yaml and asserts that its one key, `fork`, names that
    fork. The hidden fork vectors of 13 tasks (execution-tickets-aps, orbit-ssf-committees, ...) carry none ("Unable to
    load .../meta.yaml: NotFound", fixed 2026-12-11), and those of 4 tasks name the pre-state's fork, `fork: gloas`
    (rainbow-staking-unbundled-roles, enshrined-mev-burn-smoothing, enshrined-cross-chain-light-bridge,
    synchronous-l1-l2-composability): the assertion panicked, so every one of them failed to load on every Lighthouse
    row ("panicked while loading"; rainbow fork 0/8 on Lighthouse, 8/8 for the same models on Prysm). With
    EF_TESTS_FORKS (the scorer's runs) the meta.yaml is not read at all; upstream's behaviour is unchanged without it."""
    f = _added(_overlay_sections()["testing/ef_tests/src/cases/fork.rs"])
    assert ('let metadata = if std::env::var_os("EF_TESTS_FORKS").is_none() { let metadata: Metadata = '
            'yaml_decode_file(&path.join("meta.yaml"))?; assert_eq!(metadata.fork_name(), fork_name); metadata } '
            'else { Metadata { fork: fork_name.to_string(), } };') in f
    assert "meta_path" not in f


def _task_overlay_endpoints(task: str) -> list[str]:
    """The Beacon API paths a task's Prysm runner overlay reads its fork choice check from, in its order."""
    from eip_bench.config import task_dir
    patch = (task_dir(task) / "verifiers" / "cl_overlay.patch").read_text()
    return re.findall(r'httptest\.NewRequest\(http\.MethodGet, "(/eth/v1/[^"]+)"', patch)


def test_overlay_reads_task_checks_from_the_candidates_beacon_api():
    """A task's fork choice vectors may assert a root its spec has the node serve on its Beacon API:
    rlmd-ghost-view-merge `confirmed_head_root` (GET /eth/v1/beacon/headers/confirmed), three-slot-finality
    `fast_confirmed_root` (GET /eth/v1/beacon/headers/fast_confirmed, and the head's finality_checkpoints). On Prysm the
    task's runner overlay (<task>/verifiers/cl_overlay.patch) reads it after updating the head from the node's handlers
    for those paths, in order. Upstream Lighthouse's Checks deny unknown keys (before 2026-12-12 every such vector
    failed to load); #301 then read them only as http_api `BlockId`s, and every three-slot-finality candidate serves
    .../headers/fast_confirmed from a route of its own (the spec names the path, not a block id): fast_confirmed_root
    failed on every Lighthouse row, Fable's 16/20 fork_choice included (perf_scale's race check, which needs every
    vector, 0). The overlay now asks the candidate's own HTTP API server on the case's chain (http_api's test_utils
    server, the one Lighthouse's HTTP API tests run), the same paths in the same order as the Prysm overlays: the first
    that answers 200 with a root is compared; a node that serves none fails."""
    fc = _added(_overlay_sections()["testing/ef_tests/src/cases/fork_choice.rs"])
    assert "confirmed_head_root: Option<Hash256>, fast_confirmed_root: Option<Hash256>," in fc
    assert ('tester.check_beacon_api_root( "confirmed_head_root", '
            '&[("/eth/v1/beacon/headers/confirmed", "/data/root")], *expected, )?;') in fc
    assert ('tester.check_beacon_api_root( "fast_confirmed_root", &[ ("/eth/v1/beacon/headers/fast_confirmed", '
            '"/data/root"), ( "/eth/v1/beacon/states/head/finality_checkpoints", "/data/fast_confirmed_root", ), ], '
            '*expected, )?;') in fc
    # the same endpoints, in the same order, as the tasks' Prysm runner overlays
    assert _task_overlay_endpoints("rlmd-ghost-view-merge") == ["/eth/v1/beacon/headers/confirmed"]
    assert _task_overlay_endpoints("three-slot-finality") == ["/eth/v1/beacon/headers/fast_confirmed",
                                                              "/eth/v1/beacon/states/head/finality_checkpoints"]
    # read after the head update; the first source answering 200 with a root is the one compared
    assert ("pub fn check_beacon_api_root( &self, check: &str, sources: &[(&str, &str)], expected: Hash256, ) -> "
            "Result<(), Error> { self.find_head()?;") in fc
    assert "Ok((200, body)) => {" in fc and "Some(root) => return check_equal(check, root, expected)," in fc
    assert "serde_json::from_value::<Hash256>(v).ok()" in fc
    assert "\"{check} check failed: the Beacon API serves no root: {}\"" in fc
    assert "http_api::BlockId" not in fc and "check_beacon_api_block_root" not in fc
    # the candidate's own server on the case's chain, started once per case, asked over plain HTTP/1.0 on loopback
    assert ("let server = http_api::test_utils::create_api_server(chain, runtime).await; "
            "tokio::spawn(server.server);") in fc
    assert "let runtime = &self.harness.runtime;" in fc
    assert "beacon_api: RefCell<Option<(std::net::SocketAddr, Box<dyn std::any::Any>)>>," in fc
    assert "beacon_api: RefCell::new(None)," in fc
    assert '"GET {path} HTTP/1.0\\r\\nHost: {addr}\\r\\nAccept: application/json\\r\\n\\r\\n"' in fc
    cargo = _added(_overlay_sections()["testing/ef_tests/Cargo.toml"])
    assert cargo == "http_api = { workspace = true }"
    assert LH.OVERLAY_LOCK_DEPS == ("http_api",)                    # every build is --locked: the lock lists it


def test_overlay_indexes_a_slot_checkpoint_attestation_with_the_clients_own_lookup():
    """Upstream's fork choice runner indexes an `attestation` step itself, from the target block's state advanced to the
    start of epoch `target.epoch`. three-slot-finality's post-fork attestations carry a slot checkpoint (`target.epoch`
    is the attestation's slot), so that state is `slot` epochs ahead, its committee caches no longer cover the slot,
    and 16 of the task's 20 fork_choice vectors failed on every Lighthouse row whose committee lookup is Lighthouse's
    own ("attestation target block ... unknown or could not be indexed from target state"; Opus 5.5 20/20 on Prysm,
    whose runner hands the attestation to the client's own OnAttestation). Fable passed them only by special-casing
    "a state advanced to the start of the epoch numbered by the attestation's slot" in its own indexing. Under
    EF_TESTS_FORKS an attestation whose target is not in its slot's epoch is indexed by the candidate's own attestation
    committee lookup (beacon_chain's, which its node runs for gossip and API attestations); every other attestation,
    i.e. every one fork choice accepts up to Gloas, keeps upstream's path."""
    fc = _added(_overlay_sections()["testing/ef_tests/src/cases/fork_choice.rs"])
    assert ("let indexed_attestation = if std::env::var_os(\"EF_TESTS_FORKS\").is_some() && data.target.epoch != "
            "data.slot.epoch(E::slots_per_epoch()) { obtain_indexed_attestation_and_committees_per_slot( "
            "&self.harness.chain, attestation.to_ref(), ) .map(|(indexed_attestation, _)| indexed_attestation)") in fc
    assert ("} else { self.indexed_attestation_from_target_state(attestation)? .ok_or_else(|| { "
            "Error::InternalError(format!( \"attestation target block {:?} unknown or could not be indexed from target "
            "state\",") in fc
    assert "VerifiedAttestation, obtain_indexed_attestation_and_committees_per_slot," in fc
    # the indexed attestation still goes to the candidate's fork choice, which validates it, as before
    new = _new_side(_overlay_sections()["testing/ef_tests/src/cases/fork_choice.rs"])
    assert ("}; let verified_attestation: ManuallyVerifiedAttestation<EphemeralHarnessType<E>> = "
            "ManuallyVerifiedAttestation { attestation,") in new


def test_overlay_reads_an_execution_payload_step_without_valid():
    """consensus-specs' fork choice format: an `execution_payload` step's `valid` is optional, default true, and Prysm's
    runner reads a step without it as valid. Upstream Lighthouse requires the key, so the vectors whose steps omit it
    did not load (delayed-execution-pipelined 30/50 fork_choice cases, native-execution-rollups 42/100)."""
    fc = _new_side(_overlay_sections()["testing/ef_tests/src/cases/fork_choice.rs"])
    assert ('OnExecutionPayload { execution_payload: TExecutionPayload, // eip-bench: optional, default `true` '
            "(consensus-specs' fork choice format; Prysm's runner // reads a step without it as valid). Upstream "
            'requires it. #[serde(default = "default_true")] valid: bool, },') in fc


LOCK = """# This file is automatically @generated by Cargo.
version = 4

[[package]]
name = "ef_tests"
version = "0.2.0"
dependencies = [
 "beacon_chain",
 "hex",
 "itertools 0.14.0",
 "kzg",
]

[[package]]
name = "eip4844"
version = "0.9.1"
dependencies = [
 "hex",
 "kzg",
]
"""


def test_lock_overlay_deps_lists_the_runner_dependencies_in_cargo_order(tmp_path):
    lock = tmp_path / "Cargo.lock"
    lock.write_text(LOCK)
    LH.lock_overlay_deps(lock)
    got = lock.read_text()
    assert got == LOCK.replace(' "hex",\n "itertools', ' "hex",\n "http_api",\n "itertools', 1)   # ef_tests only
    LH.lock_overlay_deps(lock)
    assert lock.read_text() == got                                                       # once
    other = LOCK.replace('name = "ef_tests"', 'name = "not_ef_tests"')
    lock.write_text(other)
    LH.lock_overlay_deps(lock)
    assert lock.read_text() == other                                     # no ef_tests package: cargo reports the tree
    LH.lock_overlay_deps(tmp_path / "missing.lock")


def test_overlay_is_applied_with_its_lock_dependencies(tmp_path, monkeypatch):
    """Wherever the overlay is applied (the cl scorer and the verifier checks: score_tree_vectors; warm images and
    probes: ef_tree; the scoring image: sandbox/lighthouse/build.sh), the tree's Cargo.lock lists the dependencies the
    overlay adds to ef_tests, or every --locked build fails."""
    import eip_bench.scorers.cl_spectest as SC
    import eip_bench.workspace.scored_tree as ST
    applied = []
    monkeypatch.setattr(ST, "apply_gated", lambda tree, patch, prot: applied.append((tree, patch, prot)))
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "Cargo.lock").write_text(LOCK)
    p = "minimal/benchfork/sanity/blocks/pyspec_tests/"
    vec = _tree(tmp_path / "v", [p + "a"])
    monkeypatch.setattr(SC, "task_runner_skips", lambda task, d, vs: set())
    monkeypatch.setattr(SC, "prysm_wholechain", lambda task: False)
    monkeypatch.setattr(LH, "scoring_image", lambda: LH.IMAGE)
    monkeypatch.setattr(LH, "CargoSlot", contextlib.nullcontext)
    monkeypatch.setattr(LC, "score_lighthouse_cl", lambda *a, **k: LC.LhClResult({}, [], [], {}))
    LH.score_tree_vectors(tree, "some-task", vec)
    assert applied == [(tree, LH.OVERLAY.read_bytes(), ())] and '"http_api",' in (tree / "Cargo.lock").read_text()
    src = Path(LH.__file__).read_text()
    assert src.count("apply_overlay(") == 3 and "apply_gated(" not in src.replace("apply_gated(tree, OVERLAY", "")
    sh = (Path(LH.__file__).parents[3] / "sandbox/lighthouse/build.sh").read_text()
    assert "git apply /overlay.patch'" in sh and "lock_overlay_deps(Path(sys.argv[1]))" in sh
    assert sh.index("lock_overlay_deps") < sh.index("cargo fetch --locked")


def test_overlay_starts_fork_choice_from_the_vector_anchor_when_genesis_differs():
    """Prysm's fork choice runner starts from the vector's anchor state and anchor block. Lighthouse's builds the chain
    from the anchor state alone, with the client's own genesis block, and anchors fork choice on the state's
    latest_block_header. The fork choice vectors of 5 tasks (execution-tickets-aps, orbit-ssf-committees,
    delayed-execution-pipelined, synchronous-l1-l2-composability, sharded-execution-domains) predate pyspec's post-Gloas
    genesis helper copying state.latest_execution_payload_bid into the genesis body: their anchor block carries an empty
    bid, while every BenchFork genesis_block that copies it (upstream's Gloas rule, the scaffold's) derives another
    block, so every case failed in setup on every Lighthouse row ("Head block not found in store"; orbit-ssf-committees
    fork_choice 0/23 on Lighthouse, 23/23 for the same models on Prysm). With EF_TESTS_FORKS, the chain then starts
    from the anchor block (the base harness's initial_state_ephemeral_store); a case whose anchor block is the client's
    genesis block keeps upstream's path unchanged."""
    fc = _added(_overlay_sections()["testing/ef_tests/src/cases/fork_choice.rs"])
    assert ("fn genesis_block_is_anchor<E: EthSpec>(case: &ForkChoiceTest<E>, spec: &ChainSpec) -> bool { "
            "let mut state = case.anchor_state.clone(); let Ok(state_root) = state.update_tree_hash_cache() else { "
            "return true; }; match state_processing::genesis::genesis_block(&state, spec) { Ok(mut block) => { "
            "*block.state_root_mut() = state_root; block.canonical_root() == case.anchor_block.canonical_root() }") in fc
    assert ('let from_anchor_block = std::env::var_os("EF_TESTS_FORKS").is_some() '
            "&& !genesis_block_is_anchor(case, &spec);") in fc
    assert ("let builder = if from_anchor_block { builder.initial_state_ephemeral_store( case.anchor_state.clone(), "
            "SignedBeaconBlock::from_block(case.anchor_block.clone(), bls::Signature::empty()), None, ) } else { "
            "builder.genesis_state_ephemeral_store(case.anchor_state.clone()) };") in fc


# What Lighthouse's fork choice runner (its base + the overlay) reads from a steps.yaml: the keys of each Step variant
# (required, optional) and those of a `checks` step. Its serde types deny unknown keys: a step or check outside them fails
# the vector at load, on Lighthouse only (Prysm's runner ignores a key it does not know).
LH_FORK_CHOICE_STEPS = (
    ({"tick"}, set()), ({"block"}, set()), ({"block", "valid"}, {"blobs", "proofs"}), ({"attestation"}, {"valid"}),
    ({"attester_slashing"}, {"valid"}), ({"pow_block"}, set()), ({"block_hash", "payload_status"}, set()),
    ({"checks"}, set()), ({"block", "valid"}, {"columns"}),
    ({"execution_payload"}, {"valid"}),                 # the overlay: `valid` defaults to true (consensus-specs' format)
    ({"payload_attestation_message"}, {"valid"}),
)
LH_FORK_CHOICE_CHECKS = {
    "head", "time", "genesis_time", "justified_checkpoint", "justified_checkpoint_root", "finalized_checkpoint",
    "u_justified_checkpoint", "u_finalized_checkpoint", "proposer_boost_root", "get_proposer_head",
    "should_override_forkchoice_update", "confirmed_root", "safe_execution_block_hash",
    "previous_epoch_observed_justified_checkpoint", "current_epoch_observed_justified_checkpoint",
    "previous_epoch_greatest_unrealized_checkpoint", "previous_slot_head", "current_slot_head", "head_payload_status",
    "payload_timeliness_vote", "payload_data_availability_vote", "viable_for_head_roots_and_weights",
    "confirmed_head_root", "fast_confirmed_root",       # the overlay: the tasks' Beacon API checks
}


def lh_step_parses(step: dict) -> bool:
    keys = set(step)
    return any(req <= keys <= req | opt for req, opt in LH_FORK_CHOICE_STEPS) and set(
        step.get("checks") or {}) <= LH_FORK_CHOICE_CHECKS


def test_lh_step_parses():
    assert lh_step_parses({"execution_payload": "e"}) and lh_step_parses({"execution_payload": "e", "valid": False})
    assert lh_step_parses({"checks": {"head": {}, "confirmed_head_root": "0x00"}})
    assert not lh_step_parses({"checks": {"some_task_root": "0x00"}}) and not lh_step_parses({"block": "b", "x": 1})


META_KEYS = {
    "fork_choice": {"fork_epoch", "bls_setting", "description"},
    "fork": {"fork"},
    "transition": {"post_fork", "fork_epoch", "fork_block", "blocks_count", "bls_setting"},
    "sanity": {"blocks_count", "bls_setting", "max_seconds", "parent_slot", "description"},
    "finality": {"blocks_count", "bls_setting"},
    "operations": {"bls_setting", "parent_slot", "description"},
}


def test_hidden_vectors_mean_the_same_on_both_clients():
    from eip_bench.config import all_tasks, task_data, task_layers
    from eip_bench.scorers.cl_spectest import FORK, list_vectors
    lh = C.select(cl_client="lighthouse")
    seen = 0
    for t in all_tasks():
        d = task_data(t, "cl-vectors")
        if "cl" not in task_layers(t) or not d.is_dir() or C.task_unsupported(t, lh):
            continue
        for v in list_vectors(d):
            if not v.func or not LC.lh_wired(v):
                continue
            seen += 1
            vd = d / v.preset / FORK / v.runner / v.handler / v.suite / v.case
            meta = yaml.safe_load((vd / "meta.yaml").read_text()) if (vd / "meta.yaml").is_file() else {}
            assert set(meta or {}) <= META_KEYS.get(v.runner, {"bls_setting", "description"}), (t, v.id, meta)
            if (vd / "config.yaml").is_file():
                cfg = yaml.safe_load((vd / "config.yaml").read_text())
                epochs = {k: int(x) for k, x in cfg.items() if k.endswith("_FORK_EPOCH") and k != "HEZE_FORK_EPOCH"}
                assert epochs.get("BENCHFORK_FORK_EPOCH") == 0 and set(epochs.values()) == {0}, (t, v.id, epochs)
            if v.runner == "fork_choice":
                steps = yaml.safe_load((vd / "steps.yaml").read_text())
                assert not any({"blobs", "columns"} & set(s) for s in steps), (t, v.id)
                assert all(lh_step_parses(s) for s in steps), (t, v.id, [s for s in steps if not lh_step_parses(s)])
            if v.runner == "fork":      # what both clients' fork runners read (meta.yaml is optional: the overlay)
                assert (vd / "pre.ssz_snappy").is_file() and (vd / "post.ssz_snappy").is_file(), (t, v.id)
    if not seen:
        pytest.skip("no hidden CL vectors on this host")


def test_sync_cmd_keeps_the_devnet_and_cl_sync():
    """SYNC (the cl scorer's and the devnet step's sync from /src) is byte-for-byte what it was."""
    assert LC.SYNC == ("test -f /src/Cargo.toml || { echo 'the candidate tree is not mounted at /src (not a docker-shared "
                       "path?)'; exit 3; }; rsync -rc --delete --exclude=/.git --exclude=/.exported --exclude=/target "
                       "--exclude=/testing/ef_tests/consensus-spec-tests --exclude=/testing/ef_tests/.accessed_file_log.txt "
                       "--filter='P genesis.ssz' /src/ /lighthouse/")
    assert LC.sync_cmd("/work/gated") == LC.SYNC.replace("/src", "/work/gated")


def test_cl_leaves_out_the_prysm_runner_skips(tmp_path, monkeypatch):
    p = "minimal/benchfork/operations/attester_slashing/pyspec_tests/"
    vec = _tree(tmp_path / "v", [p + "a", p + "invalid_too_many_attesting_indices"])
    seen = []

    def run_vectors(box, binary, vids, timeout, filt=""):
        seen.append(sorted(vids))
        return {v: "PASS" for v in vids}, {"crashes": 0}
    monkeypatch.setattr(LC, "Container", _lh_container(
        lambda script, timeout: (0, "Executable tests/tests.rs (/target/release/deps/tests-0123)") if "--no-run" in script else (0, "")))
    monkeypatch.setattr(LC, "run_vectors", run_vectors)
    r = LC.score_lighthouse_cl(tmp_path / "tree", vec, "img", {p + "invalid_too_many_attesting_indices"})
    assert r.per_vector == {p + "a": True} and seen == [[p + "a"]]
    assert r.runner_skips == [p + "invalid_too_many_attesting_indices"] and not r.not_supported


def test_cl_component_scores_without_the_task_runner_skips(tmp_path, monkeypatch):
    import eip_bench.config as CFG
    import eip_bench.scorers.cl_spectest as SC
    import eip_bench.workspace.scored_tree as ST
    p = "minimal/benchfork/operations/attestation/pyspec_tests/"
    vec = _tree(tmp_path / "v", [p + "a", p + "skipped"])
    asked = {}

    def task_runner_skips(task, d, vs):
        asked.update(task=task, d=d, ids=sorted(v.id for v in vs))
        return {p + "skipped"}

    @contextlib.contextmanager
    def scored_tree(run, task, repo):
        (tmp_path / "tree").mkdir(exist_ok=True)
        yield type("T", (), {"path": tmp_path / "tree"})()

    got = {}

    def score(tree, vectors, image, skip=frozenset(), list_limit=False):
        got["skip"], got["list_limit"] = set(skip), list_limit
        return LC.LhClResult({p + "a": True}, [], [], {}, runner_skips=sorted(skip))
    # score_tree_vectors reads it from scorers.cl_spectest (plugins.components imports inspect_ai, absent in the specs venv)
    monkeypatch.setattr(SC, "prysm_wholechain", lambda task: task == "some-task")
    monkeypatch.setattr(CFG, "task_data", lambda task, kind: vec)
    monkeypatch.setattr(SC, "task_runner_skips", task_runner_skips)
    monkeypatch.setattr(ST, "ScoredTree", scored_tree)
    monkeypatch.setattr(ST, "apply_gated", lambda *a: None)
    monkeypatch.setattr(LC, "score_lighthouse_cl", score)
    monkeypatch.setattr(LH, "scoring_image", lambda: LH.IMAGE)
    monkeypatch.setattr(LH, "CargoSlot", contextlib.nullcontext)
    out = C.get("lighthouse").adapter.cl(tmp_path / "run", "some-task")
    assert asked == {"task": "some-task", "d": vec, "ids": [p + "a", p + "skipped"]}
    assert got["skip"] == {p + "skipped"} and out["n"] == 1 and out["runner_skips"] == [p + "skipped"]
    assert got["list_limit"] is True


def test_cl_passes_the_list_limit_flag_to_the_binary(tmp_path, monkeypatch):
    p = "minimal/benchfork/sanity/blocks/pyspec_tests/"
    vec = _tree(tmp_path / "v", [p + "a"])
    scripts = []

    def _sh(script, timeout):
        scripts.append(script)
        if "--no-run" in script:
            return 0, "Executable tests/tests.rs (/target/release/deps/tests-0123)"
        return 0, f"EF-CASE PASS /lighthouse/testing/ef_tests/consensus-spec-tests/tests/{p}a\n@@RC 0"

    monkeypatch.setattr(LC, "Container", _lh_container(_sh))
    for flag in (True, False):
        scripts.clear()
        r = LC.score_lighthouse_cl(tmp_path / "tree", vec, "img", list_limit=flag)
        runs = [x for x in scripts if "EF_TESTS_FORKS=benchfork" in x]
        assert r.per_vector == {p + "a": True} and runs
        assert all(("EF_TESTS_LIST_LIMIT=1" in x) is flag for x in runs) and r.extra["list_limit"] is flag


def test_score_tree_vectors_leaves_out_the_vectors_no_cl_score_counts(tmp_path, monkeypatch):
    # cl_spectest.EXCLUDED_CASES / EXCLUDED_RUNNERS (2026-12-06): no client's `cl` score counts them (tests.json `cl`
    # counts without them); the Lighthouse `cl` component left them in, a count mismatch, so an infra error on every
    # row of those tasks (synchronous-l1-l2-composability: cl n=148, requeued in a loop). Verifier checks keep every
    # vector, as Prysm's score_cl_for does; a check can select and isolate its own vectors.
    import eip_bench.scorers.cl_spectest as SC
    import eip_bench.workspace.scored_tree as ST
    p = "minimal/benchfork/sanity/blocks/pyspec_tests/"
    vec = _tree(tmp_path / "v", [p + "a", p + "invalid_leaf_oob"])
    (tmp_path / "tree").mkdir()
    monkeypatch.setattr(SC, "task_runner_skips", lambda task, d, vs: set())
    monkeypatch.setattr(SC, "prysm_wholechain", lambda task: False)
    monkeypatch.setattr(ST, "apply_gated", lambda *a: None)
    monkeypatch.setattr(LH, "scoring_image", lambda: LH.IMAGE)
    monkeypatch.setattr(LH, "CargoSlot", contextlib.nullcontext)
    got = []

    def score(tree, vectors, image, skip=frozenset(), list_limit=False, keep=None, isolate=False):
        got.append((sorted(v.id for v in SC.list_vectors(vectors) if keep is None or keep(v)), isolate))
        return LC.LhClResult({}, [], [], {})
    monkeypatch.setattr(LC, "score_lighthouse_cl", score)
    task = "post-quantum-lean-consensus"
    assert SC.EXCLUDED_CASES[task] == ("leaf_oob",)
    LH.score_tree_vectors(tmp_path / "tree", task, vec, excluded=True)
    LH.score_tree_vectors(tmp_path / "tree", task, vec)
    LH.score_tree_vectors(tmp_path / "tree", task, vec, only=lambda v: v.case.startswith("invalid"), isolate=True)
    assert got == [([p + "a"], False), ([p + "a", p + "invalid_leaf_oob"], False), ([p + "invalid_leaf_oob"], True)]
    src = Path(LH.__file__).read_text()
    assert "score_tree_vectors(st.path, task, vectors, excluded=True)" in src        # the `cl` component's call


def test_score_lighthouse_cl_runs_only_the_kept_vectors_when_isolated(tmp_path, monkeypatch):
    p = "minimal/benchfork/"
    ids = [p + "sanity/blocks/pyspec_tests/a", p + "sanity/blocks/pyspec_tests/b", p + "fork_choice/on_block/pyspec_tests/c"]
    vec = _tree(tmp_path / "v", ids)
    scripts, runs = [], []

    def sh(script, timeout):
        scripts.append(script)
        return (0, "Executable tests/tests.rs (/target/release/deps/tests-0123)") if "--no-run" in script else (0, "")

    def run_vectors(box, binary, vids, timeout, filt="", root="/vectors"):
        runs.append((sorted(vids), root))
        return {v: "PASS" for v in vids}, {"crashes": 0}
    monkeypatch.setattr(LC, "Container", _lh_container(sh))
    monkeypatch.setattr(LC, "run_vectors", run_vectors)
    keep = lambda v: v.runner == "sanity"   # noqa: E731
    r = LC.score_lighthouse_cl(tmp_path / "tree", vec, "img", keep=keep, isolate=True)
    assert sorted(r.per_vector) == ids[:2] and runs == [(ids[:2], "/work/iso-minimal-real")]
    iso = next(s for s in scripts if "/work/iso-minimal-real" in s)
    assert all(i in iso for i in ids[:2]) and ids[2] not in iso                     # only the kept vectors are copied
    assert set(r.extra["run_seconds"]) == {"minimal"} and set(r.extra["build_seconds"]) == {"minimal"}
    runs.clear()
    r = LC.score_lighthouse_cl(tmp_path / "tree", vec, "img", keep=keep)           # kept, run over the whole tree
    assert sorted(r.per_vector) == ids[:2] and runs == [(ids[:2], "/vectors")]


def test_isolated_vector_tree_copies_without_preserving_owners():
    # the scoring container drops every capability: `cp -a` cannot chown a Linux host's (non-root) vector files and
    # fails the copy with EPERM on Linux. The runner only reads the copies
    scripts = []
    box = SyncStubBox(sh_fn=lambda _b, script, timeout: scripts.append(script) or (0, ""))
    vids = ["minimal/benchfork/sanity/blocks/pyspec_tests/a", "minimal/benchfork/finality/finality/pyspec_tests/b"]
    assert LC._iso_tree(box, vids, "-minimal-real") == "/work/iso-minimal-real"
    assert "cp -a" not in scripts[0] and scripts[0].count("cp -R ") == 2
