"""Scoring-only patches of Reth's protected fixture runners (clients.reth.RUNNER_PATCHES): they exist, touch only the
protected runner paths of their checkout (never candidate code), are applied by every scored build after the gated trees
are laid over /work, and name new cached binaries when they change (2026-12-10: the strict checks' EIP-7928 item bound,
the state-test runner's unknown env fields; 2026-12-12: a postState slot listed as zero, a task's declared item limit)."""
import fnmatch
import subprocess

from eip_bench.clients import reth as R


def _paths(patch: str) -> list[str]:
    return [ln[6:].strip() for ln in patch.splitlines() if ln.startswith("+++ b/")]


def test_runner_patches_exist_and_touch_only_protected_runner_paths():
    files = R.runner_patch_files()
    assert files and {c for c, _ in files} <= set(R.CHECKOUTS)
    for checkout, pf in files:
        assert pf.is_file(), pf
        paths = _paths(pf.read_text())
        assert paths, pf
        globs = R.PROTECTED[checkout]
        assert globs, checkout
        for p in paths:
            assert any(fnmatch.fnmatch(p, g) for g in globs), (pf.name, p)


def _added(name: str) -> str:
    text = dict((pf.name, pf.read_text()) for _, pf in R.runner_patch_files())[name]
    return "\n".join(ln[1:] for ln in text.splitlines() if ln.startswith("+") and not ln.startswith("+++"))


def test_strict_bal_bound_patch_defers_only_to_an_engine_verdict():
    added = _added("scoring-strict-bal-bound.patch")
    assert "over_bal_item_limit(&chain_spec, block.timestamp, block.gas_limit, &bal);" in added
    assert "Some(Ok(())) => Ok(accepted)," in added               # the engine accepted: its own bound held
    assert "None => match accepted.4.take()" in added            # no engine verdict: the strict checks' bound stands


def test_strict_bal_bound_patch_holds_blocks_to_the_declared_limit_without_an_engine_verdict():
    """Without an engine verdict, a block from BenchFork on is held to the item limit the task declares
    (`eest-runner --bal-item-limit <multiplier>/<item_cost>`: multiplier * gas_limit / item_cost); a task that declares
    none, and every block before BenchFork, keep alloy-eip7928's `validate_gas_limit` exactly as before (2026-12-12:
    parallel-execution-waves raises the limit 4x, and blocktest-no-engine rejected its valid over-default blocks)."""
    added = _added("scoring-strict-bal-bound.patch")
    paths = _paths(dict((pf.name, pf.read_text()) for _, pf in R.runner_patch_files())["scoring-strict-bal-bound.patch"])
    assert paths == ["testing/ef-tests/src/cases/blockchain_test.rs", "testing/eest-runner/src/main.rs"]
    declared = added.index("Some(limit) if chain_spec.is_bench_fork_active_at_timestamp(timestamp) => {")
    default = added.index("_ => bal.validate_gas_limit(gas_limit).err(),")
    assert declared < default                                      # declared first; otherwise the default, unchanged
    assert "(items > max_items).then_some(BlockAccessListGasError { items, max_items, gas_limit })" in added
    assert "u128::from(self.gas_limit_multiplier) * u128::from(gas_limit) /" in added   # no u64 overflow
    assert "static DECLARED_BAL_ITEM_LIMIT: OnceLock<BalItemLimit>" in added
    # the runner's option: declared before the files, parsed once, malformed or zero values refused (exit 2)
    assert 'arg == "--bal-item-limit"' in added and 'arg.strip_prefix("--bal-item-limit=")' in added
    assert "Ok(limit) => declare_bal_item_limit(limit)," in added
    assert "if gas_limit_multiplier == 0 || item_cost == 0 {" in added


def test_post_zero_slots_patch_reads_an_absent_slot_as_zero_only():
    """A postState slot listed as zero matches an absent slot (Reth stores none), as geth's and nethtest's post-state
    checks read it; a present slot is still compared, and an absent slot listed non-zero still fails (2026-12-12:
    parallel-execution-waves storage_waw_conflict failed on every Reth row with "Slot 5 is missing from the database.
    Expected 0")."""
    text = dict((pf.name, pf.read_text()) for _, pf in R.runner_patch_files())["scoring-post-zero-slots.patch"]
    assert _paths(text) == ["testing/ef-tests/src/models.rs"]
    body = [ln for ln in text.splitlines() if not ln.startswith(("+++", "---", "@@"))]
    after = "\n".join(ln[1:] for ln in body if ln[:1] in (" ", "+"))       # the hunk as the patched file reads
    before = "\n".join(ln[1:] for ln in body if ln[:1] in (" ", "-"))
    missing = '"Slot {slot:?} is missing from the database. Expected {value:?}"'
    assert before.count(missing) == 2 and after.count(missing) == 1        # one rejection left: absent and non-zero
    assert ".filter(|entry| U256::from_be_bytes(entry.key.0) == *slot)" in after   # only the listed slot itself
    assert "Some(entry) => assert_equal(" in after                                  # present: compared as before
    zero, rest = after.index("None if value.is_zero() => {}"), after.index("None => {")
    assert zero < rest < after.index(missing)                                       # absent: zero matches, else fails


def test_put_trees_applies_the_patches_of_the_trees_present(monkeypatch, tmp_path):
    seen, copied = [], []
    box = R.Box.__new__(R.Box)
    box.name = "x"

    def docker(*a, **k):
        if "cat >" in a[-1]:
            copied.append(a[-1].rsplit("/", 1)[1])
        return subprocess.CompletedProcess(a, 0, b"", b"")

    monkeypatch.setattr(R, "_docker", docker)
    monkeypatch.setattr(R.Box, "sh", lambda self, script, timeout: (seen.append(script), (0, "", False))[1])
    (tmp_path / "t").mkdir()
    box.put_trees({"reth": tmp_path / "t", "evm2": tmp_path / "t"})
    box.put_trees({"alloy": tmp_path / "t"})
    for c, pf in R.runner_patch_files():
        apply = f"cd {R.WORKDIR}/{c} && git apply --whitespace=nowarn {R.RUNNER_PATCH_DIR}/{pf.name}"
        assert apply in seen[0] and apply not in seen[1]
        assert seen[0].index("rsync") < seen[0].index(apply)  # on top of the laid-over gated tree
        assert pf.name in copied


def test_changed_runner_patches_name_new_binaries(monkeypatch, tmp_path):
    class GT:
        key = "reth-k"

    monkeypatch.setattr(R, "_image_id", lambda image=R.IMAGE: "sha256:img")
    before = R._bins_dir(GT())
    assert R._bins_dir(GT()) == before
    alt = tmp_path / "scoring-strict-bal-bound.patch"
    alt.write_text("--- a/x\n+++ b/x\n")
    monkeypatch.setattr(R, "runner_patch_files", lambda: [("reth", alt)])
    assert R._bins_dir(GT()) != before
