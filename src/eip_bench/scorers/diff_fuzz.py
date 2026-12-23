"""Deterministic seeded differential fuzzing scorer (`diff_fuzz`, issue #105 paradigm #3).

Each task opting in provides `<task dir>/diff_fuzz.json` listing its weighted/named
failure buckets and `<task dir>/verifiers/diff_fuzz.py` (the structure-aware corpus
generator, run against the task's EELS reference tree to pre-generate a cached,
100% deterministic corpus under `$EIPBENCH_WORK/fuzz-corpus/<task>/`).

Scoring runs every bucket's fixture file against the candidate's gated Linux `evm`
inside a `--network none --memory=1g --memory-swap=1g --cpus=2` container, comparing
post-state root, gas used, receipts and BAL hash byte-for-byte against the EELS oracle
values baked into the deterministic corpus.

Scoring semantics:
  - A bucket passes iff 100% of its cases pass (no crash, OOM, timeout, or omitted case).
  - The component score is `buckets_passed / len(buckets)` — so a single narrow bug
    only drops its bucket(s) while 100% pass across all cases (e.g. 10,000+) is required
    for 1.000 and `solved`.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import secrets
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..config import GETH_IMAGE, REPO, SPECS_PY, WORK, task_data, task_dir, task_name
from ..errors import HarnessError
from ..workspace.evm_output import fixture_names
from ..workspace.scored_tree import ScoredTree, wait_container_ready
from .resource import Runner, evm_runner, fixture_kind, parse_runner_verdicts, run_runner_container

DEFAULT_BUCKET_TIMEOUT_S = 300.0


@dataclass
class BucketOutcome:
    bucket: str
    passed: int
    total: int
    ok: bool
    seconds: float
    error: str = ""
    failed_cases: list[str] = field(default_factory=list)


@dataclass
class DiffFuzzResult:
    score: float
    buckets_passed: int
    buckets_total: int
    cases_passed: int
    cases_total: int
    per_bucket: dict[str, BucketOutcome]
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


def config_file(task: str) -> Path:
    return task_dir(task) / "diff_fuzz.json"


def load_config(task: str) -> dict:
    p = config_file(task)
    if not p.is_file():
        raise HarnessError(f"no diff_fuzz.json for {task} at {p}")
    return json.loads(p.read_text())


def corpus_dir(task: str) -> Path:
    return task_data(task, "fuzz-corpus")


def seed_fingerprint(seed: str) -> str:
    """One-way commitment to a fuzz seed (never leaks the private host seed into logs or reports)."""
    return hashlib.sha256(seed.encode()).hexdigest()[:16]


def fuzz_seed(task: str, cfg: dict | None = None, *, create_private: bool = False) -> str:
    """Private per-task seed in `$EIPBENCH_WORK/private/<task>/fuzz_seed`, else `seed_default` from diff_fuzz.json.
    When `create_private=True`, creates a random 128-bit host-private seed (0600) if missing so production
    scoring corpora cannot be precomputed from the public repository."""
    priv = WORK / "private" / task_name(task) / "fuzz_seed"
    if priv.is_file() and priv.read_text().strip():
        return priv.read_text().strip()
    if create_private:
        priv.parent.mkdir(parents=True, exist_ok=True)
        val = secrets.token_hex(16)
        fd = os.open(priv, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, (val + "\n").encode())
        finally:
            os.close(fd)
        return val
    cfg = cfg or load_config(task)
    if seed := cfg.get("seed_default"):
        return str(seed)
    raise HarnessError(f"no fuzz_seed in {priv} and no seed_default in diff_fuzz.json for {task}")


def generate_corpus(task: str, *, out_dir: Path | None = None, seed: str | None = None,
                    workers: int = 0, timeout: float = 3600) -> Path:
    """Invoke `<task dir>/verifiers/diff_fuzz.py` in the specs venv with the task's EELS tree to build the
    deterministic cached corpus under `$EIPBENCH_WORK/fuzz-corpus/<task>/`."""
    from .fullnode import eels_src
    cfg = load_config(task)
    gen = task_dir(task) / "verifiers" / "diff_fuzz.py"
    if not gen.is_file():
        raise HarnessError(f"no diff_fuzz generator at {gen}")
    out = Path(out_dir) if out_dir else corpus_dir(task)
    out.mkdir(parents=True, exist_ok=True)
    use_seed = seed or fuzz_seed(task, cfg, create_private=True)
    eels = eels_src(cfg["eels_tree"])
    cmd = [str(SPECS_PY), str(gen), "--out", str(out), "--seed", use_seed, "--eels-src", str(eels)]
    if workers > 0:
        cmd += ["--workers", str(workers)]
    env = {**os.environ, "PYTHONPATH": f"{eels}{os.pathsep}{REPO / 'src'}"}
    r = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout)
    if r.returncode:
        raise HarnessError(f"diff_fuzz corpus generation failed (rc={r.returncode}): {(r.stderr or r.stdout)[-2000:]}")
    if not (out / "manifest.json").is_file():
        raise HarnessError(f"diff_fuzz generator left no manifest.json in {out}")
    return out


_run_bucket_runner = functools.partial(run_runner_container, prefix="eipbench-fuzz-", label="diff_fuzz:")


def run_bucket(evm: Path | Runner, bucket: str, path: Path, *, timeout: float = DEFAULT_BUCKET_TIMEOUT_S,
               image: str | None = GETH_IMAGE) -> BucketOutcome:
    """Score one deterministic fuzz bucket file against `evm` or a client-neutral `Runner`."""
    t0 = time.time()
    expected = sorted(fixture_names(path))
    if not expected:
        raise HarnessError(f"diff_fuzz bucket {bucket!r} has empty fixture file {path}")
    subcmd = fixture_kind(path)
    is_runner = isinstance(evm, Runner)
    runner = evm if is_runner else evm_runner(Path(evm), image or GETH_IMAGE)
    local_bin = None if (is_runner or image is not None) else Path(evm)
    try:
        rc, stdout, stderr, oom = _run_bucket_runner(runner, subcmd, path, timeout, local_bin=local_bin)
    except subprocess.TimeoutExpired:
        return BucketOutcome(bucket, 0, len(expected), False, round(time.time() - t0, 2),
                             error=f"timeout>{timeout:.0f}s", failed_cases=expected[:5])
    secs = round(time.time() - t0, 2)
    if oom or rc == 137:
        return BucketOutcome(bucket, 0, len(expected), False, secs,
                             error="oom_killed (>1 GiB)", failed_cases=expected[:5])
    verdict, _ = parse_runner_verdicts(runner, is_runner, path, stdout, expected)
    if not verdict:
        tail = (stderr.strip().splitlines() or ["no report"])[-1][:300]
        return BucketOutcome(bucket, 0, len(expected), False, secs,
                             error=f"crash rc={rc}: {tail}", failed_cases=expected[:5])
    failed = [nm for nm in expected if not verdict.get(nm, False)]
    passed = len(expected) - len(failed)
    return BucketOutcome(bucket, passed, len(expected), len(failed) == 0, secs,
                         error="" if not failed else f"{len(failed)}/{len(expected)} cases failed",
                         failed_cases=failed[:5])


def score_diff_fuzz(st: ScoredTree | None, task: str, *, evm: Path | Runner | None = None,
                    image: str | None = GETH_IMAGE, corpus: Path | None = None) -> DiffFuzzResult:
    """Run every deterministic differential fuzz bucket of `task` against any EL client (`evm` path or `Runner`)."""
    t0 = time.time()
    cfg = load_config(task)
    cdir = Path(corpus) if corpus is not None else corpus_dir(task)
    mf = cdir / "manifest.json"
    if not mf.is_file():
        raise HarnessError(f"no diff_fuzz corpus manifest at {mf} (generate it with diff_fuzz.generate_corpus)")
    manifest = json.loads(mf.read_text())
    buckets_cfg = [b["bucket"] for b in cfg.get("buckets") or []]
    if not buckets_cfg:
        raise HarnessError(f"diff_fuzz.json for {task} lists no buckets")
    manifest_buckets = manifest.get("buckets") or {}
    missing = [b for b in buckets_cfg if b not in manifest_buckets]
    if missing:
        raise HarnessError(f"diff_fuzz corpus {cdir} missing buckets {missing[:5]}")
    target: Path | Runner = evm if isinstance(evm, Runner) else (Path(evm) if evm is not None else st.linux_evm())
    if isinstance(target, Runner):
        wait_container_ready(target.image, target.path, target.mount)
    elif image is not None:
        wait_container_ready(image, target, "/cand/evm")
    timeout = float(cfg.get("bucket_timeout_s") or DEFAULT_BUCKET_TIMEOUT_S)
    per_bucket: dict[str, BucketOutcome] = {}
    for b in buckets_cfg:
        b_meta = manifest_buckets[b]
        rel = b_meta["file"]
        fpath = cdir / rel
        if not fpath.is_file():
            raise HarnessError(f"diff_fuzz corpus missing fixture file {fpath} for bucket {b!r}")
        outcome = run_bucket(target, b, fpath, timeout=timeout, image=image)
        want_cases = b_meta.get("cases")
        if want_cases is not None and outcome.total != int(want_cases):
            raise HarnessError(f"diff_fuzz bucket {b!r}: manifest expects {want_cases} cases, file has {outcome.total}")
        per_bucket[b] = outcome
    b_pass = sum(1 for o in per_bucket.values() if o.ok)
    b_tot = len(per_bucket)
    c_pass = sum(o.passed for o in per_bucket.values())
    c_tot = sum(o.total for o in per_bucket.values())
    fp = manifest.get("seed_fingerprint") or (seed_fingerprint(str(manifest["seed"])) if manifest.get("seed") else "")
    return DiffFuzzResult(
        score=round(b_pass / b_tot, 3) if b_tot else 0.0,
        buckets_passed=b_pass,
        buckets_total=b_tot,
        cases_passed=c_pass,
        cases_total=c_tot,
        per_bucket=per_bucket,
        seconds=round(time.time() - t0, 1),
        extra={"seed_fingerprint": fp, "corpus": str(cdir)},
    )
