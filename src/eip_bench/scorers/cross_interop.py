"""Asymmetric 2x2 Candidate x Reference cross-interop scorer (`cross_interop`, issue #105 paradigm #2).

Eliminates self-consistent cross-layer wire bugs (Engine API field names, SSZ layouts, header commitments,
request pipelines, proof encodings) by pairing the candidate EL with the pinned Reference CL and the
pinned Reference EL with the candidate CL:

  - Leg `cand_el_ref_cl`: Candidate EL (gated tree) + Reference CL
  - Leg `ref_el_cand_cl`: Reference EL + Candidate CL (gated tree)
  - Optional leg `mixed_p2p`: 2 Candidate + 2 Reference CL/EL nodes on a shared P2P network (via multi_node_devnet)

Reference trees / images are stored outside the public repository under
`$EIPBENCH_WORK/cross-interop-refs/<task>/` (never leaked to the agent sandbox):
  - `manifest.json` with optional `el_image` / `cl_image` / `el_patch` / `cl_patch` / `el_tree` / `cl_tree`, OR
  - `ref.geth.diff` / `final.geth.diff` and `ref.prysm.diff` / `final.prysm.diff` applied cleanly to the task's
    base trees and built & cached via `eip_bench.devnet.image_build.ensure_image`.

Missing host reference assets or a broken reference build raise `HarnessError` (infra), never a 0 score.
A broken candidate build or failing scenario scores 0 for that leg / scenario.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..config import CACHE as PAIR_CACHE
from ..config import task_data, task_dir, task_name
from ..devnet.image_build import CandidateBuildError, ensure_image
from ..devnet.roles import CLRole, ELRole, GethEL, PrysmCL
from ..errors import HarnessError
from ..workspace.base_trees import base_tree
from .devnet import geth_el_role, prysm_cl_role, score_pair

REF_TREE_CACHE = PAIR_CACHE / "cross-interop-refs"


@dataclass
class CrossInteropResult:
    per_scenario: dict[str, bool]
    details: dict[str, dict]
    legs: dict[str, dict]
    score: float
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


def config_file(task: str) -> Path:
    return task_dir(task) / "cross_interop.json"


def load_config(task: str) -> dict:
    p = config_file(task)
    if not p.is_file():
        raise HarnessError(f"no cross_interop.json for {task} at {p}")
    return json.loads(p.read_text())


def _scenario_names(raw: list) -> list[str]:
    out: list[str] = []
    for item in raw or []:
        out.append(item["group"] if isinstance(item, dict) else str(item))
    return out


def _apply_ref_patch(task: str, repo_key: str, patch_path: Path) -> Path:
    """Export `base_tree(task, repo_key)` + `patch_path` once into REF_TREE_CACHE."""
    from ..workspace import cache_dir as cachedir
    base = base_tree(task, repo_key)
    patch_bytes = patch_path.read_bytes()
    h = hashlib.sha256(base.name.encode() + b"\0" + patch_bytes).hexdigest()[:16]
    dest = REF_TREE_CACHE / f"{task_name(task)}-{repo_key}-{h}"

    def _build(tmp: Path) -> None:
        shutil.copytree(base, tmp, symlinks=True, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git", ".exported"))
        if patch_bytes.strip():
            subprocess.run(["git", "init", "-q", str(tmp)], check=True, capture_output=True)
            r = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=patch_bytes,
                               cwd=tmp, capture_output=True)
            if r.returncode:
                raise HarnessError(f"cross_interop reference patch {patch_path.name} failed to apply to "
                                   f"{repo_key} base: {r.stderr.decode(errors='replace')[-600:]}")
            shutil.rmtree(tmp / ".git", ignore_errors=True)
        (tmp / ".patched").write_text(f"{base.name}\n{h}\n")

    return cachedir.build_once(dest, lambda d: (d / ".patched").is_file(), _build)


def resolve_reference_roles(task: str, *, refs_dir: Path | None = None,
                            build_timeout: int = 3600) -> tuple[ELRole | None, CLRole | None]:
    """Resolve pinned Reference ELRole and CLRole for `task` from `$EIPBENCH_WORK/cross-interop-refs/<task>/`.

    Returns `(ref_el, ref_cl)` where either may be None if the task config does not require that side.
    Raises `HarnessError` if a required reference asset is missing or fails to build.
    """
    rdir = Path(refs_dir) if refs_dir is not None else task_data(task, "cross-interop-refs")
    if not rdir.is_dir():
        raise HarnessError(f"no cross_interop reference directory at {rdir}")
    mf = rdir / "manifest.json"
    manifest = json.loads(mf.read_text()) if mf.is_file() else {}

    def resolve_el() -> ELRole | None:
        if img := manifest.get("el_image"):
            return GethEL(str(img))
        if tree := manifest.get("el_tree"):
            tp = Path(tree)
            if not tp.is_absolute():
                tp = rdir / tp
            try:
                return geth_el_role(tp, build_timeout)
            except Exception as e:  # noqa: BLE001
                raise HarnessError(f"cross_interop reference EL build failed: {e}") from e
        for cand in (manifest.get("el_patch"), "ref.geth.diff", "final.geth.diff"):
            if cand and (rdir / str(cand)).is_file():
                tp = _apply_ref_patch(task, "go_ethereum", rdir / str(cand))
                try:
                    return geth_el_role(tp, build_timeout)
                except Exception as e:  # noqa: BLE001
                    raise HarnessError(f"cross_interop reference EL build failed: {e}") from e
        return None

    def resolve_cl() -> CLRole | None:
        if img := manifest.get("cl_image"):
            return PrysmCL(str(img))
        if tree := manifest.get("cl_tree"):
            tp = Path(tree)
            if not tp.is_absolute():
                tp = rdir / tp
            try:
                return prysm_cl_role(tp, build_timeout)
            except Exception as e:  # noqa: BLE001
                raise HarnessError(f"cross_interop reference CL build failed: {e}") from e
        for cand in (manifest.get("cl_patch"), "ref.prysm.diff", "final.prysm.diff"):
            if cand and (rdir / str(cand)).is_file():
                tp = _apply_ref_patch(task, "prysm", rdir / str(cand))
                try:
                    img, _, _ = ensure_image("prysm", tp, build_timeout)
                    return PrysmCL(img)
                except Exception as e:  # noqa: BLE001
                    raise HarnessError(f"cross_interop reference CL build failed: {e}") from e
        return None

    return resolve_el(), resolve_cl()


def score_cross_interop(
    run_dir: str | Path,
    task: str,
    *,
    el_role: ELRole | Callable[[dict], ELRole] | None = None,
    cl_role: CLRole | Callable[[dict], CLRole] | None = None,
    el_base_role: Callable[[dict], ELRole] | None = None,
    cl_base_role: Callable[[dict], CLRole] | None = None,
    ref_el_role: ELRole | None = None,
    ref_cl_role: CLRole | None = None,
    refs_dir: Path | None = None,
    timeout: int | None = None,
    build_timeout: int = 3600,
) -> CrossInteropResult:
    """Run every configured asymmetric interop leg of `task` and combine verdicts into one component score."""
    t0 = time.time()
    cfg = load_config(task)
    legs_cfg = cfg.get("legs") or {}
    if not legs_cfg:
        raise HarnessError(f"cross_interop.json for {task} defines no legs")
    leg_timeout = int(timeout or cfg.get("timeout_s") or 1200)

    needs_ref_el = bool(_scenario_names(legs_cfg.get("ref_el_cand_cl") or []))
    needs_ref_cl = bool(_scenario_names(legs_cfg.get("cand_el_ref_cl") or []))
    needs_mixed = bool(_scenario_names(legs_cfg.get("mixed_p2p") or []))

    if (needs_ref_el and ref_el_role is None) or ((needs_ref_cl or needs_mixed) and ref_cl_role is None):
        r_el, r_cl = resolve_reference_roles(task, refs_dir=refs_dir, build_timeout=build_timeout)
        ref_el_role = ref_el_role or r_el
        ref_cl_role = ref_cl_role or r_cl

    if needs_ref_el and ref_el_role is None:
        raise HarnessError(f"cross_interop for {task} requires a reference EL role for ref_el_cand_cl")
    if (needs_ref_cl or needs_mixed) and ref_cl_role is None:
        raise HarnessError(f"cross_interop for {task} requires a reference CL role for cand_el_ref_cl / mixed_p2p")

    per_scenario: dict[str, bool] = {}
    details: dict[str, dict] = {}
    legs_summary: dict[str, dict] = {}

    def _record_leg(leg_name: str, names: list[str], res) -> None:
        leg_failed = []
        for n in names:
            key = f"{leg_name}:{n}"
            ok = bool(res.per_scenario.get(n, False))
            per_scenario[key] = ok
            details[key] = dict(res.details.get(n) or {"pass": ok, "detail": res.extra.get("error", "")})
            if not ok:
                leg_failed.append(n)
        legs_summary[leg_name] = {
            "score": round((len(names) - len(leg_failed)) / max(len(names), 1), 3),
            "passed": len(names) - len(leg_failed),
            "total": len(names),
            "failed": leg_failed,
            "seconds": round(float(res.seconds), 1),
        }

    # Leg 1: Candidate EL + Reference CL
    if names := _scenario_names(legs_cfg.get("cand_el_ref_cl") or []):
        res = score_pair(
            run_dir, task,
            el_role=el_role, cl_role=ref_cl_role,
            el_base_role=el_base_role, cl_base_role=cl_base_role,
            scenarios=names, timeout=leg_timeout, build_timeout=build_timeout,
        )
        _record_leg("cand_el_ref_cl", names, res)

    # Leg 2: Reference EL + Candidate CL
    if names := _scenario_names(legs_cfg.get("ref_el_cand_cl") or []):
        res = score_pair(
            run_dir, task,
            el_role=ref_el_role, cl_role=cl_role,
            el_base_role=el_base_role, cl_base_role=cl_base_role,
            scenarios=names, timeout=leg_timeout, build_timeout=build_timeout,
        )
        _record_leg("ref_el_cand_cl", names, res)

    # Leg 3 (optional): Mixed 2x2 Candidate x Reference P2P network (CL-heavy tasks)
    if names := _scenario_names(legs_cfg.get("mixed_p2p") or []):
        from .multi_node_devnet import score_multi_node_devnet
        extra_cl: dict = {}
        try:
            cand_cl = cl_role(extra_cl) if callable(cl_role) else cl_role
        except CandidateBuildError as e:
            for n in names:
                key = f"mixed_p2p:{n}"
                per_scenario[key] = False
                details[key] = {"pass": False, "detail": f"CL build failed: {e}"[-1500:]}
            legs_summary["mixed_p2p"] = {"score": 0.0, "passed": 0, "total": len(names), "failed": list(names), "seconds": 0.0}
        else:
            cand_el = el_role({}) if callable(el_role) else el_role
            res = score_multi_node_devnet(
                run_dir, task,
                el_role=cand_el, cl_role=cand_cl,
                ref_el_role=ref_el_role, ref_cl_role=ref_cl_role,
                scenarios=names, timeout=leg_timeout, build_timeout=build_timeout,
                config_kind="cross_interop",
            )
            _record_leg("mixed_p2p", names, res)

    passed = sum(1 for v in per_scenario.values() if v)
    total = len(per_scenario)
    return CrossInteropResult(
        per_scenario=per_scenario,
        details=details,
        legs=legs_summary,
        score=round(passed / total, 3) if total else 0.0,
        seconds=round(time.time() - t0, 1),
    )
