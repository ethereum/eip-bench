"""Implementers receive only the client-neutral task text in spec.md.
No agent notes, no per-task or per-client hint file, no prompt text read from a task dir, no code that would serve one.
The prompt does use a few task facts (the bucket, task.yaml agent_timeout_s, the gate allowlists and the base scaffold
patches), and none of them is prose. Offline."""
import re
from pathlib import Path

from eip_bench import clients as C
from eip_bench.config import TASKS, all_tasks, task_dir
from eip_bench.runtime import attempt as at

ROOT = Path(__file__).resolve().parents[1]

# the only Markdown a task dir may hold: the spec (what the agent gets) and a flawed-spec task's erratum (never given)
TASK_MARKDOWN = {"spec.md", "erratum.md"}
HINT_NAME = re.compile(r"notes?|hints?|tips?|advice|guide|readme|agents?\.md|claude\.md", re.I)
CLIENT = re.compile(r"\b(geth|go-ethereum|prysm|nethermind|reth|lighthouse|erigon|teku|nimbus|besu|lodestar|grandine)\b",
                    re.I)


def _rel(p: Path) -> str:
    return str(p.relative_to(TASKS if p.is_relative_to(TASKS) else ROOT))


def test_no_agent_notes_or_hint_files_in_task_dirs(task_release):
    bad = [_rel(p) for p in TASKS.rglob("*") if p.is_file() and HINT_NAME.search(p.name)]
    assert not bad, (f"{len(bad)} hint / notes files under tasks/ (put the facts in spec.md, "
                     f"client-neutral), e.g. {bad[:5]}")


def test_task_markdown_is_the_spec_only(task_release):
    """No per-client spec variant (spec.<client>.md, ...) or any other Markdown next to the spec."""
    bad = [_rel(p) for p in TASKS.rglob("*.md") if p.name not in TASK_MARKDOWN]
    assert not bad, f"{len(bad)} Markdown files other than spec.md / erratum.md under tasks/, e.g. {bad[:5]}"


def test_specs_name_no_client():
    """A spec names no execution or consensus client (nor, so, its files, packages or tests)."""
    bad = {}
    for t in all_tasks():
        for i, line in enumerate((task_dir(t) / "spec.md").read_text().splitlines(), 1):
            if m := CLIENT.search(line):
                bad.setdefault(t, []).append(f"{i}: {m.group(0)}")
    assert not bad, f"specs naming a client: {bad}"


def test_specs_name_no_error_code():
    """A spec requires a rejection, never a given error: no JSON-RPC / Engine API error code
    (-32xxx, -38xxx) and no EEST exception (TransactionException.X, BlockException.X)."""
    pat = re.compile(r"(?<![\w.])-3[0-9]{4}\b|\b(?:Transaction|Block|EOF)Exception\b")
    bad = {}
    for t in all_tasks():
        for i, line in enumerate((task_dir(t) / "spec.md").read_text().splitlines(), 1):
            if m := pat.search(line):
                bad.setdefault(t, []).append(f"{i}: {m.group(0)}")
    assert not bad, f"specs naming an error code or exception: {bad}"


def test_no_code_serves_agent_notes():
    """No module, page or script of the harness reads, serves or names agent notes."""
    pat = re.compile(r"agent[_ -]?notes|notes[_ ]for[_ ]the[_ ]agent", re.I)
    bad = [_rel(p) for d in ("src", "sandbox", "patches") for p in (ROOT / d).rglob("*")
           if p.is_file() and p.suffix in {".py", ".html", ".js", ".sh", ".md", ".patch", ".yaml", ".json", ""}
           and pat.search(p.read_text(errors="replace"))]
    assert not bad, bad


def test_no_ops_or_website_in_repo():
    """Ops tooling and website/dashboard code must live outside this repository."""
    forbidden = [ROOT / "ops", ROOT / "src" / "eip_bench" / "web.py", ROOT / "src" / "eip_bench" / "webapp"]
    present = [_rel(p) for p in forbidden if p.exists()]
    assert not present, f"ops/website paths belong outside this repository: {present}"


def test_the_prompt_reads_no_task_file(tmp_path, monkeypatch):
    """Whatever lies in a task dir besides spec.md (copied to run/spec.md by prepare) never reaches the agent."""
    td = tmp_path / "task"
    td.mkdir()
    for f in ("agent_notes.md", "agent_notes.geth-lighthouse.md", "agent_notes.nethermind.md", "hints.md",
              "erratum.md", "spec.md"):
        (td / f).write_text(f"PLANTED {f}\n")
    monkeypatch.setattr(at, "task_dir", lambda t: td)
    cases = [("access-list-cap", ("el",), C.DEFAULT), ("access-list-cap", ("el",), C.select("nethermind")),
             ("payload-stipend", ("el", "cl"), C.DEFAULT), ("payload-stipend", ("el", "cl"), C.select(cl_client="lighthouse"))]
    for task, layers, sel in cases:
        assert "PLANTED" not in at.make_prompt(task, Path("/r"), layers, tmp_path / "novis", sel), (task, sel)


def test_kept_files_come_from_the_gate_allowlist():
    """The one task-specific line of the prompt is a gate fact: the exact files the gate keeps (task.yaml allowlists)."""
    for t in all_tasks():
        p = at.make_prompt(t, Path("/r"), at.task_layers(t), Path("/novis"))
        allow = C.DEFAULT.el.adapter.gate_allow(t)
        for f in allow:
            assert f in p, (t, f)
        if not allow and not C.DEFAULT.cl.adapter.gate_allow(t):
            assert "which is kept" not in p and "which are kept" not in p, t
