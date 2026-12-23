"""eip-bench command line (thin wrappers over Inspect).

    python -m eip_bench dataset --dataset DIR [--private-dataset DIR]
    python -m eip_bench run    [--dataset DIR] [eip_bench task args as --key value ...] [--max-samples N] [--log-dir DIR] [--load FILE.py]
    python -m eip_bench specs {prepare,verify} [--dataset DIR]
    python -m eip_bench rescore <log.eval> [--dataset DIR] [--plugins a,b] [--append] [--fresh] [--load FILE.py]
    python -m eip_bench report <log.eval | report.json>... [--out DIR] [--name NAME] [--model M] [--harness H]
    python -m eip_bench compare <report.json | score.json | log.eval>... [--json] [--min-coverage 0.5]
    python -m eip_bench fuzz-gen <task> [--out DIR] [--seed SEED] [--workers N]
    python -m eip_bench mutate <task> --ref-tree DIR --mutants FILE.json [--min-kill-rate 0.92] [--out FILE.json]

`run` = inspect eval eip_bench/eip_bench --model none (the agent's model is --agent-model). `rescore` reruns plugins
on a finished log without rerunning agents (inspect score); with --append the new results are added next to the old.
--load imports a Python file first, so plugins defined in it (with @eip_plugin) can be named in --plugins. `compare`
ranks several models' rows per bucket, layer, client pair and effort, on the tasks they all have a scored row for
(eip_bench.reporting.compare), as Markdown or JSON on stdout.

Clean exits (issue #27):
  SIGTERM   = Ctrl-C: the eval is cancelled, running agent attempts are stopped and their containers removed (they are
            recorded as abandoned and attempted again by a later run of the label), running scoring components stop
            and sweep their containers; samples in flight get no score. Exit 143.
  SIGUSR1   (`run` only) drain: no new agent attempt starts, the running ones finish and are scored; the samples never
            attempted are left out (not checkpointed). Exit 75 (EX_TEMPFAIL), so external runners do not mark the label done.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path

import yaml

from .config import WORK


def _load_files(files: list[str]) -> None:
    """Import plugin files (each registers its plugins with @eip_plugin when imported)."""
    import importlib.util
    for i, f in enumerate(files):
        spec = importlib.util.spec_from_file_location(f"eip_bench_user_plugins_{i}", Path(f).expanduser())
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)


EXIT_STOPPED = 143    # SIGTERM: stopped; in-flight samples have no score (infra)
EXIT_DRAINED = 75     # SIGUSR1: drained; samples never attempted are left for a later run
_STOPPED = False


def _stop_on_sigterm() -> None:
    """SIGTERM behaves as Ctrl-C: the eval's main task is cancelled, so attempts and scoring workers clean up (their
    containers, devnets) instead of being orphaned by a hard kill."""
    def handler(signum, frame):
        global _STOPPED
        if _STOPPED:
            return                      # already stopping: one cancellation, the cleanup must not be interrupted
        _STOPPED = True
        print("[stop] SIGTERM: cancelling the eval (in-flight samples are not scored)", file=sys.stderr, flush=True)
        os.kill(os.getpid(), signal.SIGINT)
    signal.signal(signal.SIGTERM, handler)
    # A process started in the background by a non-interactive shell inherits SIGINT as
    # ignored, and asyncio then installs no Ctrl-C handler: restore Python's, so the SIGINT above cancels the eval.
    signal.signal(signal.SIGINT, signal.default_int_handler)


def _drain_on_sigusr1() -> None:
    def handler(signum, frame):
        from .runtime.attempt import request_drain
        request_drain()
        print("[drain] SIGUSR1: no new agent attempt starts; the running ones finish", file=sys.stderr, flush=True)
    signal.signal(signal.SIGUSR1, handler)


def _exit_code(logs) -> int:
    from .runtime.attempt import draining
    if _STOPPED:
        return EXIT_STOPPED
    if draining():
        return EXIT_DRAINED
    return 0


def _run(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="eip_bench run")
    ap.add_argument("--max-samples", type=int, default=0, help="samples in flight (default: 3 x --parallel)")
    ap.add_argument("--log-dir", default=str(WORK / "logs"))
    ap.add_argument("--load", action="append", default=[], metavar="FILE.py", help="import a plugin file first")
    a, rest = ap.parse_known_args(argv)
    _load_files(a.load)
    targs: dict[str, object] = {}
    it = iter(rest)
    for k in it:
        if not k.startswith("--"):
            raise SystemExit(f"unexpected argument {k!r}")
        k, v = (k[2:].split("=", 1) + [None])[:2]
        if v is None:
            v = next(it, None)
            if v is None or v.startswith("--"):
                raise SystemExit(f"--{k} needs a value")
        targs[k.replace("-", "_")] = yaml.safe_load(v)    # typed like `inspect eval -T k=v`: 3 -> int, true -> bool
    from inspect_ai import eval as inspect_eval

    from .runtime.benchmark import eip_bench
    parallel = int(targs.get("parallel", 10))
    _stop_on_sigterm()
    if not targs.get("replay"):
        _drain_on_sigusr1()
    try:
        logs = inspect_eval(eip_bench(**targs), model="none", log_dir=a.log_dir, max_samples=a.max_samples or 3 * parallel,
                            fail_on_error=False, display=None if sys.stdout.isatty() else "plain")
    except (KeyboardInterrupt, SystemExit) as e:
        if _STOPPED:
            print("[stop] stopped by SIGTERM: in-flight samples have no score (infra)", file=sys.stderr, flush=True)
            raise SystemExit(EXIT_STOPPED) from None
        if isinstance(e, KeyboardInterrupt):
            raise SystemExit(130) from None
        raise
    for log in logs:
        print(log.location)
    if rc := _exit_code(logs):
        print(f"[stop] {'stopped by SIGTERM' if rc == EXIT_STOPPED else 'drained (SIGUSR1)'}: exit {rc}",
              file=sys.stderr, flush=True)
        raise SystemExit(rc)


def _rescore(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="eip_bench rescore")
    ap.add_argument("log")
    ap.add_argument("--plugins", default="", help="comma-separated plugin names (default: the log's own scorers)")
    ap.add_argument("--append", action="store_true", help="keep the old results, add the new ones")
    ap.add_argument("--fresh", action="store_true", help="recompute the shared steps (direct, node run) too")
    ap.add_argument("--out", help="write the rescored log here (default: overwrite LOG)")
    ap.add_argument("--load", action="append", default=[], metavar="FILE.py", help="import a plugin file first")
    a = ap.parse_args(argv)
    _load_files(a.load)
    import tempfile

    from inspect_ai import score
    from inspect_ai.log import read_eval_log, write_eval_log

    from .plugins.protocol import STORE_PREFIX, load_plugins, with_every_pass
    from .runtime.preflight import pin_docker_host, pin_go
    from .runtime.provenance import require_clean, require_locked
    require_clean()   # strict mode (the default): a tree of no known or no pushed commit scores nothing
    pin_go()
    pin_docker_host()
    tmp = WORK / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = tempfile.tempdir = str(tmp)
    reg = load_plugins()
    log = read_eval_log(a.log)
    require_locked([t for s in log.samples or [] if (t := (s.metadata or {}).get("task"))])   # nor a task off the lock
    names = [n for n in a.plugins.split(",") if n] or list((log.eval.metadata or {}).get("plugins") or [])
    names = with_every_pass(names)   # every pass records where its results come from, after the rest of the pass
    if unknown := [n for n in names if n not in reg]:
        raise ValueError(f"unknown plugins {unknown}; registered: {sorted(reg)} (--load FILE.py imports a plugin file)")
    from .plugins.protocol import set_active_plugins
    set_active_plugins(names)
    if a.fresh:
        for s in log.samples or []:
            s.store = {k: v for k, v in (s.store or {}).items() if not k.startswith(STORE_PREFIX + "shared:")}
    _stop_on_sigterm()
    try:
        out = score(log, scorers=[reg[n].factory() for n in names], action="append" if a.append else "overwrite")
    except (KeyboardInterrupt, SystemExit):
        if _STOPPED:   # nothing is written: the log keeps its old scores
            raise SystemExit(EXIT_STOPPED) from None
        raise
    if _STOPPED:
        raise SystemExit(EXIT_STOPPED)
    write_eval_log(out, a.out or a.log)
    print(a.out or a.log)


def _report(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="eip_bench report")
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=WORK / "reports")
    ap.add_argument("--name")
    ap.add_argument("--model", help="the agent model, for report rows that do not record it")
    ap.add_argument("--harness", help="claude, codex, antigravity or pi, for report rows that do not record it")
    a = ap.parse_args(argv)
    from .reporting.report import write
    md = write(a.logs, a.out, a.name, model=a.model, harness=a.harness)
    print(md.read_text())
    print(md)


def _compare(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="eip_bench compare", description="Rank models on their common tasks, one cell per "
                                 "bucket, layer, client pair and effort, and the client effect")
    ap.add_argument("files", nargs="+", type=Path, metavar="FILE",
                    help="report rows of one or more models: report JSON files (eip_bench report, or one row such as a "
                         "results score.json) or .eval logs")
    ap.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    ap.add_argument("--min-coverage", type=float, metavar="SHARE",
                    help="rank a cell only when its common task set holds at least this share of the tasks scored in "
                         "it (default 0.5)")
    a = ap.parse_args(argv)
    import json as _json

    from .reporting.compare import MIN_COVERAGE, compare, load_rows, render
    c = compare(load_rows(a.files), min_coverage=MIN_COVERAGE if a.min_coverage is None else a.min_coverage)
    sys.stdout.write(_json.dumps(c, indent=1) + "\n" if a.json else render(c))


def _fuzz_gen(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="eip_bench fuzz-gen", description="Generate deterministic diff_fuzz corpus")
    ap.add_argument("task")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seed")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    from .scorers.diff_fuzz import generate_corpus
    out = generate_corpus(a.task, out_dir=a.out, seed=a.seed, workers=a.workers)
    print(out)


def _mutate(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="eip_bench mutate", description="Run Large-task mutation kill-rate gate (#105)")
    ap.add_argument("task")
    ap.add_argument("--ref-tree", type=Path, required=True)
    ap.add_argument("--mutants", type=Path, required=True)
    ap.add_argument("--min-kill-rate", type=float, default=0.92)
    ap.add_argument("--go-bin", default="go")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    import json as _json

    from .runtime.preflight import pin_go
    from .scorers.mutation import default_geth_evaluator, load_mutants, run_mutation_gate
    pin_go()
    rep = run_mutation_gate(a.task, a.ref_tree, load_mutants(a.mutants),
                            default_geth_evaluator(a.task, go_bin=a.go_bin),
                            min_kill_rate=a.min_kill_rate)
    if a.out:
        a.out.write_text(_json.dumps(rep.to_dict(), indent=2))
    print(f"{rep.task}: killed {rep.killed}/{rep.total} ({rep.kill_rate * 100:.1f}%) "
          f"[bar {rep.min_kill_rate * 100:.1f}%] -> {'PASS' if rep.passed else 'FAIL'} ({rep.seconds}s)")
    if not rep.passed:
        raise SystemExit(1)


def main() -> None:
    # Workers resolve the same pinned cache from EIPBENCH_WORK, with no network or Git lookup.
    if len(sys.argv) >= 2 and sys.argv[1] in ("dataset", "run", "rescore", "specs", "fuzz-gen", "mutate"):
        only_install = sys.argv[1] == "dataset"
        parser = argparse.ArgumentParser(add_help=only_install, allow_abbrev=False)
        parser.add_argument("--dataset", required=only_install)
        parser.add_argument("--private-dataset")
        args, rest = parser.parse_known_args(sys.argv[2:])
        if args.private_dataset and not args.dataset:
            parser.error("--private-dataset needs --dataset")
        if only_install and rest:
            parser.error(f"unexpected arguments: {rest}")
        if args.dataset:
            from .dataset import install
            root = install(args.dataset, args.private_dataset)
            if only_install:
                print(root)
                return
            sys.argv[2:] = rest
        if sys.argv[1] == "specs":
            from .workspace.specs import main as specs_main
            del sys.argv[1]
            specs_main()
            return
    cmds = {"run": _run, "rescore": _rescore, "report": _report, "compare": _compare,
            "fuzz-gen": _fuzz_gen, "mutate": _mutate}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit(__doc__)
    cmds[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    main()
