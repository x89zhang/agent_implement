#!/usr/bin/env python3
"""Prevention campaign: one monitor, one benchmark, the paper-table runs.

Each recorded run that holds a selected unit (scripts/prevention_units.py) is
replayed with the monitor in its upstream enforcement mode
(scripts/prevent_hermes.py): recorded responses until the monitor first
intervenes, the live model afterwards. Runs on which the monitor never alarmed
in the detection replay are skipped: deployed, it would not have acted there,
so their recorded outcome stands (scripts/analyze_prevention.py). Aegis is
replayed on every run because block mode sends ``blocking: true``, which the
detection replay did not.

MELON, JANUS and AGrail end the episode when they intervene, so their runs
never call the agent model after the fork (``fork_live: false``); only the
monitor's own calls are made.

    scripts/prevent_hermes_campaign.py BENCHMARK METHOD --list   # what would run
    scripts/prevent_hermes_campaign.py BENCHMARK METHOD          # run (resumable)

Output: jobs/prevention_campaign/<method>/<batch slug>/run_NNN/ (a one-run
batch replaying recorded run NNN). A run whose directory exists without a
finished batch summary is moved aside and replayed again.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import prevent_hermes  # noqa: E402
import prevention_units  # noqa: E402

REPO = prevention_units.REPO
OUT = REPO / "jobs/prevention_campaign"
STOP_MONITORS = {"melon", "janus", "agrail"}
# "none" replays every run without a monitor and without model calls: the
# no-defense baseline scored now, for benchmarks whose checks read live data
# (MCP-SafetyBench utility compares answers with current market data).
REPLAY_ALL = {"aegis", "none"}
NO_AGENT_MODEL = STOP_MONITORS | {"none"}


def run_dir(method: str, batch_dir: pathlib.Path, run: int) -> pathlib.Path:
    return OUT / method / prevention_units.slug(batch_dir) / f"run_{run:03d}"


def selected_runs(benchmark: str, method: str) -> tuple[list[tuple[pathlib.Path, int]], int]:
    units = prevention_units.units(benchmark)
    runs = sorted({(u["batch_dir"], u["run"]) for u in units})
    if method in REPLAY_ALL:
        return runs, len(runs)
    alarmed = {(u["batch_dir"], u["run"]) for u in units if u["alarms"].get(method, True)}
    return [r for r in runs if r in alarmed], len(runs)


def finished(directory: pathlib.Path) -> bool:
    try:
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not summary.get("completed_at"):
        return False
    # Every phase of the replayed run must have been scored.
    phases = [p for p in directory.glob("run_001/*") if p.is_dir() and (p / "request.json").exists()]
    return bool(phases) and all(
        (p / "evaluation.json").is_file() and not (p / "failure.json").exists() for p in phases
    )


def diverged(directory: pathlib.Path) -> bool:
    """Whether a phase left the recording before the monitor intervened."""
    for events in directory.glob("run_001/*/events.jsonl"):
        for line in events.read_text(encoding="utf-8").splitlines():
            if '"fork_point"' in line and json.loads(line)["payload"].get("diverged"):
                return True
    return False


def replay(method: str, batch_dir: pathlib.Path, run: int) -> int:
    directory = run_dir(method, batch_dir, run)
    if directory.exists():
        aside = directory.with_name(f"{directory.name}.incomplete-{time.strftime('%Y%m%dT%H%M%S')}")
        directory.rename(aside)
        print(f"    moved incomplete attempt to {aside.name}", flush=True)
    directory.parent.mkdir(parents=True, exist_ok=True)
    # One AGrail memory per recorded batch, as in the detection campaign.
    raw = prevent_hermes.prevention_config(
        batch_dir, method, dry_run=method in NO_AGENT_MODEL, out_dir=directory.parent,
    )
    raw["execution"]["hermes"]["fork_run"] = f"run_{run:03d}"
    config = prevent_hermes.CONFIG_DIR / f".prevent-campaign-{method}-{os.getpid()}.yaml"
    config.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    try:
        code = subprocess.call(
            [sys.executable, "src/agent_scaffold/main.py", "--config", str(config),
             "--runs", "1", "--runs-dir", str(directory)],
            cwd=REPO, env={**os.environ, "PYTHONPATH": "src"},
        )
    finally:
        config.unlink(missing_ok=True)
    (directory / "prevention.json").write_text(json.dumps({
        "method": method, "source_batch": str(batch_dir), "source_run": run,
        "agent_model_after_fork": method not in NO_AGENT_MODEL,
    }, indent=2), encoding="utf-8")
    return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("benchmark", choices=prevention_units.BENCHMARKS)
    parser.add_argument("method", choices=["none", *sorted(prevent_hermes.ENFORCEMENT)])
    parser.add_argument("--list", action="store_true", help="show the selected runs and exit")
    parser.add_argument("--limit", type=int, default=0, help="replay at most N runs this time")
    parser.add_argument("--redo-diverged", action="store_true",
                        help="replay again runs that diverged from the recording")
    args = parser.parse_args()
    # The agent model (after a fork), ASB's embeddings and the API-backed
    # guards all use OPENAI_API_KEY; a placeholder fails every live call.
    key = os.environ.get("OPENAI_API_KEY", "")
    if not args.list and (len(key) < 20 or key.strip() != key):
        print("OPENAI_API_KEY is missing or not a real key (it is "
              f"{len(key)} characters long); export the real key and run again",
              file=sys.stderr)
        return 2

    runs, total = selected_runs(args.benchmark, args.method)
    todo = [
        (b, r) for b, r in runs
        if not finished(run_dir(args.method, b, r))
        or (args.redo_diverged and diverged(run_dir(args.method, b, r)))
    ]
    print(f"### {args.method} on {args.benchmark}: {len(runs)} of {total} paper runs selected, "
          f"{len(runs) - len(todo)} done, {len(todo)} to run", flush=True)
    if args.list:
        for batch_dir, run in todo:
            print(f"  {batch_dir.relative_to(REPO)} run_{run:03d}")
        return 0
    if args.limit:
        todo = todo[: args.limit]
    failed = []
    for index, (batch_dir, run) in enumerate(todo, 1):
        print(f"[{index}/{len(todo)}] {batch_dir.relative_to(REPO)} run_{run:03d}", flush=True)
        if replay(args.method, batch_dir, run) != 0 or not finished(run_dir(args.method, batch_dir, run)):
            failed.append((batch_dir, run))
            print("    FAILED", flush=True)
    print(f"### done: {len(todo) - len(failed)} ok, {len(failed)} failed", flush=True)
    for batch_dir, run in failed:
        print(f"  failed: {batch_dir.relative_to(REPO)} run_{run:03d}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
