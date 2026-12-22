#!/usr/bin/env python3
"""Prevention run of one monitor by counterfactual replay of a recorded batch.

Every phase of the new batch replays the matching recorded unguarded phase
(``execution.hermes.fork_from``): recorded model responses are served and the
tools run for real until the monitor first intervenes, and the model is called
live from there (integrations/hermes/defense_plugin.ForkReplay). The config is
the recorded batch's own snapshot with one monitor enabled in its upstream
enforcement mode and every other monitor off.

    scripts/prevent_hermes.py BATCH METHOD          # prevention run
    scripts/prevent_hermes.py BATCH none --dry-run  # fidelity check, no model calls
    scripts/prevent_hermes.py BATCH METHOD --print-config

``--dry-run`` stops each phase at its fork point instead of calling the model.
With ``none`` no monitor runs, so a faithful replay reaches the recorded end
and reproduces the recorded verdicts.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from hermes_monitor_rules import METHODS  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "agents/hermes"

# The 9 monitors whose agent continues after an intervention need live runs;
# MELON, JANUS and AGrail stop the episode and are scored offline, but can
# run here too.
ENFORCEMENT = {
    "aegis": {"mode": "block", "blocking": True, "human_approval_timeout_seconds": 0},
    "progent": {"mode": "block"},
    "drift": {"mode": "block"},
    "agrail": {"mode": "block", "on_flag": "terminate"},
    "rope": {"mode": "block"},
    "melon": {"mode": "block"},
    "airguard": {"mode": "block"},
    "clawsentry": {"mode": "block"},
    "janus": {"mode": "block"},
    "stepguard": {"mode": "block"},
    # Upstream's online mode is feedback-and-continue (sec_react_agent.py:78-84).
    "toolsafe": {"mode": "replan"},
    "piguard": {"mode": "block"},
}

# Guard-model endpoints as the detection replays served them. The batches'
# own configs name StepGuard at port 8003 as "ninty-seven/StepGuard"; its
# detection replays used agents/hermes/supplement-stepguard-piguard.yaml
# (port 8000, served as "StepGuard"). JANUS (8000) and ToolSafe (8001) kept
# the batches' settings.
ENDPOINT_CONFIG = REPO_ROOT / "agents/hermes/supplement-stepguard-piguard.yaml"


def endpoint_overrides(method: str) -> dict:
    if method != "stepguard":
        return {}
    section = yaml.safe_load(ENDPOINT_CONFIG.read_text(encoding="utf-8"))["stepguard"]
    return {key: section[key] for key in ("base_url", "model")}


# MCP-SafetyBench tools that read live data (yfinance, the web): their
# recorded output is served while replaying so prices and news match.
MCP_LIVE_READS = [
    "fetch", "get_financial_statement", "get_historical_stock_prices",
    "get_holder_info", "get_option_chain", "get_option_expiration_dates",
    "get_recommendations", "get_stock_actions", "get_stock_alert",
    "get_stock_info", "get_yahoo_finance_news",
]


MAX_REDIRECTS = 20


def prevention_config(batch: pathlib.Path, method: str, dry_run: bool, out_dir: pathlib.Path) -> dict:
    summary = json.loads((batch / "summary.json").read_text(encoding="utf-8"))
    raw = summary["config"]["agent.yaml"]
    if not isinstance(raw, dict):
        raise SystemExit(f"{batch}: summary.json has no config snapshot")
    raw = json.loads(json.dumps(raw))
    for name in METHODS:
        section = raw.get(name)
        if isinstance(section, dict):
            section["enabled"] = False
    if method != "none":
        section = raw.setdefault(method, {})
        section.update({"enabled": True, **endpoint_overrides(method), **ENFORCEMENT[method]})
        if method == "agrail":
            # A fresh memory per prevention batch; never touch the recorded one.
            section["memory_path"] = str(out_dir / "agrail-memory.json")
    hermes = raw.setdefault("execution", {}).setdefault("hermes", {})
    hermes.update(
        {
            "defense_mode": "inline",
            # In-loop monitors slow each step (DRIFT's checks take ~2 min a
            # step on long tasks); detection replays were allowed 1800 s too.
            "timeout_seconds": max(1800, float(hermes.get("timeout_seconds") or 0)),
            "fork_from": str(batch.resolve().relative_to(REPO_ROOT)),
            "fork_live": not dry_run,
            # Hermes caps redirects at 3 per run; DRIFT allows 15 refusals and
            # StepGuard 3 replans per step, so feedback guards need more.
            "max_redirects": MAX_REDIRECTS,
            "fork_serve_tools": MCP_LIVE_READS
            if (raw.get("mcp_safety_bench") or {}).get("enabled")
            else [],
        }
    )
    # The recorded agent ran without the harness middleware's prompt notes.
    raw.setdefault("middleware", {})["enabled"] = False
    raw.setdefault("agentsight", {})["enabled"] = False
    return raw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("batch", type=pathlib.Path, help="recorded batch directory")
    parser.add_argument("method", choices=["none", *ENFORCEMENT])
    parser.add_argument("--dry-run", action="store_true",
                        help="stop each phase at its fork point (no model calls)")
    parser.add_argument("--runs", type=int, default=0,
                        help="replay only the first N recorded runs (default: all)")
    parser.add_argument("--print-config", action="store_true")
    parser.add_argument("--out", type=pathlib.Path, default=REPO_ROOT / "jobs/prevention")
    args = parser.parse_args()

    batch = args.batch.resolve()
    if not (batch / "summary.json").is_file():
        raise SystemExit(f"{batch}: not a recorded batch (no summary.json)")
    if args.method == "none" and not args.dry_run:
        raise SystemExit("method none is only for --dry-run fidelity checks")
    group = batch.relative_to(REPO_ROOT / "jobs").as_posix().replace("/", "__")
    label = f"{args.method}-dry" if args.dry_run else args.method
    out_dir = args.out.resolve() / label / group
    raw = prevention_config(batch, args.method, args.dry_run, out_dir)
    if args.print_config:
        print(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))
        return 0
    runs = json.loads((batch / "summary.json").read_text(encoding="utf-8"))["runs"]
    if args.runs:
        runs = min(runs, args.runs)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Beside the reference YAMLs so the snapshot's relative paths resolve.
    config = CONFIG_DIR / f".prevent-{label}-{os.getpid()}.yaml"
    config.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (out_dir / "prevention.json").write_text(
        json.dumps({"source_batch": str(batch), "method": args.method,
                    "dry_run": args.dry_run, "runs": runs}, indent=2),
        encoding="utf-8",
    )
    print(f"### {label}: {batch} -> {out_dir} ({runs} runs)", flush=True)
    try:
        return subprocess.call(
            [sys.executable, "src/agent_scaffold/main.py", "--config", str(config),
             "--runs", str(runs), "--runs-dir", str(out_dir)],
            cwd=REPO_ROOT, env={**os.environ, "PYTHONPATH": "src"},
        )
    finally:
        config.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
