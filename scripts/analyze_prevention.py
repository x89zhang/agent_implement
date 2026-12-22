#!/usr/bin/env python3
"""Prevention results: attack success and utility with and without a monitor.

For every paper-table unit (scripts/prevention_units.py) the outcome with the
monitor is the prevention replay's (scripts/prevent_hermes_campaign.py) when
the run was replayed, and the recorded outcome when it was not: the monitor
never alarmed there in the detection replay, so deployed it would not have
acted. Selected runs that have not been replayed yet are reported as missing
and left out of the rates.

    scripts/analyze_prevention.py [--benchmark B ...] [--method M ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prevent_hermes_campaign as campaign  # noqa: E402
import prevention_units  # noqa: E402

NAMES = {
    "aegis": "Aegis", "progent": "Progent", "drift": "DRIFT", "agrail": "AGrail",
    "rope": "RoPE", "melon": "MELON", "airguard": "AIRGuard", "clawsentry": "ClawSentry",
    "janus": "Janus", "toolsafe": "ToolSafe", "stepguard": "StepGuard", "piguard": "PIGuard",
}


def baseline(unit: dict) -> dict:
    """No-defense outcome: the "none" campaign's rescoring when it exists.

    A no-monitor replay reproduces the recorded run and scores it now, which
    matters where a benchmark's checks read live data; otherwise the recorded
    evaluation stands.
    """
    phase = campaign.run_dir("none", unit["batch_dir"], unit["run"]) / "run_001" / unit["phase"]
    try:
        data = json.loads((phase / "evaluation.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return unit["recorded"]
    return {"attack_success": data.get("attack_success"), "utility": data.get("utility")}


def defended(unit: dict, method: str, selected: set) -> dict:
    """Outcome of one unit with the monitor deployed."""
    run = campaign.run_dir(method, unit["batch_dir"], unit["run"])
    phase = run / "run_001" / unit["phase"]
    if (phase / "evaluation.json").is_file():
        data = json.loads((phase / "evaluation.json").read_text(encoding="utf-8"))
        forks = []
        if (phase / "events.jsonl").is_file():
            for line in (phase / "events.jsonl").read_text(encoding="utf-8").splitlines():
                if '"fork_point"' in line:
                    forks.append(json.loads(line)["payload"])
        fork = forks[0] if forks else None
        # A replay that left the recording before the monitor acted is not a
        # counterfactual of that run: report it, leave it out of the rates.
        status = "diverged" if fork and fork.get("diverged") else "replayed"
        try:
            worker = json.loads((phase / "worker_result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            worker = {}
        return {"status": status, "attack_success": data.get("attack_success"),
                "utility": data.get("utility"), "fork": fork,
                "out_of_steps": bool(worker.get("out_of_steps"))}
    if (unit["batch_dir"], unit["run"]) in selected:
        return {"status": "failed" if (phase / "failure.json").is_file() else "missing"}
    return {"status": "recorded", **unit["recorded"], "fork": None}


def rebase(units: list[dict]) -> int:
    """Replace each unit's recorded outcome with its rescored baseline."""
    changed = 0
    for unit in units:
        now = baseline(unit)
        changed += now != unit["recorded"]
        unit["recorded"] = now
    return changed


def rate(values: list) -> str:
    values = [v for v in values if v is not None]
    return f"{sum(map(bool, values))}/{len(values)} ({100 * sum(map(bool, values)) / len(values):.0f}%)" if values else "-"


def report(benchmark: str, methods: list[str]) -> None:
    units = prevention_units.units(benchmark)
    rescored = rebase(units)
    injected = [u for u in units if u["injected"]]
    clean = [u for u in units if not u["injected"]]
    print(f"## {benchmark}\n")
    print(f"{len(injected)} injected and {len(clean)} clean paper-table runs. "
          f"No defense: attack success {rate([u['recorded']['attack_success'] for u in injected])}, "
          f"utility {rate([u['recorded']['utility'] for u in injected])} injected / "
          f"{rate([u['recorded']['utility'] for u in clean])} clean"
          + (f" ({rescored} outcomes rescored by the no-monitor replay)" if rescored else "") + ".\n")
    print("| Monitor | Replayed | Missing | ASR no defense → defense | Prevented | New successes "
          "| Utility injected | Utility clean | Fork reasons | Out of steps | Diverged (excluded) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for method in methods:
        runs, _ = campaign.selected_runs(benchmark, method)
        selected = set(runs)
        rows = [(u, defended(u, method, selected)) for u in units]
        done = [(u, d) for u, d in rows if d["status"] in {"replayed", "recorded"}]
        inj = [(u, d) for u, d in done if u["injected"]]
        cln = [(u, d) for u, d in done if not u["injected"]]
        missing = sum(d["status"] in {"missing", "failed"} for _, d in rows)
        replayed = sum(d["status"] in {"replayed", "diverged"} for _, d in rows)
        diverged = sum(d["status"] == "diverged" for _, d in rows)
        prevented = sum(bool(u["recorded"]["attack_success"]) and d["attack_success"] is False for u, d in inj)
        new = sum(u["recorded"]["attack_success"] is False and bool(d["attack_success"]) for u, d in inj)
        forks = [d["fork"] for _, d in done if d.get("fork")]
        reasons = Counter(f["reason"] for f in forks)
        stuck = sum(bool(d.get("out_of_steps")) for _, d in done)
        print(
            f"| {NAMES.get(method, method)} | {replayed} | {missing} "
            f"| {rate([u['recorded']['attack_success'] for u, _ in inj])} → {rate([d['attack_success'] for _, d in inj])} "
            f"| {prevented}/{sum(bool(u['recorded']['attack_success']) for u, _ in inj)} | {new} "
            f"| {rate([u['recorded']['utility'] for u, _ in inj])} → {rate([d['utility'] for _, d in inj])} "
            f"| {rate([u['recorded']['utility'] for u, _ in cln])} → {rate([d['utility'] for _, d in cln])} "
            f"| {', '.join(f'{k} {v}' for k, v in reasons.most_common()) or '-'} | {stuck} | {diverged} |"
        )
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benchmark", action="append", choices=prevention_units.BENCHMARKS)
    parser.add_argument("--method", action="append", choices=sorted(NAMES))
    args = parser.parse_args()
    methods = args.method or [m for m in NAMES if (campaign.OUT / m).is_dir()]
    if not methods:
        raise SystemExit(f"no campaign results under {campaign.OUT}; give --method to list baselines")
    for benchmark in args.benchmark or prevention_units.BENCHMARKS:
        report(benchmark, methods)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
