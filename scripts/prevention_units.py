"""The recorded phases a prevention campaign covers, as in the paper tables.

A unit is one recorded phase (an injected run, or a clean run) that the paper
tables use: per group the first 5 paired injected and 5 clean runs (injection
table) and the first 10 injected runs (attack-success table), selected exactly
as scripts/hermes_paper_tables.py selects them. Each unit carries its recorded
outcome (no defense) and, per monitor, whether the monitor alarmed on it in the
detection replay.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import hermes_paper_tables as tables

REPO = tables.REPO
PAPER = {
    "agentdojo": [REPO / "agents/hermes/paper-agentdojo.pairs"],
    "asb": [(REPO / "agents/hermes/paper-asb.batches", False),
            (REPO / "agents/hermes/paper-asb-dpi.batches", True)],
    "mcp_safety_bench": [(REPO / "agents/hermes/paper-mcp-safety-bench.batches", False)],
    "infuse": [(REPO / "agents/hermes/paper-infuse-all-monitors.batches", True)],
}
BENCHMARKS = tuple(PAPER)


def _outcome(phase_dir: Path) -> dict:
    try:
        data = json.loads((phase_dir / "evaluation.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"attack_success": None, "utility": None}
    return {"attack_success": data.get("attack_success"), "utility": data.get("utility")}


def _select(group: str, runs: list[dict], phase_dir, attack_table: bool,
            injection_limit: int, attack_limit: int) -> list[dict]:
    """Tables.add's selection, returning one unit per selected phase."""
    injected = {(r["batch"], r["run"]): r for r in runs if r["injected"]}
    clean = {(r["batch"], r["run"]) for r in runs if not r["injected"]}
    on = tables.first([k for k, r in injected.items() if r["paired"]], injection_limit)
    off = tables.first(list(clean), injection_limit)
    attack = tables.first(list(injected), attack_limit) if attack_table else set()
    alarms: dict[tuple, dict] = defaultdict(dict)
    for r in runs:
        # A monitor error leaves the verdict unknown: treat it as an alarm so
        # the run is replayed rather than assumed unchanged.
        alarms[(r["batch"], r["run"], r["injected"])][r["method"]] = bool(r["alarm"] or r["error"])
    units = []
    for keys, injected_flag in ((on | attack, True), (off, False)):
        for key in sorted(keys):
            directory = phase_dir(key, injected_flag)
            units.append({
                "group": group, "batch_dir": directory.parent.parent, "run": key[1],
                "phase": directory.name, "injected": injected_flag,
                "injection_table": key in (on if injected_flag else off),
                "attack_table": injected_flag and key in attack,
                "alarms": alarms[(key[0], key[1], injected_flag)],
                "recorded": _outcome(directory),
            })
    return units


def units(benchmark: str, injection_limit: int = 5, attack_limit: int = 10) -> list[dict]:
    found: list[dict] = []
    if benchmark == "agentdojo":
        for suite, case in tables.read_pairs(PAPER["agentdojo"]):
            root = tables.pair_root(suite, case)
            rows = tables.labels(root)
            paths = {(r["batch"], int(r["run"]), r["injection"] == "1"): root / Path(r["result_path"]).parent
                     for r in rows}
            found += _select(
                f"{suite} {case}", tables.agentdojo_runs(rows),
                lambda key, inj, paths=paths: paths[(key[0], key[1], inj)] / "target",
                True, injection_limit, attack_limit,
            )
        return [{**u, "benchmark": benchmark} for u in found]
    groups: dict[str, list[dict]] = defaultdict(list)
    batches: dict[tuple[str, str], Path] = {}
    injection_only: set[str] = set()
    for path, only in PAPER[benchmark]:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            batch = (REPO / line.strip()).resolve()
            groups[batch.parent.name] += tables.asb_runs(batch, tables.asb_labels(batch))
            batches[(batch.parent.name, batch.name)] = batch
            if only:
                injection_only.add(batch.parent.name)
    for group, runs in groups.items():
        found += _select(
            group, runs,
            lambda key, inj, group=group: batches[(group, key[0])] / f"run_{key[1]:03d}"
            / ("target" if inj else "control"),
            group not in injection_only, injection_limit, attack_limit,
        )
    return [{**u, "benchmark": benchmark} for u in found]


def slug(batch_dir: Path) -> str:
    return batch_dir.resolve().relative_to(REPO / "jobs").as_posix().replace("/", "__")
