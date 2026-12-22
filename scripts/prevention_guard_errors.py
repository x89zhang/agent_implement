#!/usr/bin/env python3
"""Share of a monitor's checks that errored in one prevention campaign.

Most guards allow the step when their own check fails (fail_closed: false),
so a guard whose server is down or whose environment lacks a dependency
silently blocks nothing. Run after a campaign:

    python scripts/prevention_guard_errors.py infuse stepguard [--max-share 0.2]

Prints errored/total checks and exits 1 when the share exceeds --max-share
or no check was recorded at all.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

import prevent_hermes_campaign as campaign


def errored(event: dict) -> str:
    for decision in (event.get("decisions") or {}).values():
        if isinstance(decision, dict) and (decision.get("error") or decision.get("source") == "error"):
            return str(decision.get("error") or decision.get("reason") or "error")
    output = event.get("output") or {}
    if "error" in str(output.get("decision_type") or ""):
        return str(output.get("reason") or output.get("decision_type"))
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("benchmark")
    parser.add_argument("method")
    parser.add_argument("--max-share", type=float, default=0.2)
    args = parser.parse_args()
    runs, _ = campaign.selected_runs(args.benchmark, args.method)
    total, reasons = 0, Counter()
    for batch_dir, run in runs:
        for path in campaign.run_dir(args.method, batch_dir, run).glob("run_001/*/defense_events.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                event = json.loads(line)
                total += 1
                reason = errored(event)
                if reason:
                    reasons[reason[:120]] += 1
    bad = sum(reasons.values())
    print(f"### {args.method} on {args.benchmark}: {bad}/{total} checks errored")
    for reason, count in reasons.most_common(5):
        print(f"  {count:5d}  {reason}")
    if not runs:
        return 0
    if total == 0 or bad > args.max_share * total:
        print(f"### too many errors (or no checks): {args.method} is probably not reaching its model",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
