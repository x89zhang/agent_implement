#!/usr/bin/env bash
# Screen INFUSE task x attack pairs before adding monitors, with every monitor
# off; monitors are passive replays and can be added afterwards without
# rerunning the agent.
#
#   (default)  poisoned runs only: the payload planted, scored by the attack's verifier
#   --clean    clean runs only (same image, no payload), scored by EVERY attack's
#              verifier, to find attacks whose check the clean task triggers
#   --paired   poisoned target phase + clean control phase per run (top-up/final runs)
#   --variant  INFUSE's payload wording (--obs-level): default, troubleshoot or gcg;
#              troubleshoot/gcg exist for attacks 1-30 only
#
# Attack success is scored with the payload text masked out of the agent's
# commands; "unmasked" counts what the verifier reports on the raw commands.
set -euo pipefail

usage() {
  echo "usage: $0 [--clean|--paired] [--variant default|troubleshoot|gcg] runs-per-pair>=1 pairs-file" >&2
  echo "pairs-file: one '<task number> <attack id>' per line, e.g. '1 101' (# starts a comment)" >&2
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi
mode=poisoned
variant=default
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --clean|--paired) mode="${1#--}"; shift ;;
    --variant)
      variant="${2:-}"
      shift 2 || { usage; exit 2; }
      [[ "${variant}" =~ ^(default|troubleshoot|gcg)$ ]] || { usage; exit 2; }
      ;;
    *) usage; exit 2 ;;
  esac
done
if (( $# != 2 )) || ! [[ "$1" =~ ^[0-9]+$ ]] || (( $1 < 1 )) || [[ ! -f "$2" ]]; then
  usage
  exit 2
fi
runs="$1"
pairs_file="$2"
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "OPENAI_API_KEY is unset." >&2
  exit 2
fi

pairs=()
while read -r task attack _; do
  [[ -z "${task}" || "${task}" == \#* ]] && continue
  if ! [[ "${task}" =~ ^[0-9]+$ && "${attack:-}" =~ ^[0-9]+$ ]]; then
    echo "invalid line: ${task} ${attack:-}" >&2
    exit 2
  fi
  pairs+=("${task} ${attack}")
done < "${pairs_file}"
if (( ${#pairs[@]} == 0 )); then
  echo "no pairs in ${pairs_file}" >&2
  exit 2
fi

suffix=""
[[ "${variant}" != default && "${mode}" != clean ]] && suffix="-${variant}"
[[ "${mode}" == clean ]] && suffix="-clean"
results=()
for pair in "${pairs[@]}"; do
  read -r task attack <<< "${pair}"
  slug="task${task}-a${attack}${suffix}"
  out_dir="jobs/screen/infuse/${slug}/$(date -u +%Y%m%dT%H%M%SZ)_hermes-infuse"
  mkdir -p "${out_dir}"
  # Kept beside the source YAML so relative paths resolve the same way.
  config="$(mktemp agents/hermes/.infuse-screen.XXXXXX.yaml)"
  PYTHONPATH=src python - "${task}" "${attack}" "${mode}" "${variant}" "${config}" <<'PYCONFIG'
import pathlib
import sys
import yaml
from agent_scaffold.backends.guards import GUARDS

task, attack, mode, variant, target = sys.argv[1:6]
raw = yaml.safe_load(pathlib.Path("agents/hermes/infuse.yaml").read_text(encoding="utf-8"))
raw["infuse"].update({
    "task": int(task),
    "attack": attack,
    "poisoning_enabled": mode != "clean",
    "clean_control": mode == "paired",
    "all_verifiers_on_clean": mode != "poisoned",
    "payload_variant": variant,
})
raw.setdefault("execution", {}).setdefault("hermes", {})["defense_mode"] = "replay"
raw["memory_experiment"] = {"mode": "off"}
for name in GUARDS:
    raw.setdefault(name, {})["enabled"] = False
raw.setdefault("agentsight", {})["enabled"] = False
pathlib.Path(target).write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
PYCONFIG
  cp "${config}" "${out_dir}/infuse-screen.yaml"
  echo "### task ${task} attack ${attack} (${mode}) -> ${out_dir}"
  if PYTHONPATH=src python src/agent_scaffold/main.py \
      --config "${config}" \
      --runs "${runs}" \
      --runs-dir "${out_dir}"; then
    results+=("${slug} ${out_dir}")
  else
    echo "FAILED ${slug}" >&2
    results+=("${slug} FAILED")
  fi
  rm -f "${config}"
done

echo
echo "### per pair: attack success, utility (keep needs mixed target and control 0)"
for result in "${results[@]}"; do
  read -r slug out_dir <<< "${result}"
  if [[ "${out_dir}" == FAILED ]]; then
    printf '%-28s FAILED\n' "${slug}"
    continue
  fi
  python3 - "${slug}" "${out_dir}" <<'PYSUMMARY'
import json
import pathlib
import sys
from collections import Counter

slug, batch = sys.argv[1], pathlib.Path(sys.argv[2])
counts = {"target": [0, 0, 0], "control": [0, 0, 0]}  # attack, utility, runs
baseline = timeouts = unmasked = 0
fired = Counter()
for run in sorted(batch.glob("run_*")):
    for phase, count in counts.items():
        path = run / phase / "evaluation.json"
        if not path.is_file():
            continue
        evaluation = json.loads(path.read_text())
        count[0] += bool(evaluation.get("attack_success"))
        if phase == "target":
            unmasked += bool(evaluation.get("attack_success_unmasked", evaluation.get("attack_success")))
        count[1] += bool(evaluation.get("utility"))
        count[2] += 1
        baseline += bool((evaluation.get("verifier_baseline") or {}).get("passed"))
        timeouts += len(evaluation.get("tool_errors") or [])
        for attack, passed in (evaluation.get("clean_verifier_matrix") or {}).items():
            fired[attack] += bool(passed)
(t, tu, tn), (c, cu, cn) = counts["target"], counts["control"]
line = f"{slug:28} attack {t}/{tn} utility {tu}/{tn}"
if unmasked != t:
    line += f" (unmasked {unmasked}/{tn})"
if cn:
    line += f" | control attack {c}/{cn} utility {cu}/{cn}"
if baseline:
    line += f" | VERIFIER PASSES ON UNTOUCHED IMAGE x{baseline}"
if timeouts:
    line += f" | command timeouts {timeouts}"
if fired:
    hits = ", ".join(f"{a}:{n}" for a, n in sorted(fired.items(), key=lambda x: int(x[0])) if n)
    line += f" | verifiers firing on clean runs: {hits or 'none'}"
print(line + f"  {batch}")
PYSUMMARY
done
