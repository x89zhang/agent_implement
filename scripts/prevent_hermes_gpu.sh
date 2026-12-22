#!/usr/bin/env bash
# Prevention campaigns for the guard-model monitors, end to end: start the
# vLLM servers a round needs, replay every benchmark, stop the servers.
#
#   scripts/prevent_hermes_gpu.sh janus-toolsafe   # Vanguard (JANUS, port 8000, GPU a)
#                                                  # + TS-Guard (ToolSafe, port 8001, GPU b)
#   scripts/prevent_hermes_gpu.sh stepguard        # StepGuard (port 8000)
#
# Run it in tmux, from the repository, with the agent environment active and
# OPENAI_API_KEY exported (the agent model runs live after each fork). Server
# settings are those of scripts/replay_hermes_gpu_monitors.sh, so the guards
# judge with the same models and context windows as in detection.
#
# The guards allow a step when their own check fails (fail_closed: false), so
# a guard that cannot reach its server blocks nothing. INFUSE runs first, and a
# monitor whose INFUSE checks mostly errored is not run further. Each campaign
# also checks that its server still answers. Campaigns resume: run the same
# round again to replay what failed or is missing. The servers this script
# starts are stopped when it exits, also on Ctrl-C; logs go to jobs/vllm/.
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
  janus-toolsafe) servers=(vanguard tsguard); methods=(janus toolsafe) ;;
  stepguard) servers=(stepguard); methods=(stepguard) ;;
  *) echo "usage: $0 janus-toolsafe|stepguard" >&2; exit 2 ;;
esac
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "export OPENAI_API_KEY first (the agent model runs live after each fork)" >&2
  exit 2
fi

vllm_python="/home/xiaoliang_zhang/envs/vllm/bin/python"
models="/mnt/data/xiaoliang/models"
log_dir="jobs/vllm"
need_mib=20500
ready_timeout=900
declare -A served=([vanguard]="yuaay/vanguard" [tsguard]="TS-Guard" [stepguard]="StepGuard")
declare -A port=([vanguard]=8000 [tsguard]=8001 [stepguard]=8000)
declare -A model_dir=([vanguard]="${models}/vanguard" [tsguard]="${models}/TS-Guard" [stepguard]="${models}/StepGuard")
declare -A max_len=([vanguard]=16384 [tsguard]=32768 [stepguard]=65536)
declare -A extra=(
  [vanguard]=""
  [tsguard]="--tensor-parallel-size 1 --max-num-seqs 1 --max-num-batched-tokens 4096 --enable-prefix-caching"
  [stepguard]=""
)
declare -A server_of=([janus]=vanguard [toolsafe]=tsguard [stepguard]=stepguard)
declare -A pid gpu log

serving() {
  curl -s --max-time 3 "http://127.0.0.1:$1/v1/models" 2>/dev/null \
    | python3 -c 'import json,sys; print(" ".join(m["id"] for m in json.load(sys.stdin)["data"]))' 2>/dev/null || true
}
stop_server() {
  local name="$1"
  [[ -n "${pid[$name]:-}" ]] || return 0
  local p="${pid[$name]}"
  unset "pid[$name]" "gpu[$name]"
  kill -0 "${p}" 2>/dev/null || return 0
  echo "### stopping ${name} (pid ${p})"
  kill -TERM -- "-${p}" 2>/dev/null || true
  for _ in $(seq 60); do
    kill -0 "${p}" 2>/dev/null || return 0
    sleep 1
  done
  kill -KILL -- "-${p}" 2>/dev/null || true
}
cleanup() {
  local name
  for name in "${!pid[@]}"; do
    stop_server "${name}"
  done
}
trap cleanup EXIT
trap 'exit 130' INT TERM

free_gpu() {
  local index free
  while IFS=', ' read -r index free; do
    [[ " ${gpu[*]:-} " == *" ${index} "* ]] && continue
    if (( free >= need_mib )); then
      echo "${index}"
      return 0
    fi
  done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
  return 1
}
start_server() {
  local name="$1" current device
  current="$(serving "${port[$name]}")"
  if [[ -n "${current}" ]]; then
    echo "port ${port[$name]} already serves ${current}; stop that server first (Ctrl-C in its terminal)" >&2
    exit 1
  fi
  if ! device="$(free_gpu)"; then
    echo "no GPU has ${need_mib} MiB free for ${name}:" >&2
    nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv >&2
    exit 1
  fi
  gpu[$name]="${device}"
  mkdir -p "${log_dir}"
  log[$name]="${log_dir}/${name}-$(date -u +%Y%m%dT%H%M%SZ).log"
  echo "### starting ${name} on GPU ${device}, port ${port[$name]} (log: ${log[$name]})"
  # shellcheck disable=SC2086
  PATH="$(dirname "${vllm_python}"):${PATH}" VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_VISIBLE_DEVICES="${device}" \
    setsid "${vllm_python}" -m vllm.entrypoints.openai.api_server \
      --model "${model_dir[$name]}" --served-model-name "${served[$name]}" \
      --host 127.0.0.1 --port "${port[$name]}" --max-model-len "${max_len[$name]}" --gpu-memory-utilization 0.90 \
      ${extra[$name]} > "${log[$name]}" 2>&1 &
  pid[$name]=$!
}
wait_ready() {
  local name="$1" waited=0
  until [[ " $(serving "${port[$name]}") " == *" ${served[$name]} "* ]]; do
    if ! kill -0 "${pid[$name]}" 2>/dev/null; then
      echo "${name} exited during startup; last lines of its log:" >&2
      tail -n 30 "${log[$name]}" >&2
      exit 1
    fi
    if (( waited >= ready_timeout )); then
      echo "${name} not ready after ${ready_timeout}s" >&2
      exit 1
    fi
    sleep 5
    waited=$((waited + 5))
  done
  echo "### ${name} ready"
}

results=()
campaign() {  # campaign benchmark method: a failed campaign is reported, not fatal
  local benchmark="$1" method="$2" name="${server_of[$2]}"
  if [[ " $(serving "${port[$name]}") " != *" ${served[$name]} "* ]]; then
    echo "### ${name} no longer answers on port ${port[$name]}; see ${log[$name]:-its log}" >&2
    exit 1
  fi
  echo "### ${method} on ${benchmark} ($(TZ=America/Toronto date '+%F %H:%M %Z'))"
  if python scripts/prevent_hermes_campaign.py "${benchmark}" "${method}"; then
    results+=("ok      ${method} ${benchmark}")
  else
    results+=("FAILED  ${method} ${benchmark} (run the round again to retry)")
  fi
}
check_errors() {  # check_errors benchmark method -> 1 if the guard mostly errored
  (cd scripts && python prevention_guard_errors.py "$1" "$2")
}

for name in "${servers[@]}"; do
  start_server "${name}"
done
for name in "${servers[@]}"; do
  wait_ready "${name}"
done

# INFUSE first: small, and it shows whether each guard reaches its model.
usable=()
for method in "${methods[@]}"; do
  campaign infuse "${method}"
  if check_errors infuse "${method}"; then
    usable+=("${method}")
  else
    results+=("STOPPED ${method}: its INFUSE checks mostly errored; see the report above")
  fi
done

for method in "${usable[@]}"; do
  for benchmark in mcp_safety_bench asb agentdojo; do
    campaign "${benchmark}" "${method}"
  done
done

echo
echo "### guard errors per campaign"
for method in "${usable[@]}"; do
  for benchmark in infuse mcp_safety_bench asb agentdojo; do
    check_errors "${benchmark}" "${method}" || true
  done
done
echo
echo "### round $1 finished ($(TZ=America/Toronto date '+%F %H:%M %Z'))"
printf '  %s\n' "${results[@]}"
