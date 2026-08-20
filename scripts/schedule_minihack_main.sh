#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SMOKE_ROOT="${MINIHACK_MAIN_SMOKE_ROOT:-${REPO_ROOT}/logs/smoke/minihack_main_v1}"
LOG_ROOT="${THICK_LOG_ROOT:-${REPO_ROOT}/logs/minihack}"
MIN_FREE_MIB="${MINIHACK_MIN_FREE_MIB:-20000}"
POLL_SECONDS="${MINIHACK_POLL_SECONDS:-60}"
GPU_MAX="${MINIHACK_GPU_MAX:-3}"
TASKS=(watercrossing_ring keyroomfixed5 miniwod river)
SEEDS=(0 1 2 3 4)
declare -A GPU_SESSION=()

echo "Waiting for MiniHack smoke gates: ${TASKS[*]}"
while true; do
  ready=1
  for task in "${TASKS[@]}"; do
    [[ -f "${SMOKE_ROOT}/${task}_PASS" ]] || ready=0
  done
  (( ready == 1 )) && break
  sleep "${POLL_SECONDS}"
done
echo "Smoke gates passed; starting THICK MiniHack main-task queue."

while true; do
  for gpu in "${!GPU_SESSION[@]}"; do
    if ! tmux has-session -t "${GPU_SESSION[${gpu}]}" 2>/dev/null; then
      unset 'GPU_SESSION[$gpu]'
    fi
  done
  pending=0
  launched=0
  for task in "${TASKS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      logdir="${LOG_ROOT}/${task}/thick/${seed}"
      session="mh_${task}_s${seed}"
      [[ -f "${logdir}/.training_complete" ]] && continue
      pending=$((pending + 1))
      tmux has-session -t "${session}" 2>/dev/null && continue
      if [[ -f "${logdir}/.training_failed" ]]; then
        echo "Run failed and requires inspection: ${logdir}" >&2
        exit 1
      fi
      while IFS=, read -r gpu free_mib; do
        gpu="${gpu//[[:space:]]/}"
        free_mib="${free_mib//[!0-9]/}"
        [[ "${gpu}" =~ ^[0-9]+$ ]] || continue
        (( gpu <= GPU_MAX )) || continue
        [[ -z "${GPU_SESSION[${gpu}]:-}" ]] || continue
        (( free_mib >= MIN_FREE_MIB )) || continue
        mkdir -p "${logdir}"
        tmux new-session -d -s "${session}" \
          "source /home/dat.tt6/miniconda3/etc/profile.d/conda.sh && conda activate thick && cd '${REPO_ROOT}' && THICK_LOG_ROOT='${LOG_ROOT}' ./scripts/train_minihack.sh '${task}' '${seed}' '${gpu}' 1e6; code=\$?; if [[ \$code -eq 0 ]]; then touch '${logdir}/.training_complete'; else echo \$code > '${logdir}/.training_failed'; fi; exit \$code"
        GPU_SESSION["${gpu}"]="${session}"
        echo "$(date -Is) launched task=${task} seed=${seed} gpu=${gpu}"
        launched=1
        break
      done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
      (( launched == 1 )) && break 2
    done
  done
  if (( pending == 0 )); then
    echo "All THICK MiniHack main-task runs completed."
    exit 0
  fi
  sleep "${POLL_SECONDS}"
done
