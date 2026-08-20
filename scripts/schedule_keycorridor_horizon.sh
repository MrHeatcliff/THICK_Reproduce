#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SMOKE_ROOT="${KEYCORRIDOR_SMOKE_ROOT:-${REPO_ROOT}/logs/smoke/keycorridor_horizon_v2}"
LOG_ROOT="${KEYCORRIDOR_LOG_ROOT:-${REPO_ROOT}/logs/minihack/keycorridor_horizon}"
MIN_FREE_MIB="${KEYCORRIDOR_MIN_FREE_MIB:-20000}"
POLL_SECONDS="${KEYCORRIDOR_POLL_SECONDS:-60}"
GPU_MAX="${KEYCORRIDOR_GPU_MAX:-3}"
read -r -a METHODS <<< "${KEYCORRIDOR_METHODS:-dreamerv2 thick}"
LENGTHS=(4 5 6 7 8 9 10 11)
SEEDS=(0 1 2 3 4)
declare -A GPU_SESSION=()
IFS=',' read -r -a PREASSIGNED <<< "${KEYCORRIDOR_RESERVED_GPUS:-}"
for assignment in "${PREASSIGNED[@]}"; do
  [[ -n "${assignment}" ]] || continue
  gpu="${assignment%%:*}"
  session="${assignment#*:}"
  if tmux has-session -t "${session}" 2>/dev/null; then
    GPU_SESSION["${gpu}"]="${session}"
  fi
done

echo "Waiting for smoke gates in ${SMOKE_ROOT}: ${METHODS[*]}"
while true; do
  smoke_ready=1
  for method in "${METHODS[@]}"; do
    [[ -f "${SMOKE_ROOT}/${method}_PASS" ]] || smoke_ready=0
  done
  (( smoke_ready == 1 )) && break
  sleep "${POLL_SECONDS}"
done
echo "All requested smoke gates passed; starting full sweep."

while true; do
  for gpu in "${!GPU_SESSION[@]}"; do
    if ! tmux has-session -t "${GPU_SESSION[${gpu}]}" 2>/dev/null; then
      unset 'GPU_SESSION[$gpu]'
    fi
  done
  pending=0
  launched=0
  for method in "${METHODS[@]}"; do
    for length in "${LENGTHS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        logdir="${LOG_ROOT}/keycorridor${length}/${method}/${seed}"
        session="kc_${method}_l${length}_s${seed}"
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
            "source /home/dat.tt6/miniconda3/etc/profile.d/conda.sh && conda activate thick && cd '${REPO_ROOT}' && KEYCORRIDOR_GPU_MAX='${GPU_MAX}' KEYCORRIDOR_LOG_ROOT='${LOG_ROOT}' ./scripts/train_keycorridor_horizon.sh '${method}' '${length}' '${seed}' '${gpu}' 500000; code=\$?; if [[ \$code -eq 0 ]]; then touch '${logdir}/.training_complete'; else echo \$code > '${logdir}/.training_failed'; fi; exit \$code"
          echo "$(date -Is) launched method=${method} length=${length} seed=${seed} gpu=${gpu}"
          GPU_SESSION["${gpu}"]="${session}"
          launched=1
          break
        done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
        (( launched == 1 )) && break 3
      done
    done
  done

  if (( pending == 0 )); then
    cd "${REPO_ROOT}"
    exec python scripts/report_keycorridor_horizon.py --root "${LOG_ROOT}" \
      --methods "$(IFS=,; echo "${METHODS[*]}")"
  fi
  sleep "${POLL_SECONDS}"
done
