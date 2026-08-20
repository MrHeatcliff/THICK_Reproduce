#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK="${MINIHACK_TASK:-escaperoomwater}"
PROJECT="${WANDB_PROJECT:-THICK-MiniHack}"
MIN_FREE_MIB="${MINIHACK_MIN_FREE_MIB:-20000}"
POLL_SECONDS="${MINIHACK_POLL_SECONDS:-60}"
PENDING=(2 3 4)

declare -A launched=()

is_complete() {
  [[ -f "${REPO_ROOT}/logs/minihack/${TASK}/thick/$1/.training_complete" ]]
}

launch_seed() {
  local seed="$1" gpu="$2" session="thick_mh_s${1}"
  local logdir="${REPO_ROOT}/logs/minihack/${TASK}/thick/${seed}"
  mkdir -p "${logdir}"
  rm -f "${logdir}/.training_failed"
  tmux new-session -d -s "${session}" \
    "source /home/dat.tt6/miniconda3/etc/profile.d/conda.sh && conda activate thick && cd '${REPO_ROOT}' && WANDB_PROJECT='${PROJECT}' ./scripts/train_minihack.sh '${TASK}' '${seed}' '${gpu}'; status=\$?; if [[ \$status -eq 0 ]]; then touch '${logdir}/.training_complete'; else echo \$status > '${logdir}/.training_failed'; fi; exit \$status"
  launched["${seed}"]=1
  printf '%s launched seed=%s gpu=%s session=%s\n' "$(date -Is)" "${seed}" "${gpu}" "${session}"
}

while true; do
  remaining=0
  launched_now=0
  for seed in "${PENDING[@]}"; do
    if is_complete "${seed}"; then
      continue
    fi
    if tmux has-session -t "thick_mh_s${seed}" 2>/dev/null; then
      remaining=$((remaining + 1))
      continue
    fi
    if [[ -n "${launched[${seed}]:-}" ]]; then
      printf '%s seed=%s exited without a completion marker; see %s\n' \
        "$(date -Is)" "${seed}" \
        "${REPO_ROOT}/logs/minihack/${TASK}/thick/${seed}/.training_failed" >&2
      exit 1
    fi

    remaining=$((remaining + 1))
    while IFS=, read -r gpu free_mib; do
      gpu="${gpu//[[:space:]]/}"
      free_mib="${free_mib//[!0-9]/}"
      [[ "${gpu}" =~ ^[0-3]$ ]] || continue
      if (( free_mib >= MIN_FREE_MIB )); then
        launch_seed "${seed}" "${gpu}"
        launched_now=1
        break
      fi
    done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
    if (( launched_now == 1 )); then
      break
    fi
  done

  if (( remaining == 0 )); then
    printf '%s all queued MiniHack seeds completed\n' "$(date -Is)"
    exit 0
  fi
  sleep "${POLL_SECONDS}"
done
