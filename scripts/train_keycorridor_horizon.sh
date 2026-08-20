#!/usr/bin/env bash
set -euo pipefail

METHOD="${1:?usage: $0 METHOD CORRIDOR_LENGTH SEED GPU [STEPS]}"
LENGTH="${2:?usage: $0 METHOD CORRIDOR_LENGTH SEED GPU [STEPS]}"
SEED="${3:?usage: $0 METHOD CORRIDOR_LENGTH SEED GPU [STEPS]}"
GPU="${4:?usage: $0 METHOD CORRIDOR_LENGTH SEED GPU [STEPS]}"
STEPS="${5:-500000}"

[[ "${LENGTH}" =~ ^(4|5|6|7|8|9|10|11)$ ]] || { echo "Unsupported corridor length: ${LENGTH}" >&2; exit 2; }
[[ "${SEED}" =~ ^[0-4]$ ]] || { echo "Seed must be in [0, 4]: ${SEED}" >&2; exit 2; }
GPU_MAX="${KEYCORRIDOR_GPU_MAX:-3}"
[[ "${GPU}" =~ ^[0-9]+$ ]] && (( GPU >= 0 && GPU <= GPU_MAX )) || {
  echo "GPU must be in [0, ${GPU_MAX}]: ${GPU}" >&2
  exit 2
}

case "${METHOD}" in
  dreamerv2)
    CONFIGS=(minihack)
    EXTRA_ARGS=()
    ;;
  thick)
    CONFIGS=(thick_minihack)
    EXTRA_ARGS=(--loss_scales.ctxt_sparsity 1)
    ;;
  htpwm)
    if ! grep -q '^htp_minihack:' "$(dirname "$0")/../thick/configs.yaml"; then
      echo "HTP-WM is not implemented: missing htp_minihack config." >&2
      exit 3
    fi
    CONFIGS=(htp_minihack)
    EXTRA_ARGS=()
    ;;
  *)
    echo "Unknown method: ${METHOD} (expected dreamerv2, thick, or htpwm)" >&2
    exit 2
    ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_ROOT="${KEYCORRIDOR_LOG_ROOT:-${REPO_ROOT}/logs/minihack/keycorridor_horizon}"
LOGDIR="${LOG_ROOT}/keycorridor${LENGTH}/${METHOD}/${SEED}"
PROJECT="${WANDB_PROJECT:-THICK-KeyCorridor-Horizon}"
RUN_NAME="${METHOD}-keycorridor${LENGTH}-seed${SEED}"
USE_WANDB="${USE_WANDB:-True}"
WANDB_OFFLINE="${WANDB_OFFLINE:-False}"

mkdir -p "${LOGDIR}"
cd "${REPO_ROOT}/thick"
CUDA_VISIBLE_DEVICES="${GPU}" exec python train.py \
  --logdir "${LOGDIR}" \
  --configs "${CONFIGS[@]}" \
  --task "Minihack_keycorridor${LENGTH}" \
  --seed "${SEED}" \
  --steps "${STEPS}" \
  --use_wandb "${USE_WANDB}" \
  --wandb.offline "${WANDB_OFFLINE}" \
  --wandb.project "${PROJECT}" \
  --wandb.id "${RUN_NAME}" \
  "${EXTRA_ARGS[@]}" \
  ${KEYCORRIDOR_EXTRA_ARGS:-}
