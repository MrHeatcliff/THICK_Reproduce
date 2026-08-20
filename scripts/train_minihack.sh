#!/usr/bin/env bash
set -euo pipefail

TASK="${1:-escaperoomwater}"
SEED="${2:-0}"
GPU="${3:-2}"
STEPS="${4:-1e6}"
PROJECT="${WANDB_PROJECT:-THICK-MiniHack}"
RUN_NAME="thick-${TASK}-seed${SEED}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGDIR="${THICK_LOG_ROOT:-${REPO_ROOT}/logs/minihack}/${TASK}/thick/${SEED}"

EXTRA_ARGS=()
if [[ "${TASK}" == keycorridor* ]]; then
  EXTRA_ARGS+=(--loss_scales.ctxt_sparsity 1)
fi

cd "${REPO_ROOT}/thick"
CUDA_VISIBLE_DEVICES="${GPU}" exec python train.py \
  --logdir "${LOGDIR}" \
  --configs thick_minihack \
  --task "Minihack_${TASK}" \
  --seed "${SEED}" \
  --steps "${STEPS}" \
  --use_wandb "${USE_WANDB:-True}" \
  --wandb.offline "${WANDB_OFFLINE:-False}" \
  --wandb.project "${PROJECT}" \
  --wandb.id "${RUN_NAME}" \
  "${EXTRA_ARGS[@]}" \
  ${MINIHACK_EXTRA_ARGS:-}
