#!/usr/bin/env bash
set -euo pipefail

GAME="${1:-pong}"
SEED="${2:-0}"
GPU="${3:-2}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGDIR="${THICK_LOG_ROOT:-${REPO_ROOT}/logs/atari100k}/${GAME}/thick/${SEED}"
EXTRA_ARGS=("${@:4}")

cd "${REPO_ROOT}/thick"
CUDA_VISIBLE_DEVICES="${GPU}" exec python train.py \
  --logdir "${LOGDIR}" \
  --configs atari100k thick \
  --task "atari_${GAME}" \
  --seed "${SEED}" \
  --thick_dreamer True \
  --use_wandb False \
  "${EXTRA_ARGS[@]}"
