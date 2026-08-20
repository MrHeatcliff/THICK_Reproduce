#!/usr/bin/env bash
set -euo pipefail

TASK="${1:?Usage: smoke_visualpinpad_pipeline.sh <three|four|five> <gpu>}"
GPU="${2:?Usage: smoke_visualpinpad_pipeline.sh <three|four|five> <gpu>}"
case "${TASK}" in three|four|five) ;; *) echo "Unsupported task: ${TASK}" >&2; exit 2;; esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${REPO_ROOT}/logs/smoke/visualpinpad/${TASK}"
P2E="${ROOT}/plan2explore"
THICK="${ROOT}/thick"
mkdir -p "${P2E}" "${THICK}"
cd "${REPO_ROOT}/thick"

CUDA_VISIBLE_DEVICES="${GPU}" python train.py \
  --logdir "${P2E}" \
  --configs visualpinpad plan2explore \
  --task "pinpad_${TASK}" --seed 0 \
  --steps 2100 --prefill 2000 --eval_every 100 \
  --video_every 1000000000 --use_wandb False

CUDA_VISIBLE_DEVICES="${GPU}" python train_from_replay.py \
  --logdir "${THICK}" --load_dir "${P2E}" \
  --configs thick_pinpad --task "pinpad_${TASK}" --seed 0 \
  --steps 100 --prefill 1000 --eval_every 100 \
  --video_every 1000000000 --use_wandb False

touch "${ROOT}/PASS"
