#!/usr/bin/env bash
set -euo pipefail

TASK="${1:?Usage: train_visualpinpad_pipeline.sh <three|four|five> <gpu>}"
GPU="${2:?Usage: train_visualpinpad_pipeline.sh <three|four|five> <gpu>}"
case "${TASK}" in three|four|five) ;; *) echo "Unsupported task: ${TASK}" >&2; exit 2;; esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_ROOT="${PINPAD_LOG_ROOT:-${REPO_ROOT}/logs/visualpinpad}"
PROJECT="${WANDB_PROJECT:-THICK-VisualPinPad}"
TASK_ROOT="${LOG_ROOT}/${TASK}"
P2E_STEPS="${PINPAD_P2E_STEPS:-500000}"
TRAIN_STEPS="${PINPAD_TRAIN_STEPS:-1000000}"
SEEDS="${PINPAD_SEEDS:-0 1 2 3 4 5 6}"

mkdir -p "${TASK_ROOT}/plan2explore" "${TASK_ROOT}/thick"
cd "${REPO_ROOT}/thick"

# The paper trains two Plan2Explore initializations and retains the one with
# the highest overall training return for replay initialization.
for p2e_seed in 0 1; do
  p2e_dir="${TASK_ROOT}/plan2explore/${p2e_seed}"
  if [[ ! -f "${p2e_dir}/.training_complete" ]]; then
    mkdir -p "${p2e_dir}"
    CUDA_VISIBLE_DEVICES="${GPU}" python train.py \
      --logdir "${p2e_dir}" \
      --configs visualpinpad plan2explore \
      --task "pinpad_${TASK}" \
      --seed "${p2e_seed}" \
      --steps "${P2E_STEPS}" \
      --use_wandb True \
      --wandb.offline "${WANDB_OFFLINE:-False}" \
      --wandb.project "${PROJECT}" \
      --wandb.id "p2e-pinpad-${TASK}-seed${p2e_seed}"
    touch "${p2e_dir}/.training_complete"
  fi
done

selected="$({ python - "${TASK_ROOT}" <<'PY'
import json
import pathlib
import statistics
import sys

root = pathlib.Path(sys.argv[1]) / 'plan2explore'
scores = []
for seed in (0, 1):
  values = []
  with (root / str(seed) / 'metrics.jsonl').open() as handle:
    for line in handle:
      row = json.loads(line)
      if 'train_return' in row:
        values.append(float(row['train_return']))
  if not values:
    raise RuntimeError(f'No train_return for Plan2Explore seed {seed}')
  scores.append((statistics.mean(values), seed))
score, seed = max(scores)
print(seed)
(root / 'selection.txt').write_text(
    '\n'.join(f'seed={item[1]} mean_train_return={item[0]:.9f}'
              for item in sorted(scores, reverse=True)) +
    f'\nselected_seed={seed}\n')
PY
} )"
replay_dir="${TASK_ROOT}/plan2explore/${selected}"
echo "Selected Plan2Explore seed ${selected} for pinpad_${TASK}: ${replay_dir}"

for seed in ${SEEDS}; do
  run_dir="${TASK_ROOT}/thick/${seed}"
  if [[ -f "${run_dir}/.training_complete" ]]; then
    continue
  fi
  mkdir -p "${run_dir}"
  CUDA_VISIBLE_DEVICES="${GPU}" python train_from_replay.py \
    --logdir "${run_dir}" \
    --load_dir "${replay_dir}" \
    --configs thick_pinpad \
    --task "pinpad_${TASK}" \
    --seed "${seed}" \
    --steps "${TRAIN_STEPS}" \
    --use_wandb True \
    --wandb.offline "${WANDB_OFFLINE:-False}" \
    --wandb.project "${PROJECT}" \
    --wandb.id "thick-pinpad-${TASK}-seed${seed}"
  touch "${run_dir}/.training_complete"
done

touch "${TASK_ROOT}/.pipeline_complete"

