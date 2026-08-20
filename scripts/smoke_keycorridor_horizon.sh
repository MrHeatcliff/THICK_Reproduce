#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SMOKE_ROOT="${SMOKE_ROOT:-${REPO_ROOT}/logs/smoke/keycorridor_horizon}"
read -r -a METHODS <<< "${SMOKE_METHODS:-dreamerv2 thick htpwm}"
LENGTHS=(4 5 6 7 8 9 10 11)

for method in "${METHODS[@]}"; do
  if [[ "${method}" == htpwm ]] && ! grep -q '^htp_minihack:' "${REPO_ROOT}/thick/configs.yaml"; then
    echo 'Cannot smoke-test HTP-WM: missing htp_minihack implementation/config.' >&2
    exit 3
  fi
  for length in "${LENGTHS[@]}"; do
    echo "SMOKE method=${method} length=${length}"
    KEYCORRIDOR_LOG_ROOT="${SMOKE_ROOT}" \
    USE_WANDB=False WANDB_OFFLINE=True \
    KEYCORRIDOR_EXTRA_ARGS='--prefill 100 --dataset.length 20 --replay.minlen 20 --replay.maxlen 20 --eval_every 100 --log_every 50 --video_every 0' \
      "${REPO_ROOT}/scripts/train_keycorridor_horizon.sh" \
      "${method}" "${length}" 0 "${SMOKE_GPU:-0}" 250
    metrics="${SMOKE_ROOT}/keycorridor${length}/${method}/0/metrics.jsonl"
    [[ -s "${metrics}" ]] || { echo "Missing smoke metrics: ${metrics}" >&2; exit 1; }
    grep -q '"eval_return"' "${metrics}" || { echo "Missing evaluation metrics: ${metrics}" >&2; exit 1; }
  done
  touch "${SMOKE_ROOT}/${method}_PASS"
done

if [[ -f "${SMOKE_ROOT}/dreamerv2_PASS" && -f "${SMOKE_ROOT}/thick_PASS" && -f "${SMOKE_ROOT}/htpwm_PASS" ]]; then
  touch "${SMOKE_ROOT}/ALL_METHODS_PASS"
fi
echo "Requested KeyCorridor horizon smoke tests passed: ${METHODS[*]}"
