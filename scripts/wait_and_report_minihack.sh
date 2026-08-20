#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSIONS=(thick_mh_scheduler thick_mh_s0 thick_mh_s1 thick_mh_s2 thick_mh_s3 thick_mh_s4)

while true; do
  active=0
  for session in "${SESSIONS[@]}"; do
    if tmux has-session -t "${session}" 2>/dev/null; then
      active=$((active + 1))
    fi
  done
  queued_complete=1
  for seed in 2 3 4; do
    if [[ ! -f "${REPO_ROOT}/logs/minihack/escaperoomwater/thick/${seed}/.training_complete" ]]; then
      queued_complete=0
    fi
  done
  if [[ "${active}" -eq 0 && "${queued_complete}" -eq 1 ]]; then
    break
  fi
  sleep 60
done

cd "${REPO_ROOT}"
exec python scripts/report_minihack.py --task escaperoomwater --seeds 0,1,2,3,4
