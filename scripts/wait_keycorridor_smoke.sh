#!/usr/bin/env bash
set -euo pipefail

METHOD="${1:?usage: $0 METHOD TMUX_SESSION}"
SESSION="${2:?usage: $0 METHOD TMUX_SESSION}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${KEYCORRIDOR_SMOKE_ROOT:-${REPO_ROOT}/logs/smoke/keycorridor_horizon_v2}"

while tmux has-session -t "${SESSION}" 2>/dev/null; do
  sleep 30
done

for length in 4 5 6 7 8 9 10 11; do
  metrics="${ROOT}/keycorridor${length}/${METHOD}/0/metrics.jsonl"
  [[ -s "${metrics}" ]] || { echo "Missing ${metrics}" >&2; exit 1; }
  grep -q '"eval_return"' "${metrics}" || { echo "Missing eval metrics: ${metrics}" >&2; exit 1; }
  grep -q '"model_loss"' "${metrics}" || { echo "Missing train metrics: ${metrics}" >&2; exit 1; }
done

touch "${ROOT}/${METHOD}_PASS"
echo "Validated smoke gate: ${METHOD}"
