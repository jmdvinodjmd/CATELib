#!/usr/bin/env bash
# Same CATELib components and settings as analysis.ipynb. Each call saves plots.
set -euo pipefail
cd "$(dirname "$0")/../.."
PROFILE="${PROFILE:-paper}"
uv run python -m catelib.run --config analyses/holistic_modelling/config.json --profile "$PROFILE" --dataset synthetic --method A
uv run python -m catelib.run --config analyses/holistic_modelling/config.json --profile "$PROFILE" --dataset synthetic --method B
# Real benchmark files must match the supplement; see README for paths/schema.
if [[ "${INCLUDE_BENCHMARKS:-0}" == "1" ]]; then
  uv run python -m catelib.run --config analyses/holistic_modelling/config.json --profile "$PROFILE" --dataset ihdp --method A
  uv run python -m catelib.run --config analyses/holistic_modelling/config.json --profile "$PROFILE" --dataset ihdp --method B
  uv run python -m catelib.run --config analyses/holistic_modelling/config.json --profile "$PROFILE" --dataset acic --method A
  uv run python -m catelib.run --config analyses/holistic_modelling/config.json --profile "$PROFILE" --dataset acic --method B
fi
