#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
MPLBACKEND=Agg uv run python -m analyses.metric_comparison.study "$@"
