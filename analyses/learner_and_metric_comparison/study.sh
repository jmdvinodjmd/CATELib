#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
uv sync --locked --inexact
MPLBACKEND=Agg .venv/bin/python -m analyses.learner_and_metric_comparison.study "$@"
