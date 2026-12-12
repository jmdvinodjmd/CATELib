#!/usr/bin/env bash
# Install the dependency lock and register a notebook kernel inside this .venv.
set -euo pipefail
cd "$(dirname "$0")/../.."
uv sync --locked --extra notebooks

.venv/bin/python -m ipykernel install --sys-prefix --name catelib --display-name "Python (CATELib)"
