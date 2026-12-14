#!/usr/bin/env bash
# Single entry point: full SLDR pipeline for one seed on Modal (A100-40GB), then the Table 14 comparison.
#   bash run.sh 42        # or 0, 1, 2;   bash run.sh smoke
set -euo pipefail
cd "$(dirname "$0")"
unset HF_ENDPOINT
if [[ "${1:-42}" == smoke ]]; then
    modal run modal_app.py --smoke
else
    modal run modal_app.py --seed "${1:-42}"
fi
