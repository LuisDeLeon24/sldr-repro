#!/usr/bin/env bash
# Modal side: secret, smoke, then a detached full seed. Needs MODAL_TOKEN_ID, MODAL_TOKEN_SECRET (and HF_TOKEN for the secret).
#   bash run_experiments.sh smoke      # creates/updates the secret, then smoke (attached, ~0.3-0.5 h)
#   bash run_experiments.sh seed 42    # detached full seed
set -euo pipefail
cd "$(dirname "$0")"
unset HF_ENDPOINT
: "${MODAL_TOKEN_ID:?missing}" "${MODAL_TOKEN_SECRET:?missing}"
MODAL="${MODAL:-modal}"
mkdir -p logs
ts() { date -u +%Y%m%dT%H%M%SZ; }
case "${1:-}" in
    secret)
        : "${HF_TOKEN:?missing}"
        "$MODAL" secret create huggingface HF_TOKEN="$HF_TOKEN" --force >/dev/null && echo "secret huggingface ok" ;;
    smoke)
        "$0" secret
        "$MODAL" run modal_app.py --smoke 2>&1 | tee "logs/modal_smoke_$(ts).log" ;;
    seed)
        seed="${2:?seed}"
        "$MODAL" run --detach modal_app.py --seed "$seed" --skip-download 2>&1 | tee "logs/modal_seed${seed}_$(ts).log" ;;
    *) echo "usage: $0 secret|smoke|seed <0|1|2|42>"; exit 2 ;;
esac
