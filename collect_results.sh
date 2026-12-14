#!/usr/bin/env bash
# Pull results, logs and environment of a run from the PRIVATE dataset Liszt2/sldr-repro-runs (written by hf_job.py).
# The dataset never holds checkpoints, prompts or model answers: Llama Guard files are already reduced to (index, safe/unsafe).
#   bash collect_results.sh full|smoke      (needs HF_TOKEN)
set -euo pipefail
cd "$(dirname "$0")"
unset HF_ENDPOINT
mode="${1:-full}"
PY="${PYTHON:-python3}"
: "${HF_TOKEN:?HF_TOKEN missing}"
run="results/run-$mode"
mkdir -p "$run" logs/"$mode" environment/"$mode"
"$PY" - "$mode" "$run" <<'PY'
import sys
from huggingface_hub import snapshot_download
mode, dst = sys.argv[1], sys.argv[2]
snapshot_download("Liszt2/sldr-repro-runs", repo_type="dataset", allow_patterns=[f"{mode}/*"], local_dir=dst + "/_dl")
PY
src="$run/_dl/$mode"
[[ -d "$src" ]] || { echo "[collect] nothing in the dataset under $mode/ yet"; exit 1; }
for d in downstream llama_guard layers report; do
    if [[ -d "$src/$d" ]]; then mkdir -p "$run/$d"; cp -r "$src/$d/." "$run/$d/"; fi
done
if [[ -d "$src/report" ]]; then cp "$src"/report/*.json "$src"/report/*.md results/ 2>/dev/null || true; fi
if [[ "$mode" == full && -f "$src/layers/llama31.json" ]]; then cp "$src/layers/llama31.json" results/layers_llama31.json; fi
if [[ -d "$src/llama_guard" ]]; then mkdir -p "results/per_prompt_$mode"; cp -r "$src/llama_guard/." "results/per_prompt_$mode/"; fi
if [[ -d "$src/hf_logs" ]]; then cp -r "$src/hf_logs" "logs/$mode/"; fi
if [[ -d "$src/logs" ]]; then cp -r "$src/logs" "logs/$mode/upstream"; fi
if [[ -d "$src/env" ]]; then cp -r "$src/env/." "environment/$mode/"; fi
rm -rf "$run/_dl"
if grep -rIlE 'hf_[A-Za-z0-9]{30,}|/home/[a-z]|/Users/[A-Za-z]' results logs environment; then
    echo "[collect] WARNING: possible token/home path in the files above; scrub before publish.sh"; exit 1
fi
echo "[collect] done: results/ (run-$mode for compare_table14.py --run-dir), logs/$mode/, environment/$mode/"
