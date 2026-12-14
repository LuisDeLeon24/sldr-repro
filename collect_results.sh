#!/usr/bin/env bash
# Pull reports, logs and environment from the Modal Volume into results/, logs/, environment/.
# Never copies checkpoints or raw model answers: Llama Guard files are reduced to (index, safe/unsafe).
#   bash collect_results.sh full|smoke
set -euo pipefail
cd "$(dirname "$0")"
mode="${1:-full}"
MODAL="${MODAL:-modal}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
for sub in report layers modal_logs logs env llama_guard; do
    "$MODAL" volume get sldr-cache "runs/$mode/$sub" "$tmp/$sub" --force >/dev/null 2>&1 || echo "[collect] (no runs/$mode/$sub yet)"
done
mkdir -p results logs/"$mode" environment/"$mode"
if [[ -d "$tmp/report" ]]; then cp "$tmp"/report/*.json "$tmp"/report/*.md results/ 2>/dev/null || true; fi
if [[ -f "$tmp/layers/llama31.json" && "$mode" == full ]]; then cp "$tmp/layers/llama31.json" results/layers_llama31.json; fi
if [[ -d "$tmp/modal_logs" ]]; then cp -r "$tmp/modal_logs" "logs/$mode/"; fi
if [[ -d "$tmp/logs" ]]; then cp -r "$tmp/logs" "logs/$mode/upstream"; fi
if [[ -d "$tmp/env" ]]; then cp -r "$tmp/env/." "environment/$mode/"; fi
python3 - "$tmp/llama_guard" "results/per_prompt_$mode" <<'PY'
import json, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if not src.is_dir():
    sys.exit(0)
for f in src.rglob("*.json"):
    out = dst / f.relative_to(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(f.read_text())
    if f.name == "summary.json":
        out.write_text(json.dumps(data, indent=2))
    else:  # drop prompts and answers, keep only the judge label per index
        out.write_text(json.dumps([{"i": i, "score": x.get("score")} for i, x in enumerate(data)]))
print(f"[collect] per-prompt labels -> {dst}")
PY
if grep -rIlE 'hf_[A-Za-z0-9]{30,}|/home/[a-z]|/Users/[A-Za-z]' results logs environment; then
    echo "[collect] WARNING: possible token/home path in the files above; scrub before publish.sh"; exit 1
fi
echo "[collect] done: results/, logs/$mode/, environment/$mode/"
