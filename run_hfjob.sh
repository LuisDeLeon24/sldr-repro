#!/usr/bin/env bash
# HF Jobs wrapper (needs HF_TOKEN with job.write/job.read on Liszt2 and write access to Liszt2/sldr-repro-runs).
#   bash run_hfjob.sh check        # GET /api/jobs/Liszt2 -> OK or the HTTP error (free)
#   bash run_hfjob.sh dry smoke    # plan only (or: dry seed 42)
#   bash run_hfjob.sh smoke        # launch smoke (timeout 45 min)
#   bash run_hfjob.sh seed 42      # launch a full seed (timeout 3 h)
#   bash run_hfjob.sh logs <job_id>
set -euo pipefail
cd "$(dirname "$0")"
unset HF_ENDPOINT
PY="${PYTHON:-python3}"
: "${HF_TOKEN:?HF_TOKEN missing}"
case "${1:-}" in
    check) "$PY" hf_jobs_check.py ;;
    dry)
        if [[ "${2:-smoke}" == smoke ]]; then "$PY" hf_job_launch.py --dry-run --smoke
        else "$PY" hf_job_launch.py --dry-run --seed "${3:?seed}"; fi ;;
    smoke) "$PY" hf_jobs_check.py && "$PY" hf_job_launch.py --smoke ;;
    seed)  "$PY" hf_jobs_check.py && "$PY" hf_job_launch.py --seed "${2:?seed}" ;;
    logs)  hf jobs logs "${2:?job id}" --namespace Liszt2 ;;
    *) echo "usage: $0 check | dry smoke|seed <n> | smoke | seed <n> | logs <id>"; exit 2 ;;
esac
