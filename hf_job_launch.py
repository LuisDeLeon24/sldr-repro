"""Launch the SLDR pipeline as a Hugging Face Job on a100-large (billed to the HF_TOKEN's namespace).

  python hf_job_launch.py --dry-run --smoke     # prints the plan and max cost, creates/launches nothing
  python hf_job_launch.py --smoke               # job timeout 45 min  -> max USD 1.88
  python hf_job_launch.py --seed 42             # job timeout 3 h     -> max USD 7.50

HF_TOKEN is passed as a job SECRET (never in env/args/logs). Code goes to the private dataset Liszt2/sldr-repro-runs
under code/; results come back under smoke/ or full/ (see hf_job.py). Never uses a mirror.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS_REPO = os.environ.get("SLDR_RUNS_REPO", "Liszt2/sldr-repro-runs")
FLAVORS = {"a100-large": 2.50, "rtx-pro-6000": 2.75, "h200": 5.00}  # USD/h, /api/jobs/hardware 2026-12-14
TIMEOUT = {"smoke": ("45m", 0.75), "full": ("3h", 3.0)}
CODE_FILES = ["hf_job.py", "compare_table14.py", "patches/harness-overrides.patch"]
IMAGE = "python:3.12"  # upstream asks for Python 3.12; pip wheels bring the CUDA libs, the Job host brings the driver


def main() -> None:
    os.environ.pop("HF_ENDPOINT", None)
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--seed", type=int, choices=[0, 1, 2, 42])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--namespace", default="Liszt2")
    ap.add_argument("--flavor", choices=sorted(FLAVORS), default="a100-large")
    ap.add_argument("--timeout", help="override job timeout, e.g. 2h")
    args = ap.parse_args()
    mode = "smoke" if args.smoke else "full"
    seed = 42 if args.smoke else args.seed
    timeout, hours = TIMEOUT[mode]
    if args.timeout:
        timeout = args.timeout
        hours = float(timeout[:-1]) * {"m": 1 / 60, "h": 1.0}[timeout[-1]]
    FLAVOR, USD_PER_H = args.flavor, FLAVORS[args.flavor]
    command = ["bash", "-c",
               "set -e; pip install -q -U huggingface_hub && python -c \""
               f"from huggingface_hub import snapshot_download as s; s('{RUNS_REPO}', repo_type='dataset', "
               "allow_patterns=['code/*'], local_dir='/work')\" && "
               f"python /work/code/hf_job.py --mode {mode} --seed {seed}"]
    print(f"[plan] image={IMAGE} flavor={FLAVOR} (USD {USD_PER_H}/h) mode={mode} seed={seed} timeout={timeout} "
          f"=> max cost USD {hours * USD_PER_H:.2f}; secrets=HF_TOKEN; results -> dataset {RUNS_REPO}/{mode}/")
    print(f"[plan] code files uploaded to {RUNS_REPO}/code/: {CODE_FILES}")
    if args.dry_run:
        print("[dry-run] nothing created, nothing launched")
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN missing in the environment")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(RUNS_REPO, repo_type="dataset", private=True, exist_ok=True)
    assert api.dataset_info(RUNS_REPO).private, "runs dataset must be private"
    for f in CODE_FILES:
        api.upload_file(path_or_fileobj=str(HERE / f), path_in_repo=f"code/{f}", repo_id=RUNS_REPO, repo_type="dataset")
    job = api.run_job(image=IMAGE, command=command, secrets={"HF_TOKEN": token}, flavor=FLAVOR, timeout=timeout,
                      namespace=args.namespace, name=f"sldr-{mode}-seed{seed}",
                      env={"SLDR_FLAVOR": FLAVOR},
                      labels={"project": "sldr-repro", "mode": mode, "seed": str(seed), "flavor": FLAVOR})
    print(f"[launched] job id: {job.id}\n[launched] url: {job.url}")


if __name__ == "__main__":
    main()
