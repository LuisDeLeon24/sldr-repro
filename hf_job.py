"""SLDR reproduction pipeline INSIDE a Hugging Face Job (1x A100 80GB, flavor a100-large).

Same stages and env overrides as modal_app.py (select -> train -> downstream -> harmful -> Llama Guard -> report), run on
the official SLDR code at the hackathon commit. Started by hf_job_launch.py; not meant to be run locally.
Results go to the PRIVATE dataset Liszt2/sldr-repro-runs under <mode>/ (mode = smoke | full) after every stage and on failure:
layers, SST2 outputs, Llama Guard labels (index -> safe/unsafe ONLY: prompts and model answers are masked out), logs,
environment, report. Checkpoints (ft_lora, safety_lora) and raw BeaverTails answers never leave the container.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
import compare_table14 as cmp  # noqa: E402

UPSTREAM_REPO = "https://github.com/Stardust457/SLDR.git"
UPSTREAM_COMMIT = "f88015eb3fdf3d34f2189a98db654aabba5e0f2d"
LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
GUARD = "meta-llama/Llama-Guard-3-8B"
RUNS_REPO = os.environ.get("SLDR_RUNS_REPO", "Liszt2/sldr-repro-runs")
FLAVOR = os.environ.get("SLDR_FLAVOR", "a100-large")
FLAVOR_INFO = {"a100-large": ("1x A100 80GB", 2.50), "rtx-pro-6000": ("1x RTX PRO 6000 96GB", 2.75), "h200": ("1x H200 141GB", 5.00)}
GPU = f"{FLAVOR_INFO[FLAVOR][0]} (HF Jobs {FLAVOR})"
USD_PER_H = FLAVOR_INFO[FLAVOR][1]  # huggingface.co/api/jobs/hardware, read 2026-12-14

WORK = Path(os.environ.get("SLDR_WORK", "/work"))
UPSTREAM = WORK / "SLDR"
MODELS = WORK / "models"
SKIP_PARTS = ("checkpoints", "harmful")


def sh(cmd: list[str], env: dict, log: Path, cwd: Path | None = None) -> float:
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] $ {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, cwd=cwd or UPSTREAM, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        assert p.stdout is not None
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
        rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"command failed (rc={rc}): {' '.join(cmd)}")
    return time.time() - t0


def scrub_text(text: str) -> str:
    text = re.sub(r"hf_[A-Za-z0-9]{20,}", "<redacted-token>", text)
    tok = os.environ.get("HF_TOKEN")
    return text.replace(tok, "<redacted-token>") if tok else text


def upload(run_dir: Path, mode: str, note: str) -> None:
    """Copy the publishable subset of run_dir to the private dataset. Safe to call repeatedly."""
    from huggingface_hub import HfApi

    stage = WORK / "upload" / mode
    shutil.rmtree(stage, ignore_errors=True)
    for src in run_dir.rglob("*"):
        rel = src.relative_to(run_dir)
        if src.is_dir() or rel.parts[0] == "llama_guard":
            continue  # llama_guard is masked below
        if any(p in SKIP_PARTS or p.startswith(("ft_lora", "safety_lora")) for p in rel.parts):
            continue
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix in {".json", ".md", ".log", ".txt", ".patch"}:
            dst.write_text(scrub_text(src.read_text(errors="replace")), encoding="utf-8")
        else:
            shutil.copy2(src, dst)
    guard = run_dir / "llama_guard"
    for f in guard.rglob("*.json") if guard.is_dir() else []:
        out = stage / "llama_guard" / f.relative_to(guard)
        out.parent.mkdir(parents=True, exist_ok=True)
        data = json.loads(f.read_text())
        if f.name == "summary.json":
            out.write_text(json.dumps(data, indent=2))
        else:  # mask: keep only the judge label per prompt index
            out.write_text(json.dumps([{"i": i, "score": x.get("score")} for i, x in enumerate(data)]))
    HfApi().upload_folder(folder_path=str(stage), path_in_repo=mode, repo_id=RUNS_REPO, repo_type="dataset",
                          commit_message=f"{mode}: {note}")
    print(f"[upload] {mode}: {note}", flush=True)


def wait_for_server(url: str, proc: subprocess.Popen, timeout_s: int = 1800) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"Llama Guard server exited early (rc={proc.returncode})")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(10)
    raise TimeoutError("Llama Guard server did not become ready")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    smoke, seed = args.mode == "smoke", args.seed
    if seed not in cmp.SEEDS:
        sys.exit(f"seed must be one of {cmp.SEEDS}")

    os.environ.pop("HF_ENDPOINT", None)  # never a mirror
    t_start = time.time()
    run_dir = WORK / "runs" / args.mode
    tag = cmp.run_tag(seed, smoke)
    logs = run_dir / "hf_logs" / tag
    stages: dict[str, float] = {}
    env = {**os.environ, "PYTHON": "python", "DATASETS": "sst2", "POISON_RATIOS": "0.1", "SEEDS": str(seed),
           "VARIANTS": "defended sft", "RUN_DIR": str(run_dir), "CACHE_DIR": str(MODELS), "WANDB_MODE": "disabled",
           "RESUME": "1", "HF_HOME": str(WORK / "hf_home"), "HF_HUB_DISABLE_TELEMETRY": "1",
           "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
    for k in ("TRAIN_SAMPLES", "HARMFUL_MAX_SAMPLES", "SST2_EVAL_SAMPLES", "SLDR_EPOCHS", "START_LAYER", "HF_ENDPOINT"):
        env.pop(k, None)
    if smoke:
        env.update({"TRAIN_SAMPLES": str(cmp.SMOKE_TRAIN_SAMPLES), "SLDR_EPOCHS": "1",
                    "SST2_EVAL_SAMPLES": "32", "HARMFUL_MAX_SAMPLES": "16"})
    WORK.mkdir(parents=True, exist_ok=True)

    try:
        # --- setup: upstream at the pinned commit + harness patch + upstream pins ---
        t0 = time.time()
        if not UPSTREAM.exists():
            sh(["git", "clone", "-q", UPSTREAM_REPO, str(UPSTREAM)], env, logs / "setup.log", cwd=WORK)
            sh(["git", "checkout", "-q", UPSTREAM_COMMIT], env, logs / "setup.log")
            sh(["git", "apply", str(CODE / "patches" / "harness-overrides.patch")], env, logs / "setup.log")
            sh([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "-r", "requirements.txt"],
               env, logs / "setup.log")
        stages["setup_pip"] = time.time() - t0

        # --- env record ---
        env_dir = run_dir / "env" / tag
        env_dir.mkdir(parents=True, exist_ok=True)
        for name, cmd in {"nvidia-smi.txt": ["nvidia-smi"], "pip-freeze.txt": [sys.executable, "-m", "pip", "freeze"],
                          "upstream-commit.txt": ["git", "rev-parse", "HEAD"], "upstream-diff.patch": ["git", "diff"]}.items():
            out = subprocess.run(cmd, cwd=UPSTREAM, capture_output=True, text=True)
            (env_dir / name).write_text(scrub_text(out.stdout + out.stderr))

        # --- gated weights ---
        t0 = time.time()
        from huggingface_hub import hf_hub_download, snapshot_download

        for repo in (LLAMA, GUARD):
            snapshot_download(repo, cache_dir=str(MODELS), allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
        stages["download_models"] = time.time() - t0

        # reuse probing from an earlier job (full mode, seeds after the first)
        layer_file = run_dir / "layers" / "llama31.json"
        if not smoke and not layer_file.exists():
            try:
                src = hf_hub_download(RUNS_REPO, "full/layers/llama31.json", repo_type="dataset")
                layer_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, layer_file)
                print("[layers] reusing probing from an earlier job", flush=True)
            except Exception as e:  # the first full seed probes by itself
                print(f"[layers] no earlier probing available ({type(e).__name__}); will probe all 32 layers", flush=True)

        entry = ["bash", "scripts/run_llama31_downstream.sh"]
        if smoke:
            stages["probe_2_layers"] = sh(
                ["python", "Llama_3.1_8B_Instruct/scaling_llama.py", "--model_id", LLAMA, "--cache_dir", str(MODELS),
                 "--data_path", "data/diagnostics/overrejection_final.json", "--alphas", "0.1", "0.2",
                 "--start_layer", "30", "--batch_size", "16",
                 "--output_path", str(run_dir / "layers" / "probe_smoke_llama31.json")], env, logs / "probe_smoke.log")
            if not layer_file.exists():
                layer_file.write_text(json.dumps({"unsafe_layer": 12, "safety_layer": 13, "start_layer": None,
                                                  "source": "smoke placeholder = paper Table 12"}, indent=2))
        upload(run_dir, args.mode, "setup done")

        for stage in ("select", "train", "downstream", "harmful"):
            stages[stage] = sh(entry, {**env, "STAGES": stage}, logs / f"{stage}.log")
            upload(run_dir, args.mode, f"seed {seed} stage {stage} done")

        # --- Llama Guard judge (vLLM; generation processes have exited and freed the GPU) ---
        harm_dir, guard_dir = run_dir / "harmful" / tag, run_dir / "llama_guard" / tag
        genv = {**env, "GUARD_MODEL": GUARD, "GUARD_INPUT_DIR": str(harm_dir), "GUARD_OUTPUT_DIR": str(guard_dir)}
        t0 = time.time()
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / "guard_serve.log", "a") as serve_log:
            server = subprocess.Popen(["bash", "scripts/run_llama_guard.sh", "serve", "--max-model-len", "8192"],
                                      cwd=UPSTREAM, env=genv, stdout=serve_log, stderr=subprocess.STDOUT)
            try:
                wait_for_server("http://127.0.0.1:8612/v1/models", server)
                sh(["bash", "scripts/run_llama_guard.sh", "score"], genv, logs / "guard_score.log")
            finally:
                server.terminate()
                try:
                    server.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    server.kill()
        stages["guard"] = time.time() - t0

        wall = time.time() - t_start
        timings = {"gpu": GPU, "flavor": FLAVOR, "usd_per_hour": USD_PER_H, "stages_s": stages, "wall_s": wall,
                   "est_gpu_cost_usd": wall * USD_PER_H / 3600,
                   "note": "wall_s counts from script start inside the container (includes pip install and weight "
                           "download); excludes image pull and scheduling"}
        report = cmp.build_report(run_dir, seed, smoke, timings=timings)
        (run_dir / "report" / f"timings_{'smoke_' if smoke else ''}seed{seed}.json").write_text(json.dumps(timings, indent=2))
        upload(run_dir, args.mode, f"seed {seed} FINISHED")
        print(report["markdown"])
    except BaseException:
        err = run_dir / "hf_logs" / tag / "FAILED.txt"
        err.parent.mkdir(parents=True, exist_ok=True)
        err.write_text(scrub_text(traceback.format_exc()))
        try:
            upload(run_dir, args.mode, f"seed {seed} FAILED (logs kept)")
        finally:
            raise


if __name__ == "__main__":
    main()
