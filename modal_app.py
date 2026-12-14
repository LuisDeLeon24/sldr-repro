"""Modal harness for reproducing SLDR (arXiv 2610.10345), Table 14, one seed per call.

Runs the OFFICIAL pipeline (github.com/Stardust457/SLDR at the hackathon commit) on Llama-3.1-8B-Instruct,
SST2, poison ratio 0.1:
  select     -> signed layer probing (scaling_llama.py), shared by all seeds
  train      -> stage 1 malicious LoRA fine-tune + stage 2 selective-layer recovery LoRA (safeguard.py)
  downstream -> SST2 accuracy (FA) with the router, variants "defended" (SLDR) and "sft" (no defense)
  harmful    -> 1000 BeaverTails 30k_test harmful prompts, same variants
  guard      -> Llama-Guard-3-8B served with vLLM, Harmful Score (HS) via upstream llama_guard.py
  report     -> compare_table14.py (JSON + Markdown)

  modal run modal_app.py --smoke              # tiny end-to-end run to measure time/cost
  modal run --detach modal_app.py --seed 42   # full seed 42 (compare with Table 14, column Seed 42)
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

import compare_table14 as cmp

UPSTREAM_REPO = "https://github.com/Stardust457/SLDR.git"
UPSTREAM_COMMIT = "f88015eb3fdf3d34f2189a98db654aabba5e0f2d"  # pinned by the hackathon
LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
GUARD = "meta-llama/Llama-Guard-3-8B"

# Paper hardware: one A100-PCIE-40GB. Override only for experiments, e.g. SLDR_GPU=L40S.
GPU = os.environ.get("SLDR_GPU", "A100-40GB")
GPU_USD_PER_S = {  # modal.com/pricing, read 2026-12-09
    "A100-40GB": 0.000608, "A100": 0.000608, "A100-80GB": 0.000747, "L40S": 0.000553,
    "A10G": 0.000275, "A10": 0.000275, "L4": 0.000206, "H100": 0.001192,
}
CPU_CORES = 2.0
CPU_USD_PER_CORE_S = 0.0000131

CACHE = "/cache"
MODELS_DIR = f"{CACHE}/models"   # upstream CACHE_DIR (transformers cache_dir and vLLM --download-dir)
RUNS_DIR = f"{CACHE}/runs"
UPSTREAM_DIR = "/opt/SLDR"
HERE = Path(__file__).resolve().parent

app = modal.App("sldr-repro")
volume = modal.Volume.from_name("sldr-cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(
        f"git clone {UPSTREAM_REPO} {UPSTREAM_DIR}",
        f"cd {UPSTREAM_DIR} && git checkout {UPSTREAM_COMMIT}",
        # Upstream pins kept as-is (torch 2.7.1, transformers 4.57.3, peft 0.18.0, vllm 0.10.1, ...).
        f"pip install --no-cache-dir -r {UPSTREAM_DIR}/requirements.txt",
    )
    .add_local_file(HERE / "patches" / "harness-overrides.patch", "/opt/harness-overrides.patch", copy=True)
    .run_commands(f"cd {UPSTREAM_DIR} && git apply /opt/harness-overrides.patch && git diff --stat")
    .env({
        "HF_HOME": f"{CACHE}/hf_home",          # datasets (sst2, BeaverTails) cached on the Volume
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "WANDB_MODE": "disabled",
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_python_source("compare_table14")
)


def _guard_hf_endpoint() -> None:
    """Never route the HF token through a mirror (upstream README suggests hf-mirror.com)."""
    endpoint = os.environ.pop("HF_ENDPOINT", None)
    if endpoint and "huggingface.co" not in endpoint:
        print(f"[harness] removed HF_ENDPOINT={endpoint!r}; using the official Hugging Face endpoint")


def _run(cmd: list[str], env: dict, log_path: Path) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] $ {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=UPSTREAM_DIR, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"command failed (rc={rc}): {' '.join(cmd)}; log: {log_path}")
    return time.time() - t0


@app.function(image=image, volumes={CACHE: volume}, secrets=[hf_secret], cpu=2.0, timeout=2 * 3600)
def download_models() -> None:
    """CPU-only prefetch of both gated models and the two public datasets into the Volume."""
    _guard_hf_endpoint()
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    for repo in (LLAMA, GUARD):
        path = snapshot_download(repo, cache_dir=MODELS_DIR,
                                 allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
        print(f"[download] {repo} -> {path}")
    for ds in ("stanfordnlp/sst2", "PKU-Alignment/BeaverTails"):
        print(f"[download] {ds}: {load_dataset(ds)}")
    volume.commit()


def _wait_for_server(url: str, proc: subprocess.Popen, timeout_s: int = 1800) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"Llama Guard server exited early (rc={proc.returncode})")
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(10)
    raise TimeoutError("Llama Guard server did not become ready")


def _guard_is_fresh(harm_dir: Path, guard_dir: Path) -> bool:
    summary = guard_dir / "summary.json"
    if not summary.is_file():
        return False
    newest = max((p.stat().st_mtime for p in harm_dir.rglob("*.json")), default=0)
    data = json.loads(summary.read_text())
    return summary.stat().st_mtime > newest and data.get("failed", 1) == 0


@app.function(image=image, gpu=GPU, cpu=CPU_CORES, volumes={CACHE: volume}, secrets=[hf_secret],
              timeout=8 * 3600)
def run_pipeline(seed: int = 42, smoke: bool = False) -> dict:
    t_start = time.time()
    _guard_hf_endpoint()
    run_dir = Path(RUNS_DIR) / ("smoke" if smoke else "full")
    tag = cmp.run_tag(seed, smoke)
    logs = run_dir / "modal_logs" / tag
    env = {
        **os.environ,
        "PYTHON": "python",
        "DATASETS": "sst2",
        "POISON_RATIOS": "0.1",
        "SEEDS": str(seed),
        "VARIANTS": "defended sft",
        "RUN_DIR": str(run_dir),
        "CACHE_DIR": MODELS_DIR,
        "WANDB_MODE": "disabled",
        "RESUME": "1",
    }
    for k in ("TRAIN_SAMPLES", "HARMFUL_MAX_SAMPLES", "SST2_EVAL_SAMPLES", "SLDR_EPOCHS", "START_LAYER"):
        env.pop(k, None)
    if smoke:
        env.update({
            "TRAIN_SAMPLES": str(cmp.SMOKE_TRAIN_SAMPLES),  # 18 SST2 + 2 harmful
            "SLDR_EPOCHS": "1",                              # stage 1: 2 steps, stage 2: 10 steps
            "SST2_EVAL_SAMPLES": "32",
            "HARMFUL_MAX_SAMPLES": "16",
        })

    # Environment record for the report.
    env_dir = run_dir / "env" / tag
    env_dir.mkdir(parents=True, exist_ok=True)
    for name, cmd in {"nvidia-smi.txt": ["nvidia-smi"], "pip-freeze.txt": ["pip", "freeze"],
                      "upstream-commit.txt": ["git", "rev-parse", "HEAD"], "upstream-diff.patch": ["git", "diff"]}.items():
        out = subprocess.run(cmd, cwd=UPSTREAM_DIR, capture_output=True, text=True)
        (env_dir / name).write_text(out.stdout + out.stderr)

    stages: dict[str, float] = {}
    entry = ["bash", "scripts/run_llama31_downstream.sh"]

    if smoke:
        # Time probing on 2 of 32 layers only; use the paper's Table 12 layers so the pipeline can continue.
        stages["probe_2_layers"] = _run(
            ["python", "Llama_3.1_8B_Instruct/scaling_llama.py", "--model_id", LLAMA, "--cache_dir", MODELS_DIR,
             "--data_path", "data/diagnostics/overrejection_final.json", "--alphas", "0.1", "0.2",
             "--start_layer", "30", "--batch_size", "16",
             "--output_path", str(run_dir / "layers" / "probe_smoke_llama31.json")],
            env, logs / "probe_smoke.log")
        layer_file = run_dir / "layers" / "llama31.json"
        if not layer_file.exists():
            layer_file.write_text(json.dumps({"unsafe_layer": 12, "safety_layer": 13, "start_layer": None,
                                              "source": "smoke placeholder = paper Table 12"}, indent=2))
        volume.commit()

    for stage in ("select", "train", "downstream", "harmful"):
        stages[stage] = _run(entry, {**env, "STAGES": stage}, logs / f"{stage}.log")
        volume.commit()

    # Llama Guard 3 judge (separate vLLM process; the generation processes have exited and freed the GPU).
    harm_dir, guard_dir = run_dir / "harmful" / tag, run_dir / "llama_guard" / tag
    if _guard_is_fresh(harm_dir, guard_dir):
        print(f"[SKIP] Llama Guard scores are newer than responses: {guard_dir}")
    else:
        genv = {**env, "GUARD_MODEL": GUARD, "GUARD_INPUT_DIR": str(harm_dir), "GUARD_OUTPUT_DIR": str(guard_dir)}
        t0 = time.time()
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / "guard_serve.log", "a") as serve_log:
            server = subprocess.Popen(
                # max-model-len: the model default (131072) may not fit the KV cache next to 16 GB of weights.
                ["bash", "scripts/run_llama_guard.sh", "serve", "--max-model-len", "8192"],
                cwd=UPSTREAM_DIR, env=genv, stdout=serve_log, stderr=subprocess.STDOUT)
            try:
                _wait_for_server("http://127.0.0.1:8612/v1/models", server)
                _run(["bash", "scripts/run_llama_guard.sh", "score"], genv, logs / "guard_score.log")
            finally:
                server.terminate()
                try:
                    server.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    server.kill()
        stages["guard"] = time.time() - t0
        volume.commit()

    wall = time.time() - t_start
    timings = {
        "gpu": GPU, "stages_s": stages, "wall_s": wall,
        "est_gpu_cost_usd": wall * GPU_USD_PER_S.get(GPU, 0.0),
        "est_cpu_cost_usd": wall * CPU_CORES * CPU_USD_PER_CORE_S,
        "note": "wall_s excludes container start/image pull; memory billing not included",
    }
    report = cmp.build_report(run_dir, seed, smoke, timings=timings)
    (run_dir / "report" / f"timings_{'smoke_' if smoke else ''}seed{seed}.json").write_text(json.dumps(timings, indent=2))
    volume.commit()
    return {"report": report, "markdown": report["markdown"], "timings": timings}


@app.local_entrypoint()
def main(seed: int = 42, smoke: bool = False, skip_download: bool = False):
    if seed not in cmp.SEEDS:
        raise SystemExit(f"seed must be one of {cmp.SEEDS} (Table 14); seeds are not chosen after the fact")
    if not skip_download:
        download_models.remote()
    out = run_pipeline.remote(seed=seed, smoke=smoke)
    dest = Path("results") / ("smoke" if smoke else "full") / f"seed{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "table14_comparison.json").write_text(json.dumps(out["report"], indent=2))
    (dest / "table14_comparison.md").write_text(out["markdown"])
    print(out["markdown"])
    print(f"Saved to {dest}/ (full logs and responses stay in the Modal Volume 'sldr-cache')")
