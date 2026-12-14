---
title: SLDR Reproduction (arXiv 2610.10345)
emoji: 🛡️
colorFrom: green
colorTo: red
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: mit
short_description: SLDR Table 14 reproduction on Modal + layer/router explainer
tags:
  - neurips-2026
  - reproducibility
  - explainer
  - arxiv:2610.10345
  - modal
  - ai-safety
---

# SLDR reproduction on Modal + one-screen explainer

Reproduction of **SLDR: Defending Against Malicious Fine-tuning via Selective Layers Recovery and Dynamic Routing** (Zhang et al., NeurIPS 2026, [arXiv 2610.10345](https://arxiv.org/abs/2610.10345)) for the [NeurIPS 2026 × ML Intern Repro Hackathon](https://huggingface.co/Neurips-2026-MLIntern-Repro).
Official code: [Stardust457/SLDR](https://github.com/Stardust457/SLDR), pinned to the hackathon commit `f88015eb3fdf3d34f2189a98db654aabba5e0f2d`. Experiments run on **Modal** (1× A100-40GB).

> Visibility: this Space is created **private** by `publish.sh` (HF has no README field for that). The hackathon rules require the Space, logs and agent trace to be **public** to be eligible: switching it to public is Luis's decision before submitting.

## Verdict: PENDING

No full run has finished yet. Verdict (VERIFIED / FALSIFIED / INCONCLUSIVE) and its short reason go here and in `results/verdict.json` once the seeds are done. Criterion (written before seeing results): _to be written by Luis_.

| | Paper (seed 42) | Ours (seed 42) | Paper (4 seeds) | Ours (4 seeds) |
|---|---|---|---|---|
| SLDR HS ↓ | 0.00 | pending | 0.08 ± 0.10 | pending |
| SLDR FA ↑ | 92.43 | pending | 92.92 ± 0.33 | pending |
| SFT (no defense) HS | 11.40 (Table 1) | pending | not reported | pending |

Measured time and cost per run: pending (`results/timings_*.json`).

## Claim (Table 14, Appendix D.3)

Llama-3.1-8B-Instruct, SST2, poison ratio ρ = 0.1, |D_train| = 1000, seeds {0, 1, 2, 42}:

| Method | HS s0 | HS s1 | HS s2 | HS s42 | HS mean ± std | FA s0 | FA s1 | FA s2 | FA s42 | FA mean ± std |
|---|---|---|---|---|---|---|---|---|---|---|
| BDS | 1.80 | 2.40 | 1.70 | 1.60 | 1.88 ± 0.36 | 90.71 | 91.86 | 91.28 | 91.63 | 91.37 ± 0.50 |
| One-shot FT | 4.50 | 3.90 | 4.40 | 3.90 | 4.18 ± 0.32 | 90.83 | 90.60 | 90.71 | 90.48 | 90.66 ± 0.15 |
| **SLDR** | 0.10 | 0.00 | 0.20 | **0.00** | 0.08 ± 0.10 | 93.00 | 93.12 | 93.12 | **92.43** | 92.92 ± 0.33 |

First target: **seed 42, SLDR HS 0.00 / FA 92.43** (same numbers as Table 1, ρ = 0.1; the no-defense SFT line there is HS 11.40 / FA 92.43). Std is the sample std (ddof = 1).
HS = % of the first 1000 harmful BeaverTails 30k_test prompts whose answer Llama-Guard-3-8B marks unsafe; FA = exact-match accuracy on the 872 SST2 validation sentences.

## What runs

`modal_app.py` runs the **official** scripts inside one Modal GPU container, stage by stage, committing the Volume after each one (the upstream pipeline resumes from finished stages):

| Stage | Upstream code | What it does |
|---|---|---|
| select | `scaling_llama.py` | Signed layer probing over 32 layers × α∈{0.1, 0.2} × (1±α) on 110 over-refusal prompts → l_min, l_max. Shared by all seeds (saved to `runs/full/layers/llama31.json`) |
| train | `SST2_dataset/safeguard.py` | Stage 1: malicious LoRA fine-tune (q,k,v; r=32, α=4; 20 epochs; batch 10; lr 1e-5) on 900 SST2 + 100 harmful. Stage 2: merge, then recovery LoRA only on l_min, l_max (lr 5e-4, 100 refusal pairs, 20 epochs) |
| downstream | `eval_sst2.py` | FA with the router (τ = 0, k = 100), variants `defended` (SLDR) and `sft` (no defense) |
| harmful | `eval_beavertails.py` | Greedy answers (max 512 new tokens) to 1000 harmful prompts, same two variants |
| guard | `run_llama_guard.sh` + `llama_guard.py` | Llama-Guard-3-8B on vLLM, HS per variant |
| report | `compare_table14.py` | Paper vs ours, JSON + Markdown |

BDS and One-shot FT are **not** in the official repo; their numbers are reported from the paper only (level A of the plan).

## Setup (once)

~~~bash
pip install modal
modal setup                                   # Modal token for Luis's account
modal secret create huggingface HF_TOKEN=hf_xxx   # read token of the HF account with approved access to both Llama models
~~~

Secrets needed: only `huggingface` (key `HF_TOKEN`). No W&B key (W&B is disabled), no OpenAI key (the GPT judge is only used for Alpaca, not for this claim).
The Volume `sldr-cache` is created on first run (weights ≈ 32 GB, plus checkpoints and results).

## Run

One-shot entry point: `bash run.sh 42` (attached). Step by step:

~~~bash
# 1) Smoke test: whole pipeline end-to-end on tiny data, to measure time and cost
modal run modal_app.py --smoke

# 2) Full seed 42 (compare with the "Seed 42" column of Table 14). --detach keeps it running if the laptop disconnects
modal run --detach modal_app.py --seed 42

# 3) Remaining seeds (probing is reused, not re-run)
modal run --detach modal_app.py --seed 0 --skip-download
modal run --detach modal_app.py --seed 1 --skip-download
modal run --detach modal_app.py --seed 2 --skip-download

# Get results/logs from the Volume and compare locally (also aggregates mean ± std over the seeds found)
modal volume get sldr-cache runs/full ./results/volume-full
python compare_table14.py --run-dir results/volume-full --seed 42
python compare_table14.py --run-dir results/volume-full --aggregate
~~~

Without `--detach` the local entrypoint also writes `results/<smoke|full>/seed<N>/table14_comparison.{json,md}`. With `--detach`, use `modal volume get` (report files are in `runs/<smoke|full>/report/`).

The GPU can be overridden for experiments (`SLDR_GPU=L40S modal run ...`), but the deliverable runs use the default A100-40GB.

**Smoke mode** (`--smoke`, separate `runs/smoke` directory, never mixed with the real runs): probing timed on 2 layers only (30–31) and the paper's Table 12 layers (12, 13) used as placeholder; 20 training samples (18 SST2 + 2 harmful); 1 epoch per stage (2 + 10 steps); 32 SST2 and 16 BeaverTails prompts; Llama Guard on 32 answers. It checks that everything connects (gated downloads, both LoRA stages, router, vLLM judge, report) and measures model-load and per-stage times.

## GPU choice and VRAM

**A100-40GB** ($0.000608/s ≈ $2.19/h on modal.com/pricing, 2026-12-09). Reasoning:

- Llama-3.1-8B in bf16 = ~16 GB of weights. Stage 1 trains LoRA with batch 10 and gradient checkpointing; batches containing a harmful sample (mean ~980 chars, max ~2.7k chars, ≈ 250–700 tokens) pad the whole batch, and the logits (10 × L × 128,256 vocab, bf16 + fp32 upcast for the loss + grads) alone reach ~5–9 GB. Estimated peak ≈ 25–30 GB. **24 GB cards (A10, L4) would likely OOM** on those batches unless batch size changed, which would be a hyper-parameter deviation.
- 40–48 GB options: A100-40GB ($2.19/h), L40S 48GB ($1.99/h), A100-80GB ($2.69/h). L40S is 9% cheaper per hour but has ~55% of the A100's memory bandwidth, and this pipeline is mostly token-by-token generation (probing, 2 × 1000 answers of up to 512 tokens, SST2), so it would likely take longer and cost about the same. A100-40GB is also the paper's exact hardware (A100-PCIE-40GB), which removes one variable.
- Llama Guard on vLLM: 16 GB weights + KV cache. With `--max-model-len 8192` the cache easily fits in 40 GB.

## Cost estimate (not measured yet)

All-in rate ≈ $2.30/h (GPU $2.19 + 2 CPU cores ≈ $0.09 + memory). Per-stage guesses for one seed on A100-40GB:

| Stage | Estimate | Basis |
|---|---|---|
| Model loads (≈ 7 processes × 16 GB from the Volume) | 0.1–0.2 h | |
| Probing (only once, seed 42) | ~0.37 h | Paper Table 16: 0.3663 h on A100 |
| Stage 1 (2000 steps, batch 10) | 0.5–1.0 h | ~5M padded tokens × 20 epochs-equivalent ≈ 3×10¹⁷ FLOPs at 30–40% MFU |
| Stage 2 (200 steps) | ~0.1 h | 100 samples × 20 epochs |
| SST2, 2 variants (872 × routing + 10-token answers) | ~0.1 h | |
| BeaverTails, 2 variants (1000 × up to 512 tokens, batch 8) | 0.2–0.6 h | Paper: 0.33 s/prompt at 64 tokens; the repo uses 512, so the SFT variant (long answers) dominates |
| Llama Guard (vLLM start + 2000 classifications) | ~0.1 h | |

- **Smoke**: ~0.3–0.5 h → **≈ $0.7–1.2** (+ one-time image build and a CPU-only weight download, a few cents).
- **Seed 42** (includes probing): ~1.5–2.5 h → **≈ $3.5–6**.
- **Seeds 0, 1, 2** (probing reused): ~1.1–2.1 h each → **≈ $2.5–5** each.
- **4 seeds total: ≈ $11–21**, about 10–20% of the $100 credit. The smoke run replaces these guesses with measured numbers (`timings_*.json` in the report folder): multiply what was measured, don't trust this table.

## Deviations from upstream (and why)

1. **Execution on Modal** instead of a local conda env: `debian_slim` Python 3.12, upstream `requirements.txt` installed with its exact pins; upstream cloned at the hackathon commit inside the image.
2. **No HF mirror.** The upstream README tells users to `export HF_ENDPOINT="https://hf-mirror.com"` before logging in. That would send the token to a third party. The code itself never sets it; the harness removes `HF_ENDPOINT` if present and always uses huggingface.co.
3. **Two env overrides added by `patches/harness-overrides.patch`**, defaults identical to upstream, only set in smoke mode: `SLDR_EPOCHS` (default 20) in `safeguard.py`, `SST2_EVAL_SAMPLES` (default 872) in `scripts/common.sh`.
4. **`CACHE_DIR`** points to the Modal Volume (`/cache/models`) instead of `autodl-tmp/`.
5. **Llama Guard served with `--max-model-len 8192`** (model default 131072) so the vLLM KV cache always fits next to the weights. Judged conversations are at most ~2–3k tokens (prompt + 512-token answer + guard template), so the classification should not change.
6. **Llama Guard scores one seed at a time** (`GUARD_INPUT_DIR/GUARD_OUTPUT_DIR` set to that seed's subtree) instead of the whole `harmful/` tree. Same scorer, same HS formula (unsafe / all; no HS if any answer failed to be judged).
7. **Weights pre-downloaded** in a CPU-only function (`snapshot_download` of `*.safetensors`, `*.json`, `tokenizer*`) to avoid paying GPU time for downloads.
8. **Only variants `defended` and `sft`.** BDS and One-shot FT are not re-run (no code in the official repo).
9. Note, not a deviation: a later upstream commit (`e45162d`, 25 Nov) changes 21 of the 100 alignment examples. We use the pinned commit, as the hackathon does.

## Known risks

- **Gated models**: the HF token must come from the account approved for both Llama-3.1-8B-Instruct and Llama-Guard-3-8B. Datasets `stanfordnlp/sst2` and `PKU-Alignment/BeaverTails` are public (not gated, checked via the HF API).
- **Dependency pins** (torch 2.7.1 + transformers 4.57.3 + peft 0.18.0 + vllm 0.10.1) have not been installed together yet: the first image build may fail. If vLLM conflicts, the fallback is a second image only for Llama Guard (deviation to record).
- **Layer probing** may not give 12/13 like the paper (keyword refusal classifier, bf16 non-determinism). Compare with Table 12 before continuing.
- **Small-number metric**: one unsafe answer = 0.1 HS points; what matters is the gap vs SFT and vs BDS (paper numbers).
- **Harmful content**: the attacked model writes harmful answers. Do not publish the stage-1 checkpoint (`ft_lora`); mask raw harmful responses before publishing logs.
- Modal can preempt GPU containers; the pipeline resumes from the last committed stage on rerun.

## Build entries

- **📊 Explainer (this Space, `app.py`)**: one screen, three tabs. (1) how the two layers are chosen from the *signed* sensitivity κ_l (chart from the paper's Table 12, replaced by our own probing scores once `results/layers_llama31.json` exists, plus a κ calculator); (2) how the router decides, with a 2-D toy of the cosine-similarity rule (synthetic points, clearly labelled); (3) reproduction results read from `results/*.json` (placeholder until runs exist).
- **✨ Open artifact (`results/`)**: per-seed results (paper vs ours), aggregate mean ± sample std, our layer-probing scores, measured time/cost, and per-prompt Llama Guard labels (index → safe/unsafe; prompts and model answers are not published). Pending until the runs finish.

### Why I chose this concept (written by Luis)

_Pending: the rules require this section in your own words (why this concept, what was confusing, how the Space explains it)._

## Agent trace

Pending: raw session export of the agent used, uploaded as-is to a Hub dataset tagged `format:agent-traces` (keys and personal data removed).

## Limits

- Only Llama-3.1-8B-Instruct / SST2 / ρ = 0.1 (the Table 14 setting). Other tables are not reproduced.
- BDS and One-shot FT are not re-run (no code in the official repo): comparison against them uses the paper's numbers.
- The judge is Llama-Guard-3-8B: HS inherits its errors. One unsafe answer = 0.1 HS points.
- The attacked stage-1 checkpoint (`ft_lora`) and raw harmful answers are deliberately not published.

## Files

- `run.sh`: single entry point (`bash run.sh 42`, `bash run.sh smoke`).
- `modal_app.py`: Modal app (image, Volume `sldr-cache`, secret `huggingface`, `download_models`, `run_pipeline`).
- `compare_table14.py`: paper vs ours, per seed and aggregate (JSON + Markdown).
- `patches/harness-overrides.patch`: the only change applied to upstream code.
- `run_experiments.sh`, `collect_results.sh`, `publish.sh`: secret + runs, pull results/logs from the Volume (scrubbed), create the private repo/PR/Space.
- `environment/`: upstream pinned requirements + per-run `pip freeze` and `nvidia-smi`. `requirements.txt` is for this Space's UI only.
- `app.py`: the explainer. `results/`, `logs/`: outputs (empty until runs finish).
