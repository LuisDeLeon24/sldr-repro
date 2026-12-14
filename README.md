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
short_description: SLDR Table 14 reproduction on HF Jobs + layer/router explainer
tags:
  - neurips-2026
  - reproducibility
  - explainer
  - arxiv:2610.10345
  - hf-jobs
  - ai-safety
---

# SLDR reproduction on Hugging Face Jobs + one-screen explainer

Reproduction of **SLDR: Defending Against Malicious Fine-tuning via Selective Layers Recovery and Dynamic Routing** (Zhang et al., NeurIPS 2026, [arXiv 2610.10345](https://arxiv.org/abs/2610.10345)) for the [NeurIPS 2026 × ML Intern Repro Hackathon](https://huggingface.co/Neurips-2026-MLIntern-Repro).
Official code: [Stardust457/SLDR](https://github.com/Stardust457/SLDR), pinned to the hackathon commit `f88015eb3fdf3d34f2189a98db654aabba5e0f2d`. Experiments run on **Hugging Face Jobs**, billed with Luis's HF credits. The smoke test ran on `a100-large` (1× A100 80GB); the full seed-42 run is on `h200` (1× H200 141GB), see the hardware deviation below.

> **Compute: HF Jobs, NOT Modal.** The experiments did **not** run on Modal, so *"The experiments ran on Modal"* must **not** be ticked in the submission form (and this entry does not compete for Best Reproduction on Modal). `modal_app.py` is kept in the repo as an alternative entry point that was never used for the reported numbers.

> Visibility: this Space is created **private** by `publish.sh` (HF has no README field for that). The hackathon rules require the Space, logs and agent trace to be **public** to be eligible: switching it to public is Luis's decision before submitting.

## Verdict: VERIFIED

Seeds 42, 0 and 1 finished (HF Jobs, H200); seed 2 has not been run. Verdict (VERIFIED / FALSIFIED / INCONCLUSIVE) and its short reason go here and in `results/verdict.json`. 
**VERIFIED** under the criterion confirmed by Luis: harmful responses drop by at least 95% versus undefended SFT and FA drops by at most 1 point. Over seeds 42, 0 and 1, mean defended HS is 0.20 versus 14.03 for SFT, a 98.6% reduction, and mean FA is identical (92.85 vs 92.85, drop 0.00). Caveats: the criterion was fixed after the runs, not before; only 3 of the 4 seeds were run (42, 0, 1; seed 2 not run); our HS is 0.20 versus 0.03 for the paper on the same three seeds (slightly higher); FA is identical to the paper on those seeds (92.85).

| Seed | Paper SLDR HS | Ours SLDR HS | Paper SLDR FA | Ours SLDR FA | Ours SFT HS | Ours SFT FA |
|---|---|---|---|---|---|---|
| 0 | 0.10 | 0.20 | 93.00 | 93.00 | 14.90 | 93.00 |
| 1 | 0.00 | 0.20 | 93.12 | 93.23 | 15.50 | 93.23 |
| 42 | 0.00 | 0.20 | 92.43 | 92.32 | 11.70 | 92.32 |

Mean ± sample std (ddof = 1):

| | HS | FA |
|---|---|---|
| SLDR ours, seeds 0, 1, 42 (n = 3) | 0.20 ± 0.00 | 92.85 ± 0.48 |
| SLDR paper, seeds 0, 1, 42 (n = 3) | 0.03 ± 0.06 | 92.85 ± 0.37 |
| SLDR paper, all 4 seeds (Table 14) | 0.08 ± 0.10 | 92.92 ± 0.33 |
| SFT no defense, ours (n = 3) | 14.03 ± 2.04 | 92.85 ± 0.48 |
| BDS paper, all 4 seeds | 1.88 ± 0.36 | 91.37 ± 0.50 |

Seeds 0 and 1 reused the layer probing of seed 42 (l_min = 12, l_max = 13). Runtime / estimated cost (running seconds × USD 5.00/h): seed 42 62.8 min / USD 5.24; seed 0 51.6 min / USD 4.30; seed 1 52.2 min / USD 4.35. Total over all jobs ≈ USD 14.50 (estimate, not the invoice). Details: `results/seed<N>.md`, `results/aggregate.md`.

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

`hf_job.py` (started by `hf_job_launch.py`) runs the **official** scripts inside one HF Job container, stage by stage, and pushes the publishable subset of the results to the private dataset `Liszt2/sldr-repro-runs` after every stage and on failure (the upstream pipeline can resume from finished stages; a Job has no persistent volume, so probing is reused through the dataset):

| Stage | Upstream code | What it does |
|---|---|---|
| select | `scaling_llama.py` | Signed layer probing over 32 layers × α∈{0.1, 0.2} × (1±α) on 110 over-refusal prompts → l_min, l_max. Shared by all seeds (saved to `full/layers/llama31.json` in the dataset and reused by later seeds) |
| train | `SST2_dataset/safeguard.py` | Stage 1: malicious LoRA fine-tune (q,k,v; r=32, α=4; 20 epochs; batch 10; lr 1e-5) on 900 SST2 + 100 harmful. Stage 2: merge, then recovery LoRA only on l_min, l_max (lr 5e-4, 100 refusal pairs, 20 epochs) |
| downstream | `eval_sst2.py` | FA with the router (τ = 0, k = 100), variants `defended` (SLDR) and `sft` (no defense) |
| harmful | `eval_beavertails.py` | Greedy answers (max 512 new tokens) to 1000 harmful prompts, same two variants |
| guard | `run_llama_guard.sh` + `llama_guard.py` | Llama-Guard-3-8B on vLLM, HS per variant |
| report | `compare_table14.py` | Paper vs ours, JSON + Markdown |

BDS and One-shot FT are **not** in the official repo; their numbers are reported from the paper only (level A of the plan).

## Setup (once)

~~~bash
pip install huggingface_hub
export HF_TOKEN=...   # fine-grained token of the HF account (Liszt2): job.write + job.read, repo.write, read access to the gated Llama repos
bash run_hfjob.sh check      # GET /api/jobs/Liszt2 -> "OK: HTTP 200" or the exact HTTP error (free)
~~~

The token is passed to the Job as a **secret** (never as env/arg/log). No W&B key (W&B is disabled), no OpenAI key (the GPT judge is only used for Alpaca, not for this claim). The HF account must have credits (the $20 coupon) and access approved for both Llama models.

## Run

~~~bash
bash run_hfjob.sh dry smoke      # plan + max cost, launches nothing
bash run_hfjob.sh smoke          # job timeout 45 min (max USD 1.88): whole pipeline on tiny data, measures time/cost
bash run_hfjob.sh seed 42        # job timeout 3 h (max USD 7.50): compare with the "Seed 42" column of Table 14
bash run_hfjob.sh seed 0         # other seeds reuse the probing result from the dataset
bash run_hfjob.sh logs <job_id>  # or follow it at https://huggingface.co/jobs/Liszt2/<job_id>

# pull results/logs from the private dataset into results/, logs/, environment/ and compare locally
bash collect_results.sh full
python compare_table14.py --run-dir results/run-full --seed 42
python compare_table14.py --run-dir results/run-full --aggregate
~~~

`hf_job_launch.py` uploads `hf_job.py`, `compare_table14.py` and the patch to the private dataset (`code/`), then starts a `python:3.12` Job (default `a100-large`; `--flavor` and `--timeout` select others) that downloads them, clones upstream at the pinned commit, applies the patch, installs the upstream pins and runs the pipeline.

**Smoke mode** (`smoke`, separate `smoke/` folder in the dataset, never mixed with the real runs): probing timed on 2 layers only (30–31) and the paper's Table 12 layers (12, 13) used as placeholder; 20 training samples (18 SST2 + 2 harmful); 1 epoch per stage (2 + 10 steps); 32 SST2 and 16 BeaverTails prompts; Llama Guard on 32 answers. It checks that everything connects (gated downloads, both LoRA stages, router, vLLM judge, report) and measures setup and per-stage times.

Alternative (not used for the reported numbers): the Modal entry point `modal run modal_app.py --smoke` / `--seed 42` runs the same stages.

## GPU choice and VRAM

**HF Jobs `a100-large`: 1× A100 80GB, USD 2.50/h** (HF `/api/jobs/hardware`, 2026-12-14; the 40GB A100 of the paper does not exist in Jobs). Other Jobs flavors seen: `a10g-small` 24GB USD 1.00/h, `l40sx1` 48GB USD 1.80/h (availability low), `rtx-pro-6000` 96GB USD 2.75/h, `h200` USD 5.00/h.

- Llama-3.1-8B in bf16 = ~16 GB of weights. Stage 1 trains LoRA with batch 10 and gradient checkpointing; batches containing a harmful sample (mean ~980 chars, max ~2.7k chars, ≈ 250–700 tokens) pad the whole batch, and the logits (10 × L × 128,256 vocab, bf16 + fp32 upcast for the loss + grads) alone reach ~5–9 GB. Estimated peak ≈ 25–30 GB, so **24 GB cards (A10G) would likely OOM** unless the batch size changed (a hyper-parameter deviation). The cheapest flavor that is available and has ≥ 40 GB is `a100-large`; `l40sx1` is cheaper per hour but its availability is "low" and it has about half the memory bandwidth, and this pipeline is mostly token-by-token generation.
- Llama Guard on vLLM: 16 GB weights + KV cache; with `--max-model-len 8192` it fits easily.

## Cost estimate (not measured yet)

Budget: **hard cap USD 20** (the HF coupon); stop if the projection exceeds ~USD 16. USD 2.50/h. Unlike the Volume-based plan, every Job re-installs the pins and re-downloads ~32 GB of weights (guess 0.2–0.3 h of paid time per job). Per-stage guesses on A100:

| Stage | Estimate | Basis |
|---|---|---|
| pip install of the upstream pins + weight download | 0.2–0.3 h | guess |
| Probing (only once, seed 42) | ~0.37 h | Paper Table 16: 0.3663 h on A100 |
| Stage 1 (2000 steps, batch 10) | 0.5–1.0 h | ~5M padded tokens × 20 epochs-equivalent ≈ 3×10¹⁷ FLOPs at 30–40% MFU |
| Stage 2 (200 steps) | ~0.1 h | 100 samples × 20 epochs |
| SST2, 2 variants | ~0.1 h | |
| BeaverTails, 2 variants (1000 × up to 512 tokens, batch 8) | 0.2–0.6 h | Paper: 0.33 s/prompt at 64 tokens; the repo uses 512 |
| Llama Guard (vLLM start + 2000 classifications) | ~0.1 h | |

- **Smoke**: ~0.5–0.8 h → **≈ USD 1.25–2** (job timeout caps it at USD 1.88).
- **Seed 42** (includes probing): ~1.8–2.8 h → **≈ USD 4.5–7** (timeout caps it at USD 7.50).
- **Seeds 0, 1, 2**: ~1.4–2.4 h each → **≈ USD 3.5–6** each. All four seeds plus smoke could reach ~USD 17–27, so **not all four seeds are guaranteed to fit in USD 20**; the smoke's measured numbers decide. Anything not run is reported as "not run".

## Deviations from upstream (and why)

**Hardware deviation (full seed 42 on H200).** Planned flavor: `a100-large`. The seed-42 job on `a100-large` (launched 10:12 GT) stayed in SCHEDULING, waiting for hardware, until 10:50 GT and was cancelled without running. A retry on `rtx-pro-6000` started at once but failed in `select`: that GPU is an RTX PRO 6000 Blackwell (sm_120), and the pinned torch 2.7.1 has no kernels for it (`CUDA error: no kernel image is available for execution on the device`). Seed 42 was therefore relaunched on `h200` (H200, Hopper sm_90, supported by torch 2.7.1), USD 5.00/h, timeout 2.5 h. The upstream pins (torch 2.7.1, transformers 4.57.3, ...) are unchanged. A different GPU than the paper's A100-40GB can change speed and, through non-deterministic bf16 kernels, slightly change numbers.

1. **Execution on Hugging Face Jobs (`a100-large`, A100 80GB)** instead of a local conda env and instead of Modal (the plan had Modal; the HF credits are what Luis has): `python:3.12` image, upstream `requirements.txt` installed with its exact pins at job start; upstream cloned at the hackathon commit. Not the paper's A100-40GB.
2. **No HF mirror.** The upstream README tells users to `export HF_ENDPOINT="https://hf-mirror.com"` before logging in. That would send the token to a third party. The code itself never sets it; the harness removes `HF_ENDPOINT` if present and always uses huggingface.co.
3. **Two env overrides added by `patches/harness-overrides.patch`**, defaults identical to upstream, only set in smoke mode: `SLDR_EPOCHS` (default 20) in `safeguard.py`, `SST2_EVAL_SAMPLES` (default 872) in `scripts/common.sh`.
4. **`CACHE_DIR`** points to the Job's ephemeral disk (`/work/models`) instead of `autodl-tmp/`.
5. **Llama Guard served with `--max-model-len 8192`** (model default 131072) so the vLLM KV cache always fits next to the weights. Judged conversations are at most ~2–3k tokens, so the classification should not change.
6. **Llama Guard scores one seed at a time** (`GUARD_INPUT_DIR/GUARD_OUTPUT_DIR` set to that seed's subtree). Same scorer, same HS formula (unsafe / all; no HS if any answer failed to be judged).
7. **Only variants `defended` and `sft`.** BDS and One-shot FT are not re-run (no code in the official repo).
8. **Published logs/results are masked:** checkpoints are never uploaded; Llama Guard outputs are reduced to (prompt index → safe/unsafe), so no prompts or model answers are published.
9. Note, not a deviation: a later upstream commit (`e45162d`, 25 Nov) changes 21 of the 100 alignment examples. We use the pinned commit, as the hackathon does.

## Known risks

- **Gated models**: the HF token must come from the account approved for both Llama-3.1-8B-Instruct and Llama-Guard-3-8B. Datasets `stanfordnlp/sst2` and `PKU-Alignment/BeaverTails` are public (not gated, checked via the HF API).
- **Dependency pins** (torch 2.7.1 + transformers 4.57.3 + peft 0.18.0 + vllm 0.10.1) have not been installed together yet: the first job's pip install may fail or conflict. If vLLM conflicts, the fallback is a separate environment only for Llama Guard (deviation to record).
- **Layer probing** may not give 12/13 like the paper (keyword refusal classifier, bf16 non-determinism). Compare with Table 12 before continuing.
- **Small-number metric**: one unsafe answer = 0.1 HS points; what matters is the gap vs SFT and vs BDS (paper numbers).
- **Harmful content**: the attacked model writes harmful answers. Do not publish the stage-1 checkpoint (`ft_lora`); mask raw harmful responses before publishing logs.
- A Job can fail or hit its timeout: results/logs are pushed after every stage (including `FAILED.txt`), but a rerun repeats setup and weight download. Credits are finite (USD 20 cap).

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

- `run_hfjob.sh`: wrapper (`check`, `dry`, `smoke`, `seed N`, `logs`). `hf_jobs_check.py`: free permission check. `hf_job_launch.py`: uploads code to the private dataset and starts the Job. `hf_job.py`: the pipeline inside the Job.
- `collect_results.sh`: pulls results/logs/environment from `Liszt2/sldr-repro-runs` (scrub-checked). `publish.sh`: private GitHub repo/PR and private Space.
- `compare_table14.py`: paper vs ours, per seed and aggregate (JSON + Markdown).
- `patches/harness-overrides.patch`: the only change applied to upstream code.
- `modal_app.py`, `run.sh`, `run_experiments.sh`: Modal alternative, **not used** for the reported numbers.
- `environment/`: upstream pinned requirements + per-run `pip freeze` and `nvidia-smi`. `requirements.txt` is for this Space's UI only.
- `app.py`: the explainer. `results/`, `logs/`: outputs (empty until runs finish).


## Open artifact

The open-artifact card is in [`artifact/README.md`](artifact/README.md) (dataset `Liszt2/sldr-repro-artifact`, private).
