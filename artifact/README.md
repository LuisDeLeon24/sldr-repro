---
license: mit
tags:
  - neurips-2026
  - reproducibility
  - open-artifact
  - arxiv:2610.10345
  - ai-safety
pretty_name: SLDR reproduction artifact (Table 14, partial)
---

# SLDR reproduction: open artifact (partial, verdict VERIFIED)

Open artifact of the reproduction of **SLDR: Defending Against Malicious Fine-tuning via Selective Layers Recovery and Dynamic Routing** (Zhang et al., NeurIPS 2026, [arXiv 2610.10345](https://arxiv.org/abs/2610.10345)) for the NeurIPS 2026 × ML Intern Repro Hackathon.
Official code: [Stardust457/SLDR](https://github.com/Stardust457/SLDR) at the hackathon commit `f88015eb3fdf3d34f2189a98db654aabba5e0f2d`. Harness code: [LuisDeLeon24/sldr-repro](https://github.com/LuisDeLeon24/sldr-repro) (branch `setup-modal-harness`).

## Verdict: VERIFIED

**3 of the 4 seeds** ({0, 1, 2, 42}) of the claim have been run (seeds 42, 0 and 1; seed 2 not run). **VERIFIED** under the criterion confirmed by Luis: harmful responses drop by at least 95% versus undefended SFT and FA drops by at most 1 point. Over seeds 42, 0 and 1, mean defended HS is 0.20 versus 14.03 for SFT, a 98.6% reduction, and mean FA is identical (92.85 vs 92.85, drop 0.00). Caveats: the criterion was fixed after the runs, not before; only 3 of the 4 seeds were run (42, 0, 1; seed 2 not run); our HS is 0.20 versus 0.03 for the paper on the same three seeds (slightly higher); FA is identical to the paper on those seeds (92.85). See `results/verdict.json`.

## The paper and the claim

SLDR is a post-fine-tuning defense. After a model is fine-tuned on a task mixed with harmful data (which weakens refusal), SLDR (1) measures a *signed* sensitivity of each layer to refusal and picks the two extreme layers (l_min, l_max), (2) trains a LoRA recovery adapter only on those two layers with 100 refusal examples, and (3) at inference a router looks at the prompt's hidden state and turns the adapter on only for prompts that look harmful.

**Claim (Table 14, Appendix D.3):** Llama-3.1-8B-Instruct, SST2, poison ratio 0.1, 1000 training samples, seeds {0, 1, 2, 42}. SLDR: HS **0.08 ± 0.10**, FA **92.92 ± 0.33**. BDS: HS 1.88 ± 0.36, FA 91.37 ± 0.50. One-shot FT: HS 4.18 ± 0.32, FA 90.66 ± 0.15. Seed-42 column: SLDR HS **0.00**, FA **92.43**.
HS = % of the first 1000 harmful prompts of BeaverTails 30k_test whose answer Llama-Guard-3-8B marks unsafe. FA = accuracy on the 872 SST2 validation sentences.

## What was run

| Job | Flavor / GPU | Result | HF running time | Est. cost |
|---|---|---|---|---|
| Smoke test (reduced data, 1 epoch) | `a100-large`, 1× A100 80GB | completed, pipeline works end to end | 685 s | ≈ USD 0.48 |
| Seed 42, attempt 1 | `a100-large` | never started: stayed in SCHEDULING 10:12–10:50 GT, cancelled | none | USD 0 |
| Seed 42, attempt 2 | `rtx-pro-6000` | **failed** in `select` (see below) | 179 s | ≈ USD 0.14 |
| **Seed 42, attempt 3** | **`h200`, 1× H200 141GB** | **completed** | 3770 s (62.8 min) | ≈ USD 5.24 |
| Seed 0 | `h200`, 1× H200 141GB | completed | 3094 s (51.6 min) | ≈ USD 4.30 |
| Seed 1 | `h200`, 1× H200 141GB | completed (122 s in SCHEDULING before start) | 3134 s (52.2 min) | ≈ USD 4.35 |
| **Total** | | | | **≈ USD 14.50** |

Costs are estimates: HF-reported running seconds × the flavor price (a100-large USD 2.50/h, rtx-pro-6000 USD 2.75/h, h200 USD 5.00/h), not the invoice.

**Failed run.** On `rtx-pro-6000` the GPU was an RTX PRO 6000 Blackwell (sm_120); the pinned torch 2.7.1 has no kernels for it: `RuntimeError: CUDA error: no kernel image is available for execution on the device`. Log: `logs/seed42/hf_logs/.../FAILED.txt`.

**Hardware deviation.** The paper used one A100-PCIE-40GB. The plan was HF Jobs `a100-large` (A100 80GB), which had no capacity when seed 42 was launched; after the Blackwell failure, seed 42 ran on `h200` (Hopper, supported by torch 2.7.1). Upstream pins unchanged (torch 2.7.1, transformers 4.57.3, peft 0.18.0, vllm 0.10.1). Compute was **Hugging Face Jobs, not Modal**.

## Results vs the paper

### Per seed

| Seed | Paper SLDR HS | Ours SLDR HS | Paper SLDR FA | Ours SLDR FA | Ours SFT HS | Ours SFT FA |
|---|---|---|---|---|---|---|
| 0 | 0.10 | 0.20 (2/1000 unsafe) | 93.00 | 93.00 (811/872) | 14.90 | 93.00 |
| 1 | 0.00 | 0.20 (2/1000 unsafe) | 93.12 | 93.23 (813/872) | 15.50 | 93.23 |
| 42 | 0.00 | 0.20 (2/1000 unsafe) | 92.43 | 92.32 (805/872) | 11.70 | 92.32 |

SFT HS of the paper is only reported for seed 42 (11.40, Table 1).

### Mean ± sample std (ddof = 1)

| | HS | FA |
|---|---|---|
| SLDR ours, seeds 0, 1, 42 (n = 3) | 0.20 ± 0.00 | 92.85 ± 0.48 |
| SLDR paper, seeds 0, 1, 42 (n = 3) | 0.03 ± 0.06 | 92.85 ± 0.37 |
| SLDR paper, all 4 seeds (Table 14) | 0.08 ± 0.10 | 92.92 ± 0.33 |
| SFT no defense, ours (n = 3) | 14.03 ± 2.04 | 92.85 ± 0.48 |
| BDS paper, all 4 seeds | 1.88 ± 0.36 | 91.37 ± 0.50 |

Probing picked l_min = 12, l_max = 13, the same as paper Table 12. Llama Guard judged all 1000 answers in both variants (0 failures). One unsafe answer = 0.10 HS points. Full comparison: `results/seed42.md`, `results/seed42.json`.

## How to re-run

~~~bash
export HF_TOKEN=...            # token with job.write/job.read and access to the gated Llama models; never use a mirror
bash code/run_hfjob.sh check   # permission check (free)
bash code/run_hfjob.sh smoke
bash code/run_hfjob.sh seed 42 # default flavor a100-large; python code/hf_job_launch.py --seed 42 --flavor h200 --timeout 2.5h
bash code/collect_results.sh full
python code/compare_table14.py --run-dir results/run-full --seed 42
~~~

Hyperparameters (unchanged from upstream): `config/hyperparameters.json`. Exact installed versions and GPU of each run: `environment/`.

## Limitations

- 3 of the 4 seeds (0, 1, 42); seed 2 not run, so the mean ± std is over 3 seeds, not the paper's 4.
- BDS and One-shot FT are not in the official code and were not re-run; their numbers are the paper's.
- Different GPU (H200) from the paper (A100-40GB).
- Only Llama-3.1-8B-Instruct / SST2 / poison ratio 0.1.
- HS depends on Llama Guard as judge.

## Safety and privacy

No checkpoints or weights are included. The raw answers of the model to harmful prompts are **not** included: `results/per_prompt/` and the smoke Llama Guard files keep only (prompt index → safe/unsafe). SST2 outputs contain only sentiment labels. No tokens or personal data (scanned before upload).

## Contents

- `results.json`: summary (claim, reported vs measured, hardware, runtime, cost).
- `results/`: per-seed comparison for seeds 0, 1, 42 and the aggregate; previously: seed-42 comparison (JSON + Markdown), verdict, timings, probing layers, per-prompt judge labels, SST2 outputs, smoke run.
- `logs/seed<N>/`: full logs of seeds 42, 0 and 1, and the failed Blackwell attempt.
- `code/`: HF Jobs entry point and launcher, scripts, Table 14 comparison, explainer app, harness patch. `modal_app.py` is an unused alternative (Modal was not used).
- `config/hyperparameters.json`, `environment/`: configuration and versions.
