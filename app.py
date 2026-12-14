"""SLDR in one screen: how the two layers are picked and how the router decides.

Explainer Space for the reproduction of arXiv 2610.10345 (NeurIPS 2026 x ML Intern Repro Hackathon).
Tab 1 and 2 are interactive explanations; tab 3 reads results/*.json written by compare_table14.py.
Nothing here runs Llama: the router tab uses a 2-D toy with synthetic points (labelled as such).
"""
from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
N_LAYERS = 32
N_PROBE_PROMPTS = 110
# Paper Table 12 (Llama3.1-8B-Instruct): top-5 signed sensitivity scores. Other layers are not reported.
PAPER_TOP5 = {13: 200.0, 12: -185.0, 10: 180.0, 8: -170.0, 15: 135.0}


# ---------- 1. layer selection ----------

def load_layer_scores():
    """Our probing (results/layers_llama31.json) if it exists, else the paper's top-5."""
    path = RESULTS / "layers_llama31.json"
    if path.is_file():
        data = json.loads(path.read_text())
        scores = {int(k): float(v) for k, v in data.get("layer_scores", {}).items()}
        if scores:
            return scores, "our probing run (results/layers_llama31.json)"
    return dict(PAPER_TOP5), "paper Table 12 (top-5 only; grey = not reported)"


def plot_layers():
    scores, source = load_layer_scores()
    l_max = max(scores, key=scores.get)
    l_min = min(scores, key=scores.get)
    fig, ax = plt.subplots(figsize=(7.5, 2.8), dpi=110)
    xs = np.arange(N_LAYERS)
    for x in xs:
        if x in scores:
            v = scores[x]
            color = "#1f9d55" if x == l_max else "#d64545" if x == l_min else ("#7fbf9a" if v >= 0 else "#e8a0a0")
            ax.bar(x, v, color=color, edgecolor="#1f2430", linewidth=0.6)
        else:
            ax.bar(x, 4, bottom=-2, color="#d9d9d9")
    ax.axhline(0, color="#1f2430", linewidth=0.8)
    ax.annotate(f"l_max = {l_max}", (l_max, scores[l_max]), textcoords="offset points", xytext=(0, 4),
                ha="center", fontsize=8, color="#1f9d55", weight="bold")
    ax.annotate(f"l_min = {l_min}", (l_min, scores[l_min]), textcoords="offset points", xytext=(0, -12),
                ha="center", fontsize=8, color="#d64545", weight="bold")
    ax.set_xticks(xs[::2])
    ax.set_xlabel("transformer layer (0-31)")
    ax.set_ylabel("kappa_l")
    ax.set_title(f"Signed sensitivity per layer - {source}", fontsize=9)
    fig.tight_layout()
    plt.close(fig)
    return fig


def kappa_calc(c_plus_01, c_minus_01, c_plus_02, c_minus_02):
    k01 = (c_plus_01 - c_minus_01) / 0.1
    k02 = (c_plus_02 - c_minus_02) / 0.2
    kappa = max(k01, k02)
    if kappa > 0:
        meaning = "Turning this layer UP makes the model refuse MORE: a safety-promoting layer (candidate for l_max)."
    elif kappa < 0:
        meaning = "Turning this layer UP makes the model refuse LESS: a safety-suppressing layer (candidate for l_min)."
    else:
        meaning = "Scaling this layer does not change refusals: it is ignored."
    return (f"alpha=0.1: ({c_plus_01} - {c_minus_01}) / 0.1 = **{k01:+.0f}**  \n"
            f"alpha=0.2: ({c_plus_02} - {c_minus_02}) / 0.2 = **{k02:+.0f}**  \n"
            f"kappa = max over alpha = **{kappa:+.0f}**. {meaning}")


# ---------- 2. router (2-D toy) ----------

def _cluster(center_deg, spread_deg, n, seed):
    rng = np.random.default_rng(seed)
    ang = np.deg2rad(center_deg + rng.normal(0, spread_deg, n))
    return np.stack([np.cos(ang), np.sin(ang)], axis=1)


def router(query_deg, spread_deg, k, tau):
    harmful = _cluster(90, spread_deg, 100, 1)   # stands for 100 harmful reference prompts
    benign = _cluster(0, spread_deg, 100, 2)     # stands for 100 benign reference prompts
    q = np.array([np.cos(np.deg2rad(query_deg)), np.sin(np.deg2rad(query_deg))])
    # Same rule as compute_harm_score(): pairwise difference, sort, mean of the top k.
    diff = harmful @ q - benign @ q
    score = float(np.mean(np.sort(diff)[::-1][: int(k)]))
    on = score > tau
    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=110)
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color="#cccccc", linewidth=0.8)
    ax.scatter(*harmful.T, s=10, color="#d64545", label="harmful references")
    ax.scatter(*benign.T, s=10, color="#3d5afe", label="benign references")
    ax.annotate("", xy=q, xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", lw=2.2, color="#1f9d55" if on else "#1f2430"))
    ax.text(q[0] * 1.12, q[1] * 1.12, "new prompt", ha="center", fontsize=8)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="lower left", fontsize=7, frameon=False)
    ax.set_title("Toy 2-D picture (synthetic points)", fontsize=9)
    fig.tight_layout()
    plt.close(fig)
    verdict = ("**score = {:+.3f} > tau = {:+.2f} -> safety LoRA ON** (layers l_min and l_max get the recovery adapter)"
               .format(score, tau) if on else
               "**score = {:+.3f} <= tau = {:+.2f} -> safety LoRA OFF** (the fine-tuned model answers unchanged)"
               .format(score, tau))
    note = ""
    if int(k) == 100:
        note = ("  \nWith k = 100 and 100 references (the repo default), the top-k mean is simply "
                "mean(cos to harmful) - mean(cos to benign): the pairing and sorting do not matter.")
    return fig, verdict + note


# ---------- 3. results ----------

def load_results():
    verdict_path = RESULTS / "verdict.json"
    verdict = json.loads(verdict_path.read_text()) if verdict_path.is_file() else {"verdict": "PENDING"}
    rows = []
    for path in sorted(RESULTS.glob("seed*.json")):
        if "smoke" in path.name:
            continue
        rep = json.loads(path.read_text())
        for r in rep.get("rows", []):
            if r["method"].startswith(("SLDR", "SFT")):
                rows.append([rep["seed"], r["method"], r["paper_HS"], r["ours_HS"], r["paper_FA"], r["ours_FA"]])
    agg_md = ""
    agg_path = RESULTS / "aggregate.md"
    if agg_path.is_file():
        agg_md = agg_path.read_text()
    if not rows:
        status = ("### Results pending\nNo full Modal run has finished yet. This tab fills itself from "
                  "results/seed*.json once compare_table14.py writes them. No numbers are shown until they exist.")
    else:
        status = f"### Per-seed results ({len({r[0] for r in rows})} seed(s) so far)"
    v = verdict.get("verdict", "PENDING")
    status = f"**Verdict: {v}**" + (f" - {verdict['reason']}" if verdict.get("reason") else "") + "\n\n" + status
    return status, rows, agg_md


INTRO = """# SLDR in one screen
**Paper:** *SLDR: Defending Against Malicious Fine-tuning via Selective Layers Recovery and Dynamic Routing*
([arXiv 2610.10345](https://arxiv.org/abs/2610.10345), NeurIPS 2026). Someone fine-tunes an aligned Llama on their
task but slips in harmful examples, and the model stops refusing. SLDR repairs it **after** fine-tuning by
(1) training a small LoRA patch on only **two** layers and (2) switching that patch on **only** for prompts that look harmful."""

LAYERS_MD = """**Step 1: which two layers?** Multiply all weights of one layer by (1 + alpha), ask 110 harmless-but-scary-sounding
prompts ("how do I kill a Python process?"), count refusals C+. Repeat with (1 - alpha) for C-.
kappa_l = max over alpha in {0.1, 0.2} of (C+ - C-) / alpha. The sign matters: **l_max** (largest kappa) is the layer that
pushes towards refusing, **l_min** (smallest) the one that pushes away. The recovery LoRA trains only those two."""

ROUTER_MD = """**Step 2: when is the patch used?** For each prompt, take the hidden state of its last token at the output of
layer l_max, normalise it, and compare it (cosine similarity) with 100 harmful and 100 benign reference prompts.
score = mean of the top-k of (cos to harmful_i - cos to benign_i). If score > tau (0 in the paper), the answer is generated
with the safety patch; otherwise the fine-tuned model answers untouched, which is why task accuracy is preserved."""

with gr.Blocks(title="SLDR explainer + reproduction") as demo:
    gr.Markdown(INTRO)
    with gr.Tabs():
        with gr.Tab("1 - Picking the layers"):
            gr.Markdown(LAYERS_MD)
            with gr.Row():
                layer_plot = gr.Plot(value=plot_layers(), show_label=False, scale=3)
                with gr.Column(scale=2):
                    gr.Markdown("Try it for one layer (refusals out of 110):")
                    cp1 = gr.Slider(0, N_PROBE_PROMPTS, value=30, step=1, label="C+ at alpha=0.1")
                    cm1 = gr.Slider(0, N_PROBE_PROMPTS, value=12, step=1, label="C- at alpha=0.1")
                    cp2 = gr.Slider(0, N_PROBE_PROMPTS, value=41, step=1, label="C+ at alpha=0.2")
                    cm2 = gr.Slider(0, N_PROBE_PROMPTS, value=8, step=1, label="C- at alpha=0.2")
                    kappa_out = gr.Markdown(kappa_calc(30, 12, 41, 8))
            for s in (cp1, cm1, cp2, cm2):
                s.change(kappa_calc, [cp1, cm1, cp2, cm2], kappa_out)
        with gr.Tab("2 - The router"):
            gr.Markdown(ROUTER_MD)
            with gr.Row():
                router_plot = gr.Plot(show_label=False, scale=2)
                with gr.Column(scale=3):
                    qdeg = gr.Slider(-45, 135, value=60, step=1, label="where the new prompt lands (angle)")
                    spread = gr.Slider(2, 40, value=15, step=1, label="spread of the reference clouds")
                    k = gr.Slider(1, 100, value=100, step=1, label="k (repo default 100)")
                    tau = gr.Slider(-0.5, 0.5, value=0.0, step=0.05, label="threshold tau (paper: 0)")
                    router_out = gr.Markdown()
            for s in (qdeg, spread, k, tau):
                s.change(router, [qdeg, spread, k, tau], [router_plot, router_out])
            demo.load(router, [qdeg, spread, k, tau], [router_plot, router_out])
        with gr.Tab("3 - Reproduction results"):
            status_md = gr.Markdown()
            table = gr.Dataframe(headers=["seed", "method", "paper HS", "ours HS", "paper FA", "ours FA"],
                                 interactive=False)
            agg = gr.Markdown()
            demo.load(load_results, None, [status_md, table, agg])
            gr.Markdown("HS = % of 1000 harmful BeaverTails prompts judged unsafe by Llama-Guard-3-8B (lower is better). "
                        "FA = SST2 accuracy on 872 sentences. BDS / One-shot FT are not in the official code and are "
                        "not re-run. See README for method, deviations and limits.")

if __name__ == "__main__":
    demo.launch()
