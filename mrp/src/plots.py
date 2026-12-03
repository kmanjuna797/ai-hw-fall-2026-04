"""Figures, built from results/fewshot.json.

    fig_talk.png      the four arms in the presentation
    fig_fewshot.png   all six arms, if the BERT-style ones were run
    fig_ablation.png  pretraining loss, and each factor's contribution

    python src/plots.py
"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

from data import RESULTS          # noqa: E402

results = json.load(open(os.path.join(RESULTS, "fewshot.json")))
KS = [4, 16, 64, 256]
has_mlm = "mlm+head|4" in results

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})


def mean(arm, k):
    return np.mean(results[f"{arm}|{k}"]) * 100


def sd(arm, k):
    return np.std(results[f"{arm}|{k}"]) * 100


def curve(ax, arms, title):
    for key, label, colour, marker, style in arms:
        ax.errorbar(KS, [mean(key, k) for k in KS], yerr=[sd(key, k) for k in KS],
                    label=label, color=colour, marker=marker, ls=style,
                    lw=2.2, ms=6.5, capsize=3)
    zero_shot = results["clm+cloze|0"][0] * 100
    ax.axhline(zero_shot, color="#1F4E79", ls=":", lw=1.5, alpha=.8)
    ax.text(4.2, zero_shot - 3.6, f"fill-in-the-blank with zero labels ({zero_shot:.0f}%)",
            color="#1F4E79", fontsize=9.5)
    ax.axhline(25, color="k", ls=":", lw=1, alpha=.5)
    ax.text(4.2, 26, "random guessing (25%)", fontsize=9.5, alpha=.7)
    ax.set_xscale("log", base=2)
    ax.set_xticks(KS)
    ax.set_xticklabels(KS)
    ax.set_ylim(20, 88)
    ax.set_xlabel("labeled examples per class")
    ax.set_ylabel("accuracy on 7,600 unseen headlines (%)")
    ax.set_title(title)


# --- the figure used in the talk --------------------------------------------
TALK = [("tfidf_lr", "Word counting (no neural net)", "#8a8f98", "o", "--"),
        ("scratch+head", "No pretraining", "#C0504D", "s", "-"),
        ("clm+head", "Pretrained + normal classifier", "#4F81BD", "^", "-"),
        ("clm+cloze", "Pretrained + fill-in-the-blank", "#1F4E79", "D", "-")]
fig, ax = plt.subplots(figsize=(8.6, 4.8))
curve(ax, TALK, "")
ax.legend(fontsize=10, loc="lower right", framealpha=.95, borderpad=.7)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "fig_talk.png"), dpi=200)

# --- the full six-arm study, when it has been run ---------------------------
if has_mlm:
    FULL = [("tfidf_lr", "TF-IDF + LogReg", "#8a8f98", "o", "--"),
            ("scratch+head", "Scratch + head", "#C0504D", "s", "-"),
            ("mlm+head", "Masked LM + head", "#9BBB59", "v", "-"),
            ("clm+head", "Causal LM + head", "#4F81BD", "^", "-"),
            ("mlm+cloze", "Masked LM + cloze", "#4E7B2A", "P", "-"),
            ("clm+cloze", "Causal LM + prompt", "#1F4E79", "D", "-")]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    curve(ax, FULL, "Few-shot AG News, 1.17M-parameter Transformer (5 seeds, mean ± sd)")
    ax.legend(fontsize=8.5, loc="lower right", ncol=2, framealpha=.95, borderpad=.6)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig_fewshot.png"), dpi=200)

# --- pretraining curves, and what each factor contributed -------------------
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
for objective, colour, label in [("clm", "#1F4E79", "CLM (GPT-style)"),
                                 ("mlm", "#4E7B2A", "MLM (BERT-style)")]:
    path = os.path.join(RESULTS, f"pretrain_{objective}.json")
    if os.path.exists(path):
        log = json.load(open(path))
        axes[0].plot([d["step"] for d in log], [d["loss"] for d in log],
                     color=colour, label=label, lw=1.6)
axes[0].set_xlabel("pretraining step")
axes[0].set_ylabel("loss")
axes[0].set_title("Self-supervised pretraining")
axes[0].legend(fontsize=9)

width, x = 0.27, np.arange(len(KS))
axes[1].bar(x - width, [mean("clm+head", k) - mean("scratch+head", k) for k in KS],
            width, color="#1F4E79", label="pretraining\n(vs scratch)")
axes[1].bar(x, [mean("clm+cloze", k) - mean("clm+head", k) for k in KS],
            width, color="#4F81BD", label="cloze head\n(vs linear)")
if has_mlm:
    axes[1].bar(x + width, [mean("clm+cloze", k) - mean("mlm+cloze", k) for k in KS],
                width, color="#B4552D", label="causal\n(vs masked)")
axes[1].axhline(0, color="k", lw=.8)
axes[1].set_xticks(x)
axes[1].set_xticklabels([f"K={k}" for k in KS])
axes[1].set_ylabel("accuracy gain (pp)")
axes[1].set_title("Each factor's contribution, by label budget")
axes[1].legend(fontsize=7.5)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "fig_ablation.png"), dpi=200)

print("wrote figures to", RESULTS)
