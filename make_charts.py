"""Render charts for the arXiv:2601.00814 reproduction from results.json.

Produces three PNGs into both `images/` (committed to the repo) and
`.openresearch/artifacts/` (so they are downloadable as run artifacts):

  1. baseline_vs_cider.png  - P/R/F1: string-match baseline vs Full CIDER-LM.
  2. ablation_f1.png        - F1 per ablation config (LaBSE encoder).
  3. paper_table1.png       - our reproduced gap vs the paper's Table I baselines.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_DIRS = [os.path.join(HERE, "images"),
            os.path.join(HERE, ".openresearch", "artifacts")]
for d in IMG_DIRS:
    os.makedirs(d, exist_ok=True)


def save(fig, name):
    for d in IMG_DIRS:
        fig.savefig(os.path.join(d, name), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def main():
    with open(os.path.join(HERE, "results.json")) as f:
        R = json.load(f)

    # 1. Baseline vs CIDER-LM (P/R/F1) ------------------------------------- #
    mc = R["main_claim"]
    metrics = ["precision", "recall", "f1"]
    labels = ["Precision", "Recall", "F1"]
    base = [R["main_claim"]["String Match (baseline)"][m] for m in metrics]
    cider = [R["main_claim"]["CIDER-LM (Full, LaBSE)"][m] for m in metrics]
    x = np.arange(len(labels)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    b1 = ax.bar(x - w/2, base, w, label="String Match (baseline)", color="#bdbdbd")
    b2 = ax.bar(x + w/2, cider, w, label="CIDER-LM (Full, LaBSE)", color="#1f77b4")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title("Cross-lingual ontology alignment (EN\u2013DE)\n"
                 "contextual embeddings vs. lexical matching")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f"{r.get_height():.2f}", (r.get_x()+r.get_width()/2,
                        r.get_height()), ha="center", va="bottom", fontsize=9)
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "baseline_vs_cider.png")

    # 2. Ablation F1 (LaBSE) ----------------------------------------------- #
    abl = R["ablation_labse"]
    names = list(abl.keys())
    f1s = [abl[n]["f1"] for n in names]
    colors = ["#1f77b4"] + ["#9ecae1"] * (len(names) - 1)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bars = ax.bar(names, f1s, color=colors)
    ax.set_ylim(0, 1.0); ax.set_ylabel("F1")
    ax.set_title("Component ablation (LaBSE encoder)\n"
                 "F1 is flat \u2014 a strong encoder saturates this small set")
    for r in bars:
        ax.annotate(f"{r.get_height():.3f}", (r.get_x()+r.get_width()/2,
                    r.get_height()), ha="center", va="bottom", fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.3)
    save(fig, "ablation_f1.png")

    # 3. Reproduced gap vs paper Table I ----------------------------------- #
    t1 = R["paper_table1_en_de"]
    methods = list(t1.keys())
    f1s = [t1[m]["f1"] for m in methods]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    cols = ["#bdbdbd", "#c6dbef", "#9ecae1", "#6baed6", "#1f77b4"]
    bars = ax.bar(methods, f1s, color=cols[:len(methods)])
    ax.axhline(R["main_claim"]["CIDER-LM (Full, LaBSE)"]["f1"], ls="--",
               color="#d62728",
               label=f"our repro CIDER-LM F1={R['main_claim']['CIDER-LM (Full, LaBSE)']['f1']:.2f}")
    ax.set_ylim(0, 1.0); ax.set_ylabel("F1")
    ax.set_title("Paper Table I (EN\u2013DE) baselines vs. our reproduction")
    for r in bars:
        ax.annotate(f"{r.get_height():.2f}", (r.get_x()+r.get_width()/2,
                    r.get_height()), ha="center", va="bottom", fontsize=9)
    ax.legend(loc="upper left"); ax.grid(axis="y", alpha=0.3)
    save(fig, "paper_table1.png")


if __name__ == "__main__":
    main()
