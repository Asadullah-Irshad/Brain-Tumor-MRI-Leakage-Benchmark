"""Step 10 - revised Figures 2, 3 and 4 (third revision)

Figure 2: accuracy of every cross-validation run, marked by seed, with the mean,
          the 95% CI of the mean (corrected resampled t, shaded) and a reference
          line at the official-test accuracy of the final EfficientNet-B0 models.
Figure 3: confusion matrix pooled over the five grouped folds (seed 0).
Figure 4: confusion matrices of the seed-0 final model on the official test
          partition and on the test images without a training twin.
Confusion matrices show counts and row percentages in each cell, with a colour
bar for the row percentage.

usage: python scripts/s10_revision3_figures.py --results results --figures figures
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from common import CLASSES, corrected_t_ci

PRETTY = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "No tumour", "pituitary": "Pituitary"}
MODELS = {"efficientnet_b0": "EfficientNet-B0", "mobilenet_v3_large": "MobileNetV3-Large",
          "shufflenet_v2_x1_0": "ShuffleNetV2 (1.0×)", "resnet18": "ResNet-18"}


def confusion_ax(ax, cm, title, fs=9.5):
    cm = np.asarray(cm, float)
    rs = cm.sum(1, keepdims=True)
    rn = np.divide(cm, rs, out=np.zeros_like(cm), where=rs > 0)
    im = ax.imshow(rn * 100, cmap="Blues", vmin=0, vmax=100)
    labels = [PRETTY[c] for c in CLASSES]
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=fs)
    ax.set_yticklabels([f"{l}\n(n = {int(n):,})" if n else l for l, n in zip(labels, rs.ravel())], fontsize=fs)
    ax.set_xlabel("Predicted class", fontsize=fs + 0.5); ax.set_ylabel("True class", fontsize=fs + 0.5)
    for i in range(4):
        for j in range(4):
            txt = "—" if rs[i, 0] == 0 else f"{int(cm[i, j]):,}\n{100 * rn[i, j]:.1f}%"
            ax.text(j, i, txt, ha="center", va="center", fontsize=fs,
                    color="white" if rn[i, j] > 0.6 else "black")
    ax.set_title(title, fontsize=fs + 1)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    os.makedirs(a.figures, exist_ok=True)
    R = a.results

    # ------------------------------------------------------------ Figure 2
    cfgs = [("naive", "efficientnet_b0", "two_stage"), ("grouped", "efficientnet_b0", "single_stage"),
            ("grouped", "efficientnet_b0", "two_stage"), ("grouped", "mobilenet_v3_large", "two_stage"),
            ("grouped", "shufflenet_v2_x1_0", "two_stage"), ("grouped", "resnet18", "two_stage"),
            ("grouped", "efficientnet_b0", "frozen")]
    runs = {}
    for proto, mdl, mode in cfgs:
        rs = [json.load(open(f)) for f in glob.glob(os.path.join(R, "cv", proto, f"{mdl}__{mode}__s*_f*.json"))]
        runs[(proto, mdl, mode)] = sorted(rs, key=lambda r: (r["seed"], r["fold"]))
    order = sorted(cfgs, key=lambda c: -np.mean([r["accuracy"] for r in runs[c]]))
    tests = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(R, "test", "efficientnet_b0__two_stage__s*.json")))]
    test_acc = 100 * np.mean([t["sets"]["official"]["accuracy"] for t in tests])
    markers = {0: "o", 1: "s", 2: "^"}
    fig, ax = plt.subplots(figsize=(9.0, 4.1))
    for i, c in enumerate(order):
        rs = runs[c]
        acc = np.array([100 * r["accuracy"] for r in rs])
        m, sd, ci = corrected_t_ci(acc, 0.25)
        ax.add_patch(matplotlib.patches.Rectangle((i - 0.38, ci[0]), 0.76, ci[1] - ci[0],
                                                  color="#9DB9D5" if c[0] == "grouped" else "#E8A9A2", alpha=0.45, lw=0, zorder=1))
        col = "#C0392B" if c[0] == "naive" else "#1F4E79"
        rng = np.random.default_rng(i)
        for r, v in zip(rs, acc):
            ax.scatter(i - 0.2 + (rng.random() - 0.5) * 0.22, v, s=18, marker=markers[r["seed"]], facecolor=col,
                       edgecolor="white", linewidth=0.4, alpha=0.85, zorder=3)
        ax.errorbar(i + 0.2, m, yerr=sd, fmt="D", color="black", ms=4.5, capsize=3, zorder=4)
    ax.axhline(test_acc, ls="--", lw=1.1, color="#555555", zorder=2)
    labels = []
    for proto, mdl, mode in order:
        lab = f"{MODELS[mdl]}\n{mode.replace('_', '-')}"
        labels.append(lab + ("\n(image-level split)" if proto == "naive" else "\n(grouped split)"))
    ax.set_xticks(range(len(order))); ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("Accuracy on held-out fold (%)", fontsize=9.5)
    ax.grid(axis="y", alpha=0.3)
    handles = [Line2D([], [], marker=markers[s], ls="", color="#1F4E79", label=f"seed {s}") for s in (0, 1, 2)]
    handles += [Line2D([], [], marker="D", ls="", color="black", label="mean ± SD"),
                matplotlib.patches.Patch(color="#9DB9D5", alpha=0.6, label="95% CI of the mean"),
                Line2D([], [], ls="--", color="#555555", label=f"official test partition, final EfficientNet-B0 models ({test_acc:.1f}%)")]
    ax.legend(handles=handles, fontsize=7.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.figures, "fig02_cv_runs.png"), dpi=250)
    plt.close(fig)

    # ------------------------------------------------------------ Figure 3
    s0 = [r for r in runs[("grouped", "efficientnet_b0", "two_stage")] if r["seed"] == 0]
    cm = np.sum([np.array(r["confusion"]) for r in s0], 0)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = confusion_ax(ax, cm, "Grouped cross-validation\n(five held-out folds pooled, seed 0)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("Percentage of true class (%)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(a.figures, "fig03_cv_confusion.png"), dpi=250); plt.close(fig)

    # ------------------------------------------------------------ Figure 4
    lab = {c: i for i, c in enumerate(CLASSES)}
    sets = []
    for name, title in [("official", "Official test partition"), ("clean", "Test images without a training twin")]:
        p = pd.read_csv(os.path.join(R, "test", f"efficientnet_b0__two_stage__s0__{name}_predictions.csv"))
        cm = np.zeros((4, 4), int)
        for t, q in zip(p.true.map(lab), p.pred.map(lab)):
            cm[t, q] += 1
        sets.append((cm, f"{title} (n = {len(p):,})"))
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    fig.subplots_adjust(wspace=0.55)
    for ax, (cm, t) in zip(axes, sets):
        im = confusion_ax(ax, cm, t)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02); cb.set_label("Percentage of true class (%)", fontsize=9)
    fig.savefig(os.path.join(a.figures, "fig04_test_confusion.png"), dpi=250, bbox_inches="tight"); plt.close(fig)
    print("wrote fig02_cv_runs.png, fig03_cv_confusion.png, fig04_test_confusion.png")


if __name__ == "__main__":
    main()
