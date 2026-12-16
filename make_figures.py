"""Render all report figures from reports/experiments/*.json and models/final.

    python make_figures.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from gridstab import config as C
from gridstab.data import load_raw

EXP = C.REPORTS_DIR / "experiments"
C.FIG_DIR.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
MUTED = "#b9c4d0"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
    "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "axes.linewidth": 1, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11.5, "axes.titlelocation": "left",
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK2, fontsize=9, va="bottom")


# ------------------------------------------------------------------- ablation
def fig_ablation():
    s = pd.read_csv(EXP / "ablation_summary.csv")
    err = (1 - s.accuracy_mean) * 100
    sd = s.accuracy_std * 100
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = [MUTED] * (len(s) - 1) + [BLUE]
    y = np.arange(len(s))[::-1]
    ax.barh(y, err, xerr=sd, color=colors, height=0.55, edgecolor="white", linewidth=2,
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
    for yi, e, a in zip(y, err, s.accuracy_mean):
        ax.text(e + sd.max() + 0.12, yi, f"{e:.2f}% error  ·  {a * 100:.2f}% acc",
                va="center", fontsize=9, color=INK)
    ax.set_yticks(y, s.stage)
    ax.set_xlabel("Test error rate (%)  —  mean ± std over 5 seeds/splits")
    ax.set_xlim(0, err.max() * 1.75)
    ax.grid(axis="y", visible=False)
    ax.set_title("Physics-aware augmentation, symmetry TTA and tuning cut errors by ~70%", pad=22)
    subtitle(ax, "Cumulative ablation on held-out test sets (2,000 simulations each)")
    save(fig, "ablation_error_rate.png")


# ------------------------------------------------------------- confusion matrix
def fig_confusion():
    p = pd.read_csv(EXP / "test_predictions.csv")
    cm = confusion_matrix(p.y_true, p.p_unstable >= 0.5)
    cmap = LinearSegmentedColormap.from_list("blue", ["#f3f8fe", "#84b9f3", "#1757ac"])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap=cmap)
    ax.grid(False)
    labels = ["Stable", "Unstable"]
    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            ax.text(j, i, f"{v}\n{v / cm[i].sum() * 100:.1f}%", ha="center", va="center",
                    color="white" if v > cm.max() / 2 else INK, fontsize=11,
                    fontweight="bold")
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Final ANN — confusion matrix", pad=22)
    subtitle(ax, "Held-out test set, seed 42 (row % = per-class recall)")
    save(fig, "confusion_matrix.png")


# ----------------------------------------------------------------- ROC and PR
def fig_roc_pr():
    p = pd.read_csv(EXP / "test_predictions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for col, name, color in [("p_unstable_baseline", "Baseline ANN", ORANGE),
                             ("p_unstable", "Enhanced ANN", BLUE)]:
        fpr, tpr, _ = roc_curve(p.y_true, p[col])
        pr, rc, _ = precision_recall_curve(p.y_true, p[col])
        from sklearn.metrics import auc, average_precision_score
        axes[0].plot(fpr, tpr, color=color, lw=2, label=f"{name}  (AUC {auc(fpr, tpr):.4f})")
        axes[1].plot(rc, pr, color=color, lw=2,
                     label=f"{name}  (AP {average_precision_score(p.y_true, p[col]):.4f})")
    axes[0].plot([0, 1], [0, 1], ls=(0, (6, 4)), lw=1.5, color=INK2)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate (unstable)")
    axes[0].set_title("ROC curve")
    axes[1].set(xlabel="Recall (unstable)", ylabel="Precision", ylim=(0.8, 1.005))
    axes[1].set_title("Precision–recall curve")
    for ax in axes:
        ax.legend(loc="lower right" if ax is axes[0] else "lower left", fontsize=8.5)
    save(fig, "roc_pr_curves.png")


# --------------------------------------------------------------- training curve
def fig_training():
    h = json.loads((C.MODELS_DIR / "final" / "history.json").read_text())
    ep = np.arange(1, len(h["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].plot(ep, h["loss"], color=BLUE, lw=2, label="Train")
    axes[0].plot(ep, h["val_loss"], color=ORANGE, lw=2, label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Binary cross-entropy", yscale="log")
    axes[0].set_title("Loss")
    axes[1].plot(ep, h["accuracy"], color=BLUE, lw=2, label="Train")
    axes[1].plot(ep, h["val_accuracy"], color=ORANGE, lw=2, label="Validation")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy", ylim=(0.9, 1.0))
    axes[1].set_title("Accuracy")
    for ax in axes:
        ax.legend()
    save(fig, "training_curves.png")


# ----------------------------------------------------------------- robustness
def fig_noise():
    f = json.loads((EXP / "final.json").read_text())
    d = pd.DataFrame(f["noise"])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, color in [("Baseline ANN", ORANGE), ("Enhanced ANN", BLUE)]:
        s = d[d.model == name]
        ax.errorbar(s.sigma * 100, s.accuracy_mean * 100, yerr=s.accuracy_std * 100,
                    color=color, lw=2, marker="o", ms=6, capsize=3, label=name,
                    markeredgecolor="white", markeredgewidth=1.5)
    ax.set(xlabel="Gaussian input noise (% of each feature's std)",
           ylabel="Test accuracy (%)")
    ax.legend()
    ax.set_title("Robustness to measurement noise", pad=22)
    subtitle(ax, "Mean ± std over 5 noise draws, seed-42 test set")
    save(fig, "noise_robustness.png")


# ----------------------------------------------------------------- baselines
def fig_baselines():
    b = pd.read_csv(EXP / "baselines_summary.csv")
    a = pd.read_csv(EXP / "ablation_summary.csv")
    fin = a[a.stage == "+ Tuned ANN (final)"].iloc[0]
    rows = [(m, r.accuracy_mean, r.accuracy_std) for m, r in zip(b.model, b.itertuples())]
    rows.append(("Enhanced ANN (this work)", fin.accuracy_mean, fin.accuracy_std))
    rows.sort(key=lambda r: r[1])
    names, acc, sd = zip(*rows)
    err = (1 - np.array(acc)) * 100
    fig, ax = plt.subplots(figsize=(8, 4.4))
    y = np.arange(len(rows))
    colors = [BLUE if "this work" in n else MUTED for n in names]
    ax.barh(y, err, xerr=np.array(sd) * 100, color=colors, height=0.55,
            edgecolor="white", linewidth=2,
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
    for yi, e, s_, a_ in zip(y, err, np.array(sd) * 100, acc):
        ax.text(e + s_ + 0.3, yi, f"{a_ * 100:.2f}%", va="center", fontsize=9)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("Test error rate (%)  —  mean ± std over 5 seeds (label: accuracy)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, err.max() * 1.2)
    ax.set_title("Enhanced ANN vs classical ML", pad=22)
    subtitle(ax, "Same splits for every model; '+ aug/TTA' = same symmetry tricks")
    save(fig, "model_comparison.png")


# ----------------------------------------------------------- feature importance
def fig_importance():
    f = json.loads((EXP / "final.json").read_text())
    d = pd.DataFrame(f["importance"]).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    group_color = {"tau": BLUE, "p": ORANGE, "g": AQUA}
    cols = [group_color["tau" if c.startswith("tau") else c[0]] for c in d.feature]
    ax.barh(d.feature, d.importance_mean * 100, xerr=d.importance_std * 100,
            color=cols, height=0.6, edgecolor="white", linewidth=2,
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    ax.set_xlabel("Accuracy drop when feature is shuffled (percentage points)")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="τ  reaction time"),
                       Patch(color=ORANGE, label="p  nominal power"),
                       Patch(color=AQUA, label="g  price elasticity")],
              loc="lower right")
    ax.set_title("Permutation feature importance", pad=22)
    subtitle(ax, "Final ANN, seed-42 test set, 5 shuffles per feature")
    save(fig, "feature_importance.png")


# ---------------------------------------------------------------------- EDA
def fig_eda():
    df = load_raw()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [1, 2.2]})
    counts = df.stabf.value_counts().reindex(["stable", "unstable"])
    axes[0].bar(["Stable", "Unstable"], counts.values, color=BLUE, width=0.55)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 120, f"{v:,}\n({v / len(df) * 100:.1f}%)", ha="center",
                     fontsize=9)
    axes[0].set_ylim(0, counts.max() * 1.25)
    axes[0].grid(axis="x", visible=False)
    axes[0].set_title("Class balance (10,000 sims)")
    corr = df[C.RAW_FEATURES].corrwith(df[C.TARGET_CONT])
    axes[1].bar(corr.index, corr.values, color=[RED if v > 0 else BLUE for v in corr],
                width=0.6)
    axes[1].axhline(0, color=INK2, lw=1)
    axes[1].set_ylabel("Pearson r with stab")
    axes[1].grid(axis="x", visible=False)
    axes[1].set_title("Linear correlation with stability root (red = destabilising)")
    save(fig, "eda_overview.png")


if __name__ == "__main__":
    fig_eda()
    fig_ablation()
    fig_confusion()
    fig_roc_pr()
    fig_training()
    fig_noise()
    fig_baselines()
    fig_importance()
