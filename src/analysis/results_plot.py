"""Result graphs from Student B's evaluation (for the report and slides).

Inputs (in --results, default results/):
  metrics.csv                     one row per model x label fraction
  preds_<model>_100pct.csv        one row per test photo (for confusion matrices)

Creates:
  label_efficiency.png            balanced accuracy and macro AUROC vs % of labels
  per_class_recall_100pct.png     recall of each class, per model, at 100% labels
  confusion_matrices_100pct.png   one confusion matrix per model, at 100% labels

"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

REPO_ROOT = Path(__file__).resolve().parents[2]

# Same names, colours and line styles as confidence_analysis.py
MODELS = {
    "dino_custom": ("Ours (DINO on Set 1)", "#257de0", "-", "o"),
    "dino_imagenet": ("DINO ImageNet", "#f47230", "--", "s"),
    "dinov2": ("DINOv2", "#00b894", "-.", "^"),
    "imagenet": ("ImageNet (supervised)", "#f2a600", ":", "D"),
}
FRACTIONS = ["1pct", "10pct", "25pct", "100pct"]
CLASSES = ["Normal", "Variation", "OPMD", "Cancer"]
RECALL_COLUMNS = ["recall_normal", "recall_variation", "recall_opmd", "recall_cancer"]
TEXT, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#1757ac", "#0e3d7e"])


def style(ax, title, xlabel="", ylabel="", grid_axis="y"):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY)


def label_efficiency(metrics, out):
    """Main project figure: score vs amount of labels, one line per model."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(FRACTIONS))
    n_train = metrics.drop_duplicates("fraction").set_index("fraction")["n_train"]
    tick_labels = [f"{f.replace('pct', '%')}\n({n_train[f]} photos)" for f in FRACTIONS]
    panels = [("balanced_accuracy", "Balanced accuracy", 0.25),
              ("macro_auroc", "Macro AUROC", 0.5)]
    for ax, (column, title, chance) in zip(axes, panels):
        for key, (name, colour, ls, marker) in MODELS.items():
            rows = metrics[metrics["model"] == key].set_index("fraction").reindex(FRACTIONS)
            ax.plot(x, rows[column], color=colour, linestyle=ls, linewidth=2, marker=marker,
                    markersize=7, markerfacecolor="white", markeredgewidth=1.8, label=name)
            if key == "dino_custom":  # label only our line, to keep the chart readable
                for xi, value in zip(x, rows[column]):
                    ax.annotate(f"{value:.2f}", (xi, value), xytext=(0, 9), textcoords="offset points",
                                ha="center", fontsize=8.5, color=TEXT)
        ax.axhline(chance, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (2, 3)))
        ax.text(x[-1] + 0.15, chance, "chance", va="center", fontsize=8, color=TEXT_SECONDARY)
        ax.set_xticks(x, tick_labels)
        ax.set_xlim(-0.3, x[-1] + 0.45)
        ax.set_ylim(chance - 0.05, 1.0)
        style(ax, title, "Labels used for training the classifier", title)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False, fontsize=10, labelcolor=TEXT)
    fig.suptitle("Label efficiency on SMART-OM test set (linear probe, 4 classes)",
                 x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "label_efficiency.png", dpi=200)
    plt.close(fig)


def per_class_recall(metrics, class_counts, out):
    """Grouped bars: recall of each class for each model, at 100% labels."""
    rows = metrics[metrics["fraction"] == "100pct"].set_index("model")
    fig, ax = plt.subplots(figsize=(10, 5.4))
    n_models = len(MODELS)
    width = 0.8 / n_models
    x = np.arange(len(CLASSES))
    for i, (key, (name, colour, _, _)) in enumerate(MODELS.items()):
        values = rows.loc[key, RECALL_COLUMNS].to_numpy(dtype=float)
        ax.bar(x - 0.4 + width * (i + 0.5), values, width=width * 0.9, color=colour,
               edgecolor="white", linewidth=1, label=name)
    ax.set_xticks(x, [f"{c}\n(n = {class_counts[c]})" for c in CLASSES])
    ax.set_ylim(0, 1.08)
    style(ax, "Recall per class at 100% labels", "", "Recall (share of photos found)")
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, fontsize=9, ncol=4, labelcolor=TEXT,
               loc="lower center", bbox_to_anchor=(0.5, 0.05))
    fig.text(0.01, 0.01, f"Cancer has only {class_counts['Cancer']} test photos and OPMD "
             f"{class_counts['OPMD']}: their recalls change in large steps "
             f"(1 photo = {1 / class_counts['Cancer']:.0%} for cancer).",
             fontsize=8.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out / "per_class_recall_100pct.png", dpi=200)
    plt.close(fig)


def confusion_matrices(preds, out):
    """One confusion matrix per model: rows = true class, columns = predicted class."""
    fig, axes = plt.subplots(1, len(preds), figsize=(4.2 * len(preds), 5.0))
    for ax, (key, table) in zip(np.atleast_1d(axes), preds.items()):
        counts = pd.crosstab(table["label"], table["pred_label"]).reindex(
            index=range(4), columns=range(4), fill_value=0).to_numpy()
        share = counts / counts.sum(axis=1, keepdims=True)  # row-normalised: recall on the diagonal
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                colour = "white" if share[i, j] > 0.55 else TEXT
                ax.text(j, i, f"{counts[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                        fontsize=8.5, color=colour)
        ax.set_xticks(range(4), CLASSES, rotation=30)
        ax.set_yticks(range(4), CLASSES)
        style(ax, MODELS[key][0], "Predicted class", "True class", grid_axis=None)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle("Confusion matrices at 100% labels (count and share of each true class)",
                 x=0.01, y=0.99, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(out / "confusion_matrices_100pct.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=REPO_ROOT / "results")
    parser.add_argument("--out", default=None, help="output folder (default: same as --results)")
    args = parser.parse_args()
    results = Path(args.results)
    out = Path(args.out) if args.out else results
    out.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(results / "metrics.csv")
    preds = {key: pd.read_csv(results / f"preds_{key}_100pct.csv") for key in MODELS
             if (results / f"preds_{key}_100pct.csv").exists()}
    any_preds = next(iter(preds.values()))
    class_counts = dict(zip(CLASSES, any_preds["label"].value_counts().reindex(range(4), fill_value=0)))

    label_efficiency(metrics, out)
    per_class_recall(metrics, class_counts, out)
    confusion_matrices(preds, out)
    print(f"Test photos per class: {class_counts}")
    print(f"Saved in {out}: label_efficiency.png, per_class_recall_100pct.png, confusion_matrices_100pct.png")


if __name__ == "__main__":
    main()