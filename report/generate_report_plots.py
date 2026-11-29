"""Generate Task B8 evaluation and dataset figures for the progress report."""

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

SPLITS_DIR = "splits"
RESULTS_DIR = "results"
FIGURES_DIR = os.path.join("report", "figures")

CLASS_NAMES = ["Normal", "Variation", "OPMD", "Oral Cancer"]
SHORT_CLASS_NAMES = ["Normal", "Variation", "OPMD", "Cancer"]

MODEL_SPECS = [
    ("imagenet", "ImageNet (ResNet-50)", "#6c757d", "o", ":", 1.8),
    ("dino_imagenet", "DINO ImageNet (ViT-S/16)", "#1f77b4", "s", "--", 2.0),
    ("dinov2", "DINOv2 Frozen (ViT-S/14)", "#ff7f0e", "^", "-.", 2.0),
    ("dino_custom", "DINO Oral — Student A (ViT-S/16)", "#2ca02c", "D", "-", 2.6),
]

FRACTIONS = ["1pct", "10pct", "25pct", "100pct"]
FRACTION_LABELS = ["1%\n(n=20)", "10%\n(n=195)", "25%\n(n=488)", "100%\n(n=1,952)"]


def resolve_preds_path(model: str, fraction: str = "100pct") -> str:
    """Locate prediction CSV whether stored in results/ or results/csv/."""
    filename = f"preds_{model}_{fraction}.csv"
    candidates = [
        os.path.join(RESULTS_DIR, "csv", filename),
        os.path.join(RESULTS_DIR, filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Prediction file not found for {model} ({fraction}): checked {candidates}")


def plot_class_distribution(train_df: pd.DataFrame, test_df: pd.DataFrame, out_path: str) -> None:
    """Fig 1: SMART-OM train vs test class counts on a log scale."""
    train_counts = [int((train_df["label"] == c).sum()) for c in range(4)]
    test_counts = [int((test_df["label"] == c).sum()) for c in range(4)]
    n_train_patients = train_df["patient_id"].nunique()
    n_test_patients = test_df["patient_id"].nunique()

    x = np.arange(len(CLASS_NAMES))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    bars_tr = ax.bar(
        x - width / 2,
        train_counts,
        width,
        label=f"Train (n={len(train_df):,}, {n_train_patients} patients)",
        color="#2b6cb0",
    )
    bars_te = ax.bar(
        x + width / 2,
        test_counts,
        width,
        label=f"Test (n={len(test_df):,}, {n_test_patients} patients)",
        color="#ed8936",
    )

    ax.set_yscale("log")
    ax.set_ylim(1, 5000)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, fontsize=10.5)
    ax.set_ylabel("Number of Images (log scale)", fontsize=10.5)
    ax.set_title("SMART-OM Class Distribution (Patient-Level 80/20 Split)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4, which="major")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, fontsize=9.5, loc="upper right")

    for bar in list(bars_tr) + list(bars_te):
        val = int(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.15,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_label_efficiency(metrics_df: pd.DataFrame, out_path: str) -> None:
    """Fig 2: Label-efficiency curves for Balanced Accuracy and Macro AUROC."""
    x = np.arange(len(FRACTIONS))
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), sharex=True)

    panels = [
        ("balanced_accuracy", "Balanced Accuracy", (0.20, 0.84)),
        ("macro_auroc", "Macro AUROC (One-vs-Rest)", (0.55, 0.98)),
    ]

    handles, labels = [], []
    for ax_idx, (col, ylabel, ylim) in enumerate(panels):
        ax = axes[ax_idx]
        for model_key, display_name, color, marker, ls, lw in MODEL_SPECS:
            sub = metrics_df[metrics_df["model"] == model_key].set_index("fraction").loc[FRACTIONS]
            vals = sub[col].values
            line, = ax.plot(
                x,
                vals,
                label=display_name,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=lw,
                markersize=7,
                zorder=4 if model_key == "dino_custom" else 3,
            )
            if ax_idx == 0:
                handles.append(line)
                labels.append(display_name)

            if model_key == "dino_custom":
                for xi, yi in zip(x, vals):
                    ax.annotate(
                        f"{yi:.3f}",
                        xy=(xi, yi),
                        xytext=(0, 9),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=8.8,
                        fontweight="bold",
                        color=color,
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(FRACTION_LABELS, fontsize=9.5)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_xlabel("Labelled Training Fraction", fontsize=10.5)
        ax.set_title(ylabel, fontsize=11.5, fontweight="bold", pad=8)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Label-Efficiency Curves on SMART-OM Test Set (n=488)",
        fontsize=13,
        fontweight="bold",
        y=1.06,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        frameon=True,
        fontsize=9.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_recall(metrics_df: pd.DataFrame, out_path: str) -> None:
    """Fig 3: Per-class recall comparison at 100% labelled training data."""
    df_100 = metrics_df[metrics_df["fraction"] == "100pct"].set_index("model")
    recall_cols = ["recall_normal", "recall_variation", "recall_opmd", "recall_cancer"]

    x = np.arange(len(CLASS_NAMES))
    width = 0.19
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(MODEL_SPECS))

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    for offset, (model_key, display_name, color, _, _, _) in zip(offsets, MODEL_SPECS):
        vals = df_100.loc[model_key, recall_cols].values.astype(float)
        bars = ax.bar(x + offset, vals, width, label=display_name, color=color, alpha=0.92)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold" if model_key == "dino_custom" else "normal",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        ["Normal\n(n=424)", "Variation\n(n=36)", "OPMD\n(n=24)", "Oral Cancer\n(n=4)"],
        fontsize=10,
    )
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Recall", fontsize=10.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Per-Class Recall at 100% Labels (n=1,952 train / 488 test)",
        fontsize=12,
        fontweight="bold",
        y=1.04,
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=True, fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.86])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(metrics_df: pd.DataFrame, out_path: str) -> None:
    """Fig 4: 2x2 grid of row-normalized confusion matrices at 100% labels."""
    df_100 = metrics_df[metrics_df["fraction"] == "100pct"].set_index("model")

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 9.6))
    for ax, (model_key, display_name, _, _, _, _) in zip(axes.flat, MODEL_SPECS):
        preds_df = pd.read_csv(resolve_preds_path(model_key, "100pct"))
        cm = confusion_matrix(preds_df["label"], preds_df["pred_label"], labels=[0, 1, 2, 3])
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        annot = np.array(
            [[f"{cm[i, j]}\n({cm_norm[i, j] * 100:.0f}%)" for j in range(4)] for i in range(4)]
        )

        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            cbar=False,
            square=True,
            xticklabels=SHORT_CLASS_NAMES,
            yticklabels=SHORT_CLASS_NAMES,
            annot_kws={"size": 9.5},
            ax=ax,
        )
        bal_acc = float(df_100.loc[model_key, "balanced_accuracy"])
        ax.set_title(f"{display_name}\n(BalAcc = {bal_acc:.4f})", fontsize=10.8, fontweight="bold", pad=8)
        ax.set_xlabel("Predicted Label", fontsize=9.5)
        ax.set_ylabel("True Label", fontsize=9.5)
        ax.tick_params(axis="both", labelsize=9)

    fig.suptitle(
        "Confusion Matrices at 100% Labels (Count & Row-Normalized Recall, n=488)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    train_df = pd.read_csv(os.path.join(SPLITS_DIR, "train.csv"))
    test_df = pd.read_csv(os.path.join(SPLITS_DIR, "test.csv"))
    metrics_df = pd.read_csv(os.path.join(RESULTS_DIR, "metrics.csv"))

    outputs = [
        (os.path.join(FIGURES_DIR, "fig1_class_distribution.png"), lambda p: plot_class_distribution(train_df, test_df, p)),
        (os.path.join(FIGURES_DIR, "fig2_label_efficiency.png"), lambda p: plot_label_efficiency(metrics_df, p)),
        (os.path.join(FIGURES_DIR, "fig3_per_class_recall.png"), lambda p: plot_per_class_recall(metrics_df, p)),
        (os.path.join(FIGURES_DIR, "fig4_confusion_matrices.png"), lambda p: plot_confusion_matrices(metrics_df, p)),
    ]

    for path, fn in outputs:
        fn(path)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
