"""Confidence analysis: does each model know when it is unsure?

Input: results/preds_<model>_100pct.csv
with columns label, pred_label, prob_class_0..3, max_prob, entropy.

For each model:
  - confidence = max_prob (the probability of the predicted class)
  - error AUROC: how well confidence separates right from wrong answers
    (0.5 = no better than chance, 1.0 = every wrong answer is less confident
    than every right answer)
  - risk-coverage curve: if the model keeps only its most confident photos
    (coverage) and sends the rest to a doctor, what is the error rate on the
    photos it keeps (risk)?
  - AURC: area under that curve (lower = better)
  - "refer the least confident 20%": errors caught and error rate left

Outputs (in --out, default results/):
  risk_coverage.png
  confidence_correct_vs_wrong.png
  confidence_summary.csv
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]

# Display names and fixed colours (same order everywhere)
MODELS = {
    "dino_custom": ("Ours (DINO on Set 1)", "#257de0"),
    "dino_imagenet": ("DINO ImageNet", "#f47230"),
    "dinov2": ("DINOv2", "#00b894"),
    "imagenet": ("ImageNet (supervised)", "#f2a600"),
}
LINESTYLES = ["-", "--", "-.", ":"]
TEXT, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"
REFER_FRACTION = 0.20  # share of least-confident photos sent to a doctor


def risk_coverage(confidence, correct):
    """Error rate on the kept photos, for every coverage level (most confident first)."""
    order = np.argsort(-confidence, kind="stable")
    errors = np.cumsum(~correct[order])
    kept = np.arange(1, len(order) + 1)
    return kept / len(order), errors / kept


def analyse(table):
    correct = (table["label"] == table["pred_label"]).to_numpy()
    confidence = table["max_prob"].to_numpy()
    coverage, risk = risk_coverage(confidence, correct)
    n_keep = int(round(len(table) * (1 - REFER_FRACTION)))
    order = np.argsort(-confidence, kind="stable")
    referred = order[n_keep:]
    n_errors = int((~correct).sum())
    caught = int((~correct[referred]).sum())
    return {
        "photos": len(table),
        "accuracy": correct.mean(),
        "errors": n_errors,
        "mean_conf_correct": confidence[correct].mean(),
        "mean_conf_wrong": confidence[~correct].mean(),
        "error_auroc": roc_auc_score(~correct, -confidence) if 0 < n_errors < len(table) else np.nan,
        "aurc": np.trapezoid(risk, coverage) if hasattr(np, "trapezoid") else np.trapz(risk, coverage),
        "errors_caught_by_referring_20pct": caught,
        "share_of_errors_caught": caught / n_errors if n_errors else np.nan,
        "error_rate_on_kept_80pct": (~correct[order[:n_keep]]).mean(),
    }, coverage, risk, confidence, correct


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preds-dir", default=REPO_ROOT / "results")
    parser.add_argument("--fraction", default="100pct")
    parser.add_argument("--out", default=REPO_ROOT / "results")
    args = parser.parse_args()
    preds_dir, out = Path(args.preds_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, curves = [], {}
    for key, (name, colour) in MODELS.items():
        path = preds_dir / f"preds_{key}_{args.fraction}.csv"
        if not path.exists():
            print(f"Missing {path.name}, skipped")
            continue
        summary, coverage, risk, confidence, correct = analyse(pd.read_csv(path))
        rows.append({"model": name, **summary})
        curves[key] = (coverage, risk, confidence, correct)

    summary = pd.DataFrame(rows)
    summary.round(4).to_csv(out / "confidence_summary.csv", index=False)

    # 1. Risk-coverage curves (one axis, 4 lines)
    fig, ax = plt.subplots(figsize=(8, 5))
    for (key, (coverage, risk, _, _)), ls in zip(curves.items(), LINESTYLES):
        name, colour = MODELS[key]
        aurc = summary.loc[summary["model"] == name, "aurc"].item()
        ax.plot(coverage, risk, color=colour, linewidth=2, linestyle=ls, label=f"{name} (AURC {aurc:.3f})")
    ax.axvline(1 - REFER_FRACTION, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.text(1 - REFER_FRACTION, ax.get_ylim()[1], " 20% least confident\n sent to a doctor",
            va="top", fontsize=8, color=TEXT_SECONDARY)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlim(0.05, 1)
    style(ax, "Risk-coverage: error rate on the photos the model keeps",
          "Coverage (share of photos kept, most confident first)", "Error rate on kept photos")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out / "risk_coverage.png", dpi=200)
    plt.close(fig)

    # 2. Confidence of right vs wrong answers, one panel per model
    fig, axes = plt.subplots(1, len(curves), figsize=(4 * len(curves), 3.8), sharey=True)
    bins = np.linspace(0.25, 1, 16)
    for ax, (key, (_, _, confidence, correct)) in zip(np.atleast_1d(axes), curves.items()):
        name, colour = MODELS[key]
        ax.hist(confidence[correct], bins=bins, color=colour, alpha=0.85, label="right",
                edgecolor="white", linewidth=1)
        ax.hist(confidence[~correct], bins=bins, color=TEXT, label="wrong",
                histtype="step", linewidth=2)
        auc = summary.loc[summary["model"] == name, "error_auroc"].item()
        style(ax, f"{name}\nerror AUROC {auc:.2f}", "Confidence (max probability)", "Photos")
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.suptitle("Confidence of right vs wrong answers (100% labels)", x=0.01, ha="left",
                 fontsize=13, color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "confidence_correct_vs_wrong.png", dpi=200)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))
    print(f"\nSaved: risk_coverage.png, confidence_correct_vs_wrong.png, confidence_summary.csv in {out}")


if __name__ == "__main__":
    main()