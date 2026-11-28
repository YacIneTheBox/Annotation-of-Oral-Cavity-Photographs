"""Plot the DINO training curves from loss_history.csv (for the report).

Creates, in --out (default: results/):
  loss_curve.png        DINO loss per epoch, with the lowest point marked
  training_summary.png  3 panels: loss, learning rate, minutes per epoch

Usage (from the repository root):
    python src/pretraining/plot_training.py --csv results/loss_history.csv
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

# Colours (one series per chart, so one colour) and recessive text/grid
SERIES = "#257de0"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_xlabel("Epoch", color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # whole epochs only


def plot_loss(ax, history):
    ax.plot(history["epoch"], history["loss"], color=SERIES, linewidth=2,
            marker="o", markersize=5, markerfacecolor="white", markeredgewidth=1.5)
    best = history.loc[history["loss"].idxmin()]
    last = history.iloc[-1]
    ax.annotate(f"lowest: {best['loss']:.2f} (epoch {int(best['epoch'])})",
                xy=(best["epoch"], best["loss"]), xytext=(0, -22), textcoords="offset points",
                ha="center", fontsize=9, color=TEXT)
    ax.annotate(f"final: {last['loss']:.2f}", xy=(last["epoch"], last["loss"]),
                xytext=(0, 10), textcoords="offset points", ha="right", fontsize=9, color=TEXT)
    ax.set_ylim(0, max(11.5, history["loss"].max() + 0.5))
    ax.axhline(11.09, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.text(history["epoch"].max(), 11.09, "random guessing (ln 65536 ≈ 11.1)",
            ha="right", va="bottom", fontsize=8, color=TEXT_SECONDARY)
    style(ax, "DINO loss per epoch", "Mean loss")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default="results/loss_history.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    history = pd.read_csv(args.csv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Loss curve alone
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_loss(ax, history)
    fig.tight_layout()
    fig.savefig(out / "loss_curve.png", dpi=200)
    plt.close(fig)

    # 2. Summary: three separate panels (one measure per axis)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    plot_loss(axes[0], history)

    axes[1].plot(history["epoch"], history["lr"], color=SERIES, linewidth=2)
    axes[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    style(axes[1], "Learning rate (warm-up, then cosine decay)", "Learning rate")

    axes[2].bar(history["epoch"], history["minutes"], color=SERIES, width=0.7)
    axes[2].axhline(history["minutes"].mean(), color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    axes[2].set_ylim(0, history["minutes"].max() * 1.25)
    axes[2].text(0.99, 0.97, f"mean {history['minutes'].mean():.1f} min per epoch (dashed line)",
                 transform=axes[2].transAxes, ha="right", va="top", fontsize=8, color=TEXT_SECONDARY)
    style(axes[2], "Time per epoch (Tesla T4)", "Minutes")

    total = history["minutes"].sum()
    fig.suptitle(f"DINO continued pretraining on Set 1 — {len(history)} epochs, "
                 f"{total / 60:.1f} h in total", x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "training_summary.png", dpi=200)
    plt.close(fig)

    best = history.loc[history["loss"].idxmin()]
    print(f"Epochs: {len(history)} | start loss {history['loss'].iloc[0]:.2f} | "
          f"lowest {best['loss']:.2f} (epoch {int(best['epoch'])}) | final {history['loss'].iloc[-1]:.2f}")
    print(f"Total training time: {total:.0f} min ({total / 60:.1f} h)")
    print(f"Saved: {out / 'loss_curve.png'} and {out / 'training_summary.png'}")


if __name__ == "__main__":
    main()