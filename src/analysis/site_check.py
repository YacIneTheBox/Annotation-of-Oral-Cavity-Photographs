"""Do the encoders group test photos by diagnosis or by anatomical site?

SMART-OM photos each show one part of the mouth, written at the end of the file
name: "SMITA00014_R_DT.JPG" -> DT (dorsal tongue), "6 - LB.jpg" -> LB, etc.
This script reuses the features saved by embedding_plots.py and compares:
  - silhouette by diagnosis (4 classes)
  - silhouette by anatomical site
and draws, for each encoder, the t-SNE coloured by site next to the t-SNE
coloured by diagnosis. It also writes the class x site table of the test set,
to check whether some classes appear mostly on some sites (a possible shortcut).

Inputs : results/features_imagenet.npz, features_ours.npz, features_dinov2.npz
Outputs: results/site_vs_diagnosis_scores.csv
         results/test_class_by_site.csv
         results/embeddings_site_vs_diagnosis.png

"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

REPO_ROOT = Path(__file__).resolve().parents[2]
ENCODERS = {"imagenet": "ImageNet DINO", "ours": "Ours (DINO on Set 1)", "dinov2": "DINOv2"}
CLASSES = ["normal", "normal_variation", "opmd", "cancer"]
CLASS_NAMES = {"normal": "Normal", "normal_variation": "Variation", "opmd": "OPMD", "cancer": "Cancer"}
CLASS_COLOURS = {"normal": "#257de0", "normal_variation": "#f47230", "opmd": "#00b894", "cancer": "#f2a600"}
CLASS_MARKERS = {"normal": "o", "normal_variation": "s", "opmd": "^", "cancer": "D"}
SITE_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MIN_PHOTOS_PER_SITE = 5
TEXT = "#191919"


def site_code(filename):
    """'SMITA00014_R_DT.JPG' -> 'DT'; '6 - DT.jpg' -> 'DT'."""
    return re.split(r"[_\s\-]+", str(filename).rsplit(".", 1)[0])[-1].upper()


def scatter_panel(ax, xy, groups, order, colours, markers=None, names=None, label_centres=False):
    for i, group in enumerate(order):
        mask = groups == group
        ax.scatter(xy[mask, 0], xy[mask, 1], s=16, c=colours[i] if isinstance(colours, list) else colours[group],
                   marker=(markers or {}).get(group, "o"), edgecolors="white", linewidths=0.5, alpha=0.9,
                   label=f"{(names or {}).get(group, group)} ({mask.sum()})")
        if label_centres and mask.sum():  # direct label at the centre of each site group
            cx, cy = np.median(xy[mask], axis=0)
            ax.text(cx, cy, group, fontsize=8, fontweight="bold", color=TEXT, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#e6e6e6")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=REPO_ROOT / "results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    results = Path(args.results)

    rows, panels = [], []
    class_by_site = None
    for key, name in ENCODERS.items():
        data = np.load(results / f"features_{key}.npz", allow_pickle=True)
        features = data["features"] / np.linalg.norm(data["features"], axis=1, keepdims=True)
        labels = data["labels"].astype(str)
        sites = np.array([site_code(n) for n in data["filenames"]])
        codes, counts = np.unique(sites, return_counts=True)
        kept_sites = list(codes[counts >= MIN_PHOTOS_PER_SITE][np.argsort(-counts[counts >= MIN_PHOTOS_PER_SITE])])
        keep = np.isin(sites, kept_sites)

        rows.append({
            "encoder": name,
            "silhouette_by_diagnosis": round(float(silhouette_score(features, labels, metric="cosine")), 4),
            "silhouette_by_site": round(float(silhouette_score(features[keep], sites[keep], metric="cosine")), 4),
            "photos_with_site": int(keep.sum()), "sites": len(kept_sites)})
        if class_by_site is None:
            class_by_site = pd.crosstab(pd.Series(labels[keep], name="class").map(CLASS_NAMES),
                                        pd.Series(sites[keep], name="site"))
            class_by_site = class_by_site.reindex(index=[CLASS_NAMES[c] for c in CLASSES],
                                                  columns=kept_sites, fill_value=0)
        xy = TSNE(n_components=2, metric="cosine", perplexity=30, init="pca",
                  random_state=args.seed).fit_transform(features[keep])
        panels.append((name, xy, labels[keep], sites[keep], kept_sites, rows[-1]))

    scores = pd.DataFrame(rows)
    scores.to_csv(results / "site_vs_diagnosis_scores.csv", index=False)
    class_by_site.to_csv(results / "test_class_by_site.csv")

    # Figure: row 1 coloured by anatomical site, row 2 coloured by diagnosis
    fig, axes = plt.subplots(2, len(panels), figsize=(5 * len(panels), 9.6))
    for col, (name, xy, labels, sites, kept_sites, row) in enumerate(panels):
        scatter_panel(axes[0, col], xy, sites, kept_sites, SITE_COLOURS[:len(kept_sites)], label_centres=True)
        axes[0, col].set_title(f"{name}\ncoloured by site · silhouette {row['silhouette_by_site']:.2f}",
                               loc="left", fontsize=11, color=TEXT)
        scatter_panel(axes[1, col], xy, labels, CLASSES, CLASS_COLOURS, CLASS_MARKERS, CLASS_NAMES)
        axes[1, col].set_title(f"{name}\ncoloured by diagnosis · silhouette {row['silhouette_by_diagnosis']:.2f}",
                               loc="left", fontsize=11, color=TEXT)
    for r, title in enumerate(["Anatomical site", "Diagnosis"]):
        handles, names = axes[r, 0].get_legend_handles_labels()
        axes[r, -1].legend(handles, names, title=title, frameon=False, fontsize=8, title_fontsize=9,
                           loc="center left", bbox_to_anchor=(1.01, 0.5), labelcolor=TEXT)
    fig.suptitle("Same t-SNE, two colourings: the encoders group SMART-OM test photos by anatomical site",
                 x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(results / "embeddings_site_vs_diagnosis.png", dpi=200, bbox_inches="tight")

    print(scores.to_string(index=False))
    print("\nTest photos per class and site:")
    print(class_by_site.to_string())
    print(f"\nSaved in {results}: site_vs_diagnosis_scores.csv, test_class_by_site.csv, "
          "embeddings_site_vs_diagnosis.png")


if __name__ == "__main__":
    main()