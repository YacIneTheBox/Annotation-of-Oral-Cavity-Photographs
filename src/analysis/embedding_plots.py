"""Embedding plots: how well does each encoder separate the 4 classes?
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[2]

# Class order and look: fixed colour AND fixed marker shape per class
CLASSES = ["normal", "normal_variation", "opmd", "cancer"]
CLASS_NAMES = {"normal": "Normal", "normal_variation": "Variation from normal",
               "opmd": "OPMD", "cancer": "Oral cancer"}
COLOURS = {"normal": "#257de0", "normal_variation": "#f47230", "opmd": "#00b894", "cancer": "#f2a600"}
MARKERS = {"normal": "o", "normal_variation": "s", "opmd": "^", "cancer": "D"}
TEXT, TEXT_SECONDARY = "#191919", "#666666"

# B's class folder names -> our class names
FOLDER_TO_CLASS = {"01. Normal": "normal", "02. Variation from normal": "normal_variation",
                   "03. OPMD": "opmd", "04. Oral Cancer": "cancer"}


def build_encoders(encoder_path):
    """The 3 encoders compared in the project, all ViT-S, all without a classifier head."""
    import timm
    imagenet = timm.create_model("vit_small_patch16_224.dino", pretrained=True, num_classes=0)
    ours = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=0,
                             dynamic_img_size=True)
    print("Loading our encoder:", ours.load_state_dict(torch.load(encoder_path, map_location="cpu")))
    dinov2 = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0,
                               img_size=224)
    return {"ImageNet DINO": imagenet, "Ours (DINO on Set 1)": ours, "DINOv2": dinov2}


def find_smart_om_root(folder):
    """The folder that directly contains '01. Normal' (it may be nested once)."""
    folder = Path(folder)
    if (folder / "01. Normal").exists():
        return folder
    match = next(folder.rglob("01. Normal"), None)
    if match is None:
        raise SystemExit(f"'01. Normal' not found under {folder}")
    return match.parent


def load_test_set(test_csv, smart_om_root):
    table = pd.read_csv(test_csv)
    table["class"] = table["class_name"].map(FOLDER_TO_CLASS)
    table["path"] = [smart_om_root / Path(p.replace("\\", "/")) for p in table["filepath"]]
    missing = sum(not p.exists() for p in table["path"])
    if missing:
        print(f"WARNING: {missing} test photos not found on disk; they are skipped")
        table = table[[p.exists() for p in table["path"]]]
    return table.reset_index(drop=True)


@torch.no_grad()
def extract_features(model, paths, device, batch_size=32):
    preprocess = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    model = model.to(device).eval()
    features = []
    for start in range(0, len(paths), batch_size):
        batch = [preprocess(Image.open(p).convert("RGB")) for p in paths[start:start + batch_size]]
        features.append(model(torch.stack(batch).to(device)).cpu())
        print(f"   {min(start + batch_size, len(paths))}/{len(paths)} photos", end="\r")
    print()
    return torch.cat(features).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", required=True, help="our encoder.pth (from release dino-v1)")
    parser.add_argument("--test-csv", default=REPO_ROOT / "splits" / "test.csv")
    parser.add_argument("--smart-om", default=REPO_ROOT / "data" / "raw" / "SMART-OM")
    parser.add_argument("--out", default=REPO_ROOT / "results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test = load_test_set(args.test_csv, find_smart_om_root(args.smart_om))
    labels = test["class"].to_numpy()
    print(f"{len(test)} test photos | per class: {test['class'].value_counts().to_dict()} | device: {device}")

    results, embeddings = [], {}
    for name, model in build_encoders(args.encoder).items():
        print(f"\n{name}: extracting features...")
        features = extract_features(model, list(test["path"]), device)
        key = name.split(" ")[0].lower()
        np.savez_compressed(out / f"features_{key}.npz", features=features, labels=labels,
                            filenames=test["filename"].to_numpy())
        normed = features / np.linalg.norm(features, axis=1, keepdims=True)
        score = silhouette_score(normed, labels, metric="cosine")
        results.append({"encoder": name, "silhouette_cosine": round(float(score), 4)})
        print(f"   silhouette score: {score:.3f}")
        perplexity = min(30, max(5, (len(test) - 1) // 3))
        embeddings[name] = TSNE(n_components=2, metric="cosine", perplexity=perplexity,
                                init="pca", random_state=args.seed).fit_transform(normed)

    pd.DataFrame(results).to_csv(out / "embedding_scores.csv", index=False)

    # Figure: one panel per encoder, same colours and shapes everywhere
    fig, axes = plt.subplots(1, len(embeddings), figsize=(5.2 * len(embeddings), 5.4))
    for ax, (name, xy), row in zip(np.atleast_1d(axes), embeddings.items(), results):
        for cls in CLASSES:
            mask = labels == cls
            ax.scatter(xy[mask, 0], xy[mask, 1], s=22, marker=MARKERS[cls], c=COLOURS[cls],
                       edgecolors="white", linewidths=0.6, alpha=0.9,
                       label=f"{CLASS_NAMES[cls]} ({mask.sum()})")
        ax.set_title(f"{name}\nsilhouette {row['silhouette_cosine']:.3f}",
                     loc="left", fontsize=11, color=TEXT)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color("#e6e6e6")
    handles, names = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False, fontsize=10,
               markerscale=1.6, labelcolor=TEXT)
    fig.suptitle("t-SNE of SMART-OM test photos, coloured by class (labels never seen by the encoders)",
                 x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "embeddings_tsne.png", dpi=200)

    print("\n" + "=" * 55)
    print(pd.DataFrame(results).to_string(index=False))
    print(f"\nSaved: {out / 'embeddings_tsne.png'} and {out / 'embedding_scores.csv'}")


if __name__ == "__main__":
    main()