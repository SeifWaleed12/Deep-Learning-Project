"""Step 6 sanity check: class counts per split + one MFCC example per class.

Usage: python -m scripts.check_data --root data/speech_commands_v0.02
"""
import argparse
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.index import build_index
from src.labels import CLASSES


def main():
    """Print the class counts and save the example plots."""
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/speech_commands_v0.02")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # 1) class counts (no audio needed)
    counts = {}
    for split in ("train", "val", "test"):
        c = Counter(label for _, label in build_index(a.root, split))
        counts[split] = [c[i] for i in range(len(CLASSES))]
    print(f"{'class':<10}{'train':>8}{'val':>8}{'test':>8}")
    for i, name in enumerate(CLASSES):
        print(f"{name:<10}{counts['train'][i]:>8}{counts['val'][i]:>8}{counts['test'][i]:>8}")
    print(f"{'TOTAL':<10}{sum(counts['train']):>8}{sum(counts['val']):>8}{sum(counts['test']):>8}")

    fig, ax = plt.subplots(figsize=(9, 3.5))
    w = 0.27
    for k, split in enumerate(("train", "val", "test")):
        ax.bar([i + (k - 1) * w for i in range(len(CLASSES))], counts[split], w, label=split)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45)
    ax.set_ylabel("samples")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "class_counts.png"), dpi=150)

    # 2) one MFCC per class (needs torch)
    from src.dataset import KWSDataset
    ds = KWSDataset(a.root, "val")
    first = {}
    for i, (_, label) in enumerate(ds.items):
        first.setdefault(label, i)
    fig, axes = plt.subplots(3, 4, figsize=(12, 7))
    for label, ax in zip(range(len(CLASSES)), axes.flat):
        x, _ = ds[first[label]]
        ax.imshow(x[0].numpy(), origin="lower", aspect="auto")
        ax.set_title(CLASSES[label])
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "mfcc_examples.png"), dpi=150)
    print("Shape of one sample:", tuple(x.shape), "(expected (1, 40, 98))")
    print("Saved class_counts.png and mfcc_examples.png in", a.out)


if __name__ == "__main__":
    main()
