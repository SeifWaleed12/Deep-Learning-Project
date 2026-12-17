"""Evaluate a trained checkpoint on clean audio and on noisy test sets (several SNRs).

Usage: python -m scripts.eval_noise --ckpt checkpoints/res8_seed0.pt --root data/speech_commands_v0.02
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from src.dataset import KWSDataset
from src.evaluate import evaluate
from src.models import build_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--root", default="data/speech_commands_v0.02")
    p.add_argument("--snrs", type=float, nargs="+", default=[20, 10, 5, 0])
    p.add_argument("--out", default="results")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=device, weights_only=True)
    model = build_model(ck["model"]).to(device)
    model.load_state_dict(ck["state_dict"])

    results = {}
    for snr in [None] + a.snrs:
        ds = KWSDataset(a.root, "test", eval_snr_db=snr)
        dl = DataLoader(ds, 256, num_workers=a.workers)
        acc = evaluate(model, dl, device)["acc"]
        key = "clean" if snr is None else f"{snr:g}dB"
        results[key] = acc
        print(f"{key:>6}: {acc:.4f}")

    os.makedirs(a.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.ckpt))[0]
    with open(os.path.join(a.out, f"{stem}_noise.json"), "w") as f:
        json.dump(dict(model=ck["model"], accuracy=results), f, indent=2)


if __name__ == "__main__":
    main()
