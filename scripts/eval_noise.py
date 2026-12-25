"""Evaluate a checkpoint on clean audio and on noisy test sets, with or without the DAE.

  seen   noise = DAE training noise files (dishes, miaowing, pink, white)
  unseen noise = held-out files (exercise_bike, running_tap): never seen by the DAE
  (the baseline classifiers were trained with all 6 noise files at low volume)

Usage:
  python -m scripts.eval_noise --ckpt checkpoints/res8_seed0.pt
  python -m scripts.eval_noise --ckpt checkpoints/res8_seed0.pt --dae checkpoints/dae_ch8_seed0.pt
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from src.dae import DenoisedClassifier, load_dae
from src.dataset import KWSDataset
from src.evaluate import evaluate
from src.models import build_model, count_params


def main():
    """Test one checkpoint on clean audio and at every noise level, then save the accuracies."""
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--dae", default=None, help="optional DAE checkpoint placed before the classifier")
    p.add_argument("--root", default="data/speech_commands_v0.02")
    p.add_argument("--snrs", type=float, nargs="+", default=[20, 10, 5, 0])
    p.add_argument("--out", default="results")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=device, weights_only=True)
    clf = build_model(ck["model"]).to(device)
    clf.load_state_dict(ck["state_dict"])
    model, params = clf, count_params(clf)
    if a.dae:
        dae = load_dae(a.dae, device)
        model = DenoisedClassifier(dae, clf).to(device)
        params = count_params(model)

    def run(ds):
        """Accuracy of the model on one test set."""
        return evaluate(model, DataLoader(ds, 256, num_workers=a.workers), device)["acc"]

    results = {"clean": run(KWSDataset(a.root, "test"))}
    print(f"{'clean':>12}: {results['clean']:.4f}")
    for name, noise_set in (("seen", "train"), ("unseen", "heldout")):
        for snr in a.snrs:
            key = f"{name}_{snr:g}dB"
            results[key] = run(KWSDataset(a.root, "test", eval_snr_db=snr, noise_set=noise_set))
            print(f"{key:>12}: {results[key]:.4f}")

    os.makedirs(a.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.ckpt))[0] + ("_dae" if a.dae else "")
    with open(os.path.join(a.out, f"{stem}_noise.json"), "w") as f:
        json.dump(dict(model=ck["model"], with_dae=bool(a.dae), params=params, accuracy=results), f, indent=2)


if __name__ == "__main__":
    main()
