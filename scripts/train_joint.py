"""Noise training of a classifier, optionally together with a denoising autoencoder (DAE).

--no-dae    our main contribution: the classifier alone, trained on clips mixed with noise at a
            random SNR of 0-20 dB (10% of the clips stay clean)
(default)   DAE and classifier trained together. This did not generalize to new noise:
            see results/seed0_accuracy.csv
            Loss = CE(classifier(DAE(noisy)), label) + lam * MSE(DAE(noisy), clean)

The checkpoint with the best accuracy on noisy validation clips is kept.

Outputs, used by scripts/eval_noise.py:
  {ckpt-dir}/{model}_{tag}_seed{S}.pt          classifier
  {ckpt-dir}/dae_{model}_{tag}_seed{S}.pt      DAE (joint training only)
  tag = "pairs" with --no-dae, otherwise "joint"

Usage:
  python -m scripts.train_joint --model res8  --no-dae --epochs 26
  python -m scripts.train_joint --model dscnn --no-dae --epochs 30
  python -m scripts.train_joint --model res8  --epochs 26
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dae import DenoisedClassifier, DenoisingAE
from src.dataset import KWSDataset
from src.models import build_model, count_params
from src.train import RECIPES, make_optim


def main():
    """Train the classifier on noisy clips, with or without the autoencoder in front of it."""
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["res8", "dscnn"])
    p.add_argument("--root", default="data/speech_commands_v0.02")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lam", type=float, default=1.0, help="weight of the DAE reconstruction loss")
    p.add_argument("--ch", type=int, default=8)
    p.add_argument("--no-dae", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="results")
    p.add_argument("--ckpt-dir", default="checkpoints")
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.ckpt_dir, exist_ok=True)
    batch = RECIPES[a.model]["batch"]
    tag = "pairs" if a.no_dae else "joint"

    # per-coefficient MFCC statistics (for the DAE normalization)
    stats_ds = KWSDataset(a.root, "train", noise_prob=0.0, shift_ms=0, seed=a.seed)
    idx = random.Random(a.seed).sample(range(len(stats_ds)), 1500)
    feats = torch.stack([stats_ds[i][0] for i in idx])
    mean, std = feats.mean(dim=(0, 1, 3)), feats.std(dim=(0, 1, 3)) + 1e-5

    # pairs: (noisy, clean, label); noise = 4 training noise files, SNR 0-20 dB, 10% clean->clean
    train_ds = KWSDataset(a.root, "train", pairs=True, noise_set="train", seed=a.seed)
    val_ds = KWSDataset(a.root, "val", pairs=True, noise_set="train", seed=a.seed)
    kw = dict(num_workers=a.workers, pin_memory=device == "cuda", persistent_workers=a.workers > 0)
    train_dl = DataLoader(train_ds, batch, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, 256, **kw)

    clf = build_model(a.model)
    if a.no_dae:
        dae, model = None, clf.to(device)
    else:
        dae = DenoisingAE(ch=a.ch)
        dae.set_stats(mean, std)
        model = DenoisedClassifier(dae, clf).to(device)
        dae = model.dae
    n_params = count_params(model)
    print(f"{a.model} [{tag}]: {n_params:,} params | epochs {a.epochs} batch {batch} lam {a.lam} | {device}")

    opt, sched, uses_metric = make_optim(a.model, model, a.epochs)
    name = f"{a.model}_{tag}_seed{a.seed}"
    clf_path = os.path.join(a.ckpt_dir, name + ".pt")
    dae_path = os.path.join(a.ckpt_dir, f"dae_{name}.pt")
    best, history, t0 = 0.0, [], time.time()

    for ep in range(1, a.epochs + 1):
        model.train()
        ls, correct, seen = 0.0, 0, 0
        for noisy, clean, y in train_dl:
            noisy, clean, y = noisy.to(device), clean.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            if a.no_dae:
                logits = model(noisy)
                loss = F.cross_entropy(logits, y)
            else:
                den = dae(noisy)
                logits = clf(den)
                loss = F.cross_entropy(logits, y) + a.lam * F.mse_loss(
                    dae.normalize(den), dae.normalize(clean))
            loss.backward()
            opt.step()
            ls += loss.item() * y.numel()
            correct += (logits.argmax(1) == y).sum().item()
            seen += y.numel()

        # validation accuracy on noisy pairs (what the model sees at test time)
        model.eval()
        vc, vn = 0, 0
        with torch.no_grad():
            for noisy, _, y in val_dl:
                pred = model(noisy.to(device)).argmax(1).cpu()
                vc += (pred == y).sum().item(); vn += y.numel()
        va = vc / vn
        lr = opt.param_groups[0]["lr"]
        sched.step(va) if uses_metric else sched.step()
        history.append(dict(epoch=ep, train_loss=ls / seen, train_acc=correct / seen, val_acc=va, lr=lr))
        flag = ""
        if va > best:
            best = va
            torch.save(dict(model=a.model, state_dict=clf.state_dict()), clf_path)
            if dae is not None:
                torch.save(dict(ch=a.ch, state_dict=dae.state_dict()), dae_path)
            flag = " *best*"
        print(f"ep {ep:2d}/{a.epochs} | train loss {ls/seen:.3f} acc {correct/seen:.4f} | "
              f"val(noisy) acc {va:.4f} | lr {lr:.5f} | {time.time()-t0:.0f}s{flag}")

    with open(os.path.join(a.out, name + ".json"), "w") as f:
        json.dump(dict(model=a.model, tag=tag, params=n_params, lam=a.lam, epochs=a.epochs,
                       best_val_noisy_acc=best, history=history), f, indent=2)
    print("saved", clf_path, "" if dae is None else dae_path)


if __name__ == "__main__":
    main()
