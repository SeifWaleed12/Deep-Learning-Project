"""Train the denoising autoencoder on (noisy, clean) MFCC pairs.

Noise: training noise files only (dishes, miaowing, pink, white), random SNR 0-20 dB.
Usage: python -m scripts.train_dae --root data/speech_commands_v0.02 --epochs 15 \
         --ckpt-dir /content/drive/MyDrive/kws_ckpt --out /content/drive/MyDrive/kws_results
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

from src.dae import DenoisingAE
from src.dataset import KWSDataset
from src.models import count_params


def main():
    """Train the autoencoder alone with mean squared error on normalized MFCCs."""
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/speech_commands_v0.02")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default="results")
    p.add_argument("--ckpt-dir", default="checkpoints")
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.ckpt_dir, exist_ok=True)

    # 1) per-coefficient MFCC statistics from 1500 clean training clips
    stats_ds = KWSDataset(a.root, "train", noise_prob=0.0, shift_ms=0, seed=a.seed)
    idx = random.Random(a.seed).sample(range(len(stats_ds)), 1500)
    feats = torch.stack([stats_ds[i][0] for i in idx])            # (N, 1, 40, 98)
    mean = feats.mean(dim=(0, 1, 3))
    std = feats.std(dim=(0, 1, 3)) + 1e-5

    train_ds = KWSDataset(a.root, "train", pairs=True, noise_set="train", seed=a.seed)
    val_ds = KWSDataset(a.root, "val", pairs=True, noise_set="train", seed=a.seed)
    kw = dict(num_workers=a.workers, pin_memory=device == "cuda", persistent_workers=a.workers > 0)
    train_dl = DataLoader(train_ds, a.batch_size, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, 256, **kw)

    dae = DenoisingAE(ch=a.ch)
    dae.set_stats(mean, std)
    dae = dae.to(device)
    n_params = count_params(dae)
    print(f"DAE ch={a.ch}: {n_params:,} params | train {len(train_ds)} val {len(val_ds)} | {device}")

    opt = torch.optim.Adam(dae.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    tag = f"dae_ch{a.ch}_seed{a.seed}"
    ckpt_path = os.path.join(a.ckpt_dir, tag + ".pt")
    best, history, t0 = float("inf"), [], time.time()

    for ep in range(1, a.epochs + 1):
        dae.train()
        tl, n = 0.0, 0
        for noisy, clean, _ in train_dl:
            noisy, clean = noisy.to(device, non_blocking=True), clean.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(dae.normalize(dae(noisy)), dae.normalize(clean))
            loss.backward()
            opt.step()
            tl += loss.item() * clean.size(0); n += clean.size(0)
        sched.step()

        dae.eval()
        vm, vb, vn = 0.0, 0.0, 0
        with torch.no_grad():
            for noisy, clean, _ in val_dl:
                noisy, clean = noisy.to(device), clean.to(device)
                vm += F.mse_loss(dae.normalize(dae(noisy)), dae.normalize(clean),
                                 reduction="sum").item()
                vb += F.mse_loss(dae.normalize(noisy), dae.normalize(clean),
                                 reduction="sum").item()          # no-denoising reference
                vn += clean.numel()
        vm, vb = vm / vn, vb / vn
        history.append(dict(epoch=ep, train_mse=tl / n, val_mse=vm, val_mse_noisy=vb))
        flag = ""
        if vm < best:
            best = vm
            torch.save(dict(ch=a.ch, state_dict=dae.state_dict()), ckpt_path)
            flag = " *best*"
        print(f"ep {ep:2d}/{a.epochs} | val MSE {vm:.4f} (noisy input: {vb:.4f}, "
              f"reduction {100*(1-vm/vb):.0f}%) | {time.time()-t0:.0f}s{flag}")

    with open(os.path.join(a.out, tag + ".json"), "w") as f:
        json.dump(dict(ch=a.ch, params=n_params, best_val_mse=best, history=history), f, indent=2)
    print("saved", ckpt_path)


if __name__ == "__main__":
    main()
