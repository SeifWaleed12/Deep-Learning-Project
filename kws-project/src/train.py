"""Train a baseline on Speech Commands V2 (12 classes).

Examples (run from the repo root):
  python -m src.train --model res8  --root data/speech_commands_v0.02
  python -m src.train --model dscnn --root data/speech_commands_v0.02 --seed 1
  python -m src.train --model kwt1  --root data/speech_commands_v0.02 --epochs 60

Recipes follow each paper's optimizer settings; epochs are reduced for Colab
(KWT trains on 12M examples in the paper, about 260 epochs here).
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import KWSDataset
from .evaluate import evaluate
from .models import build_model, count_params

RECIPES = {
    "res8":  dict(batch=64,  epochs=26, spec_aug=False),   # Paper 1
    "dscnn": dict(batch=100, epochs=30, spec_aug=False),   # Paper 2
    "kwt1":  dict(batch=256, epochs=60, spec_aug=True),    # Paper 3 (SpecAugment)
}


def make_optim(name, model, epochs):
    """Optimizer and learning rate schedule from each paper.

    Returns (optimizer, scheduler, step_with_val_acc).
    """
    if name == "res8":      # SGD, momentum 0.9, lr 0.1 x0.1 on plateau, L2 1e-5
        opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.1, patience=2)
        return opt, sched, True                                 # True: step with val acc
    if name == "dscnn":     # Adam, lr 5e-4 then 1e-4 after half the training
        opt = torch.optim.Adam(model.parameters(), lr=5e-4)
        sched = torch.optim.lr_scheduler.MultiStepLR(opt, [epochs // 2], gamma=0.2)
        return opt, sched, False
    # kwt1: AdamW, lr 1e-3, weight decay 0.1, warmup + cosine
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    warm = 3
    fn = lambda e: (e + 1) / warm if e < warm else 0.5 * (1 + math.cos(math.pi * (e - warm) / max(1, epochs - warm)))
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, fn), False


def main():
    """Train one model, keep the epoch with the best validation accuracy, then test it once."""
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(RECIPES))
    p.add_argument("--root", default="data/speech_commands_v0.02")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--spec-augment", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--silence-zero-prob", type=float, default=0.0,
                   help="fraction of training silence clips left exactly zero (val/test silence is all zeros)")
    p.add_argument("--out", default="results")
    p.add_argument("--ckpt-dir", default="checkpoints")
    a = p.parse_args()

    r = RECIPES[a.model]
    epochs = a.epochs or r["epochs"]
    batch = a.batch_size or r["batch"]
    spec_aug = r["spec_aug"] if a.spec_augment is None else a.spec_augment

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.ckpt_dir, exist_ok=True)

    train_ds = KWSDataset(a.root, "train", spec_augment=spec_aug, seed=a.seed,
                          silence_zero_prob=a.silence_zero_prob)
    val_ds = KWSDataset(a.root, "val", seed=a.seed)
    test_ds = KWSDataset(a.root, "test", seed=a.seed)
    kw = dict(num_workers=a.workers, pin_memory=device == "cuda", persistent_workers=a.workers > 0)
    train_dl = DataLoader(train_ds, batch, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, 256, **kw)
    test_dl = DataLoader(test_ds, 256, **kw)

    model = build_model(a.model).to(device)
    n_params = count_params(model)
    print(f"{a.model}: {n_params:,} params | train {len(train_ds)} val {len(val_ds)} "
          f"test {len(test_ds)} | epochs {epochs} batch {batch} specaug {spec_aug} "
          f"silence_zero_prob {a.silence_zero_prob} | {device}")

    opt, sched, sched_uses_metric = make_optim(a.model, model, epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1 if a.model == "kwt1" else 0.0)
    tag = f"{a.model}_seed{a.seed}" + ("_sz" if a.silence_zero_prob > 0 else "")
    ckpt_path = os.path.join(a.ckpt_dir, tag + ".pt")
    best_val, history, t0 = 0.0, [], time.time()

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * y.numel()
            correct += (logits.argmax(1) == y).sum().item()
            seen += y.numel()
        val = evaluate(model, val_dl, device)
        lr = opt.param_groups[0]["lr"]
        sched.step(val["acc"]) if sched_uses_metric else sched.step()
        history.append(dict(epoch=ep, train_loss=loss_sum / seen, train_acc=correct / seen,
                            val_loss=val["loss"], val_acc=val["acc"], lr=lr))
        flag = ""
        if val["acc"] > best_val:
            best_val = val["acc"]
            torch.save(dict(model=a.model, state_dict=model.state_dict()), ckpt_path)
            flag = " *best*"
        print(f"ep {ep:3d}/{epochs} | train loss {loss_sum/seen:.3f} acc {correct/seen:.4f} | "
              f"val acc {val['acc']:.4f} | lr {lr:.5f} | {time.time()-t0:.0f}s{flag}")

    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ck["state_dict"])
    test = evaluate(model, test_dl, device)
    print(f"TEST accuracy (best-val checkpoint): {test['acc']:.4f}")

    with open(os.path.join(a.out, tag + ".json"), "w") as f:
        json.dump(dict(model=a.model, seed=a.seed, params=n_params, epochs=epochs,
                       batch=batch, spec_augment=spec_aug, best_val_acc=best_val,
                       test_acc=test["acc"], train_seconds=time.time() - t0,
                       history=history), f, indent=2)


if __name__ == "__main__":
    main()
