"""Run the final experiment (3 seeds) on one machine, Windows or Linux, and print the summary table.

Trains and tests: the original recipe and noise training (SNR 0-20 dB), for res8 and DS-CNN.
Seed 0 results already measured on Colab are listed in SEED0 below; everything else is trained here.
Finished runs are skipped, so after an interruption just run the same command again.

Usage:  python -m scripts.run_seeds              run everything, then print the summary
        python -m scripts.run_seeds --summary    only print the summary of what is finished
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys

KEYS = ["clean", "seen_20dB", "seen_10dB", "seen_5dB", "seen_0dB",
        "unseen_20dB", "unseen_10dB", "unseen_5dB", "unseen_0dB"]

# Test accuracy measured on Colab with the same code (seed 0).
SEED0 = {
    ("res8", "original"): [.9632, .9489, .9288, .8969, .8071, .9511, .9341, .9026, .8265],
    ("res8", "noise-trained"): [.9554, .9529, .9392, .9202, .8885, .9460, .9331, .9161, .8795],
    ("dscnn", "original"): [.9392, .9204, .8797, .8318, .7138, .9264, .8967, .8588, .7625],
}


def original(m, s):
    """Job description for training with the original recipe."""
    return (m, "original", s, f"{m}_seed{s}_sz",
            ["src.train", "--model", m, "--seed", str(s), "--silence-zero-prob", "0.25"])


def noisy(m, s, epochs):
    """Job description for noise training."""
    return (m, "noise-trained", s, f"{m}_pairs_seed{s}",
            ["scripts.train_joint", "--model", m, "--no-dae", "--seed", str(s), "--epochs", str(epochs)])


JOBS = [noisy("dscnn", 0, 30)]
for seed in (1, 2):
    JOBS += [original("res8", seed), noisy("res8", seed, 26),
             original("dscnn", seed), noisy("dscnn", seed, 30)]


def summary(out):
    """Print and save the mean and standard deviation over the finished seeds."""
    runs = {k: [v] for k, v in SEED0.items()}
    for m, recipe, _, name, _ in JOBS:
        path = os.path.join(out, name + "_noise.json")
        if os.path.exists(path):
            with open(path) as f:
                acc = json.load(f)["accuracy"]
            runs.setdefault((m, recipe), []).append([acc[k] for k in KEYS])
    rows = []
    print("\nTest accuracy (%), mean +/- standard deviation over seeds")
    for (m, recipe), vals in sorted(runs.items(), key=lambda kv: (kv[0][0] != "res8", kv[0][1] != "original")):
        print(f"\n{m} {recipe} ({len(vals)} seed{'s' if len(vals) > 1 else ''})")
        for i, k in enumerate(KEYS):
            xs = [100 * v[i] for v in vals]
            mean, sd = statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else float("nan")
            print(f"  {k:>12}: {mean:6.2f}" + (f" +/- {sd:.2f}" if len(xs) > 1 else ""))
            rows.append([m, recipe, k, len(xs), f"{mean:.2f}", f"{sd:.2f}"])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "recipe", "test", "seeds", "mean_acc", "std"])
        w.writerows(rows)
    print("\nSaved", os.path.join(out, "summary.csv"))


def main():
    """Run all unfinished jobs, then print the summary."""
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/speech_commands_v0.02")
    p.add_argument("--out", default="results")
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--workers", type=int, default=max(2, min(8, (os.cpu_count() or 4) - 2)))
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()

    if not a.summary:
        import torch
        if not torch.cuda.is_available():
            sys.exit("PyTorch cannot see the GPU. Install the CUDA build of PyTorch first.")
        if not os.path.exists(os.path.join(a.root, "testing_list.txt")):
            sys.exit(f"Dataset not found in {a.root}. Run: python -m src.download --out {a.root}")
        print("GPU:", torch.cuda.get_device_name(0), "| workers:", a.workers, flush=True)
        for i, (m, recipe, s, name, cmd) in enumerate(JOBS, 1):
            print(f"\n=== [{i}/{len(JOBS)}] {m} {recipe} seed {s}", flush=True)
            if not os.path.exists(os.path.join(a.out, name + ".json")):
                subprocess.run([sys.executable, "-u", "-m", *cmd, "--root", a.root, "--workers", str(a.workers),
                                "--out", a.out, "--ckpt-dir", a.ckpt_dir], check=True)
            if not os.path.exists(os.path.join(a.out, name + "_noise.json")):
                subprocess.run([sys.executable, "-u", "-m", "scripts.eval_noise", "--root", a.root,
                                "--workers", "2", "--out", a.out,
                                "--ckpt", os.path.join(a.ckpt_dir, name + ".pt")], check=True)
    summary(a.out)


if __name__ == "__main__":
    main()
