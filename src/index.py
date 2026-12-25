"""Builds the (file, label) list for a split. Pure Python: no audio libraries needed.

Speech Commands V2 ships with validation_list.txt and testing_list.txt (official split,
speaker-disjoint). Every other file belongs to the training set.

Silence and unknown samples are added the way the TensorFlow reference does:
  * unknown: random subset of non-keyword words, size = unknown_pct % of keyword samples
  * silence: silent entries (path = None), size = silence_pct % of keyword samples
"""
import os
import random

from .labels import CLASS_TO_IDX, KEYWORDS, SILENCE, UNKNOWN


def _read_list(path):
    """Read one relative file path per line into a set."""
    with open(path) as f:
        return {line.strip() for line in f if line.strip()}


def build_index(root, split, silence_pct=10, unknown_pct=10, seed=0):
    """Return a list of (wav_path_or_None, label_idx) for split in {train, val, test}."""
    assert split in ("train", "val", "test")
    val_set = _read_list(os.path.join(root, "validation_list.txt"))
    test_set = _read_list(os.path.join(root, "testing_list.txt"))

    keyword_items, unknown_items = [], []
    for word in sorted(os.listdir(root)):
        word_dir = os.path.join(root, word)
        if word.startswith("_") or not os.path.isdir(word_dir):
            continue  # skips _background_noise_
        for fname in sorted(os.listdir(word_dir)):
            if not fname.endswith(".wav"):
                continue
            rel = f"{word}/{fname}"
            sp = "test" if rel in test_set else "val" if rel in val_set else "train"
            if sp != split:
                continue
            path = os.path.join(word_dir, fname)
            if word in KEYWORDS:
                keyword_items.append((path, CLASS_TO_IDX[word]))
            else:
                unknown_items.append((path, CLASS_TO_IDX[UNKNOWN]))

    rng = random.Random(f"{seed}-{split}")
    n_kw = len(keyword_items)
    n_unknown = int(round(n_kw * unknown_pct / 100))
    n_silence = int(round(n_kw * silence_pct / 100))
    rng.shuffle(unknown_items)
    unknown_items = unknown_items[:n_unknown]
    silence_items = [(None, CLASS_TO_IDX[SILENCE])] * n_silence

    return keyword_items + unknown_items + silence_items
