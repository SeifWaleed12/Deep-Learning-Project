"""Tests the split logic on a tiny fake dataset (no audio libraries needed).
Run: python -m tests.test_index
"""
import os
import tempfile

from src.index import build_index
from src.labels import CLASS_TO_IDX, KEYWORDS, NUM_CLASSES


def make_fake(root):
    words = KEYWORDS + ["bed", "cat", "dog"]
    val, test = [], []
    for w in words:
        os.makedirs(os.path.join(root, w))
        for k in range(20):
            name = f"spk{k}_nohash_0.wav"
            open(os.path.join(root, w, name), "w").close()
            if k < 2:
                val.append(f"{w}/{name}")
            elif k < 4:
                test.append(f"{w}/{name}")
    os.makedirs(os.path.join(root, "_background_noise_"))
    open(os.path.join(root, "validation_list.txt"), "w").write("\n".join(val))
    open(os.path.join(root, "testing_list.txt"), "w").write("\n".join(test))


def test_splits():
    with tempfile.TemporaryDirectory() as root:
        make_fake(root)
        sets = {s: build_index(root, s) for s in ("train", "val", "test")}
        paths = {s: {p for p, _ in v if p} for s, v in sets.items()}
        assert not (paths["train"] & paths["val"])
        assert not (paths["train"] & paths["test"])
        assert not (paths["val"] & paths["test"])
        for s, items in sets.items():
            labels = [l for _, l in items]
            assert all(0 <= l < NUM_CLASSES for l in labels)
            n_kw = sum(1 for l in labels if l >= 2)
            assert labels.count(CLASS_TO_IDX["silence"]) == round(n_kw * 0.1)
            assert labels.count(CLASS_TO_IDX["unknown"]) == round(n_kw * 0.1)
        assert sets["val"] == build_index(root, "val")  # deterministic
        print({s: len(v) for s, v in sets.items()}, "-> OK")


if __name__ == "__main__":
    test_splits()
