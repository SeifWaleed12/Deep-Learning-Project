"""PyTorch Dataset for 12-class Speech Commands with MFCC / log-mel features.

Features (match Papers 1 and 3): 16 kHz, 30 ms window, 10 ms stride, 40 coefficients
-> tensor of shape (1, 40, 98) per 1-second clip.

Train-time augmentation: random time shift +/-100 ms, background noise (probability 0.8,
volume up to 0.1), optional SpecAugment masks (Paper 3).

Noise files: the 6 background clips are split into
  "train"   : doing_the_dishes, dude_miaowing, pink_noise, white_noise
  "heldout" : exercise_bike, running_tap   (never seen by the DAE)
  "all"     : all six (DEFAULT, same as the baselines were trained with)

Noisy evaluation: eval_snr_db=10 mixes noise at a fixed SNR into every clip
(deterministic per index). pairs=True returns (noisy, clean, label) for the autoencoder.
"""
import math
import os
import random

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset

from .index import build_index
from .labels import CLASSES

SAMPLE_RATE = 16000
NUM_SAMPLES = 16000
HELDOUT_NOISE = {"exercise_bike.wav", "running_tap.wav"}


def load_wav(path):
    """Read a 16 kHz wav file as a mono float32 array."""
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    assert sr == SAMPLE_RATE, f"expected 16 kHz, got {sr} for {path}"
    return wav


def load_noises(root, noise_set="all"):
    """Load the background noise files of one group: "train", "heldout" or "all"."""
    noise_dir = os.path.join(root, "_background_noise_")
    files = [f for f in sorted(os.listdir(noise_dir)) if f.endswith(".wav")]
    if noise_set == "train":
        files = [f for f in files if f not in HELDOUT_NOISE]
    elif noise_set == "heldout":
        files = [f for f in files if f in HELDOUT_NOISE]
    elif noise_set != "all":
        raise ValueError("noise_set must be 'train', 'heldout' or 'all'")
    assert files, f"no noise files found for noise_set={noise_set}"
    return [load_wav(os.path.join(noise_dir, f)) for f in files]


def pad_or_trim(wav, n=NUM_SAMPLES):
    """Force a clip to exactly n samples (1 second)."""
    if len(wav) >= n:
        return wav[:n]
    return np.pad(wav, (0, n - len(wav)))


def time_shift(wav, max_shift):
    """Shift the clip left or right by up to max_shift samples, filling with zeros."""
    s = random.randint(-max_shift, max_shift)
    if s > 0:
        return np.pad(wav, (s, 0))[:len(wav)]
    if s < 0:
        return np.pad(wav, (0, -s))[-s:]
    return wav


def random_noise_clip(noises, rng):
    """Cut a random 1-second piece from a random noise file."""
    noise = noises[rng.randrange(len(noises))]
    start = rng.randint(0, len(noise) - NUM_SAMPLES)
    return noise[start:start + NUM_SAMPLES]


def mix_at_snr(wav, noise, snr_db):
    """Scale noise so that 10*log10(P_signal / P_noise) = snr_db, then add."""
    p_sig = float(np.mean(wav ** 2))
    p_noise = float(np.mean(noise ** 2)) + 1e-12
    if p_sig < 1e-10:                      # silence clip: use a fixed noise level
        return noise * 0.05 / math.sqrt(p_noise)
    scale = math.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10)))
    return wav + scale * noise


class KWSDataset(Dataset):
    """Speech Commands clips as MFCC tensors.

    Default: (features, label), with the original augmentation in training.
    eval_snr_db: noise at a fixed SNR for testing.
    pairs=True: (noisy, clean, label), used for noise training and the autoencoder.
    """

    def __init__(self, root, split, features="mfcc", n_mels=40, n_mfcc=40,
                 noise_prob=0.8, noise_vol=0.1, shift_ms=100, spec_augment=False,
                 eval_snr_db=None, silence_pct=10, unknown_pct=10, seed=0,
                 noise_set="all", pairs=False, snr_range=(0.0, 20.0),
                 silence_zero_prob=0.0):
        self.root, self.split = root, split
        self.train = split == "train"
        self.items = build_index(root, split, silence_pct, unknown_pct, seed)
        self.noises = load_noises(root, noise_set)
        self.noise_prob, self.noise_vol = noise_prob, noise_vol
        self.max_shift = int(SAMPLE_RATE * shift_ms / 1000)
        self.spec_augment = spec_augment and self.train
        self.eval_snr_db = eval_snr_db
        self.seed = seed
        self.pairs = pairs
        self.snr_range = snr_range
        self.silence_zero_prob = silence_zero_prob

        melkwargs = dict(n_fft=480, win_length=480, hop_length=160,
                         n_mels=n_mels, center=False)   # 30 ms / 10 ms -> 98 frames
        if features == "mfcc":
            self.extract = torchaudio.transforms.MFCC(
                sample_rate=SAMPLE_RATE, n_mfcc=n_mfcc, melkwargs=melkwargs)
        elif features == "logmel":
            self.extract = torch.nn.Sequential(
                torchaudio.transforms.MelSpectrogram(sample_rate=SAMPLE_RATE, **melkwargs),
                torchaudio.transforms.AmplitudeToDB())
        else:
            raise ValueError("features must be 'mfcc' or 'logmel'")
        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=7)
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param=25)

    def __len__(self):
        return len(self.items)

    def _feat(self, wav):
        """Turn a waveform into MFCC features of shape (40, 98)."""
        wav = np.clip(wav, -1.0, 1.0).astype(np.float32)
        return self.extract(torch.from_numpy(wav))           # (n_coef, 98)

    def _get_pair(self, i, wav, label):
        """Noise training: 10% of clips stay clean, the rest get a random SNR from snr_range."""
        rng = random if self.train else random.Random(f"{self.seed}-{self.split}-{i}")
        clean = time_shift(wav, self.max_shift) if self.train else wav
        if rng.random() < 0.1:                                # keep some clean->clean pairs
            noisy = clean
        else:
            noisy = mix_at_snr(clean, random_noise_clip(self.noises, rng),
                               rng.uniform(*self.snr_range))
        return self._feat(noisy).unsqueeze(0), self._feat(clean).unsqueeze(0), label

    def __getitem__(self, i):
        path, label = self.items[i]
        is_silence = path is None
        wav = np.zeros(NUM_SAMPLES, dtype=np.float32) if is_silence \
            else pad_or_trim(load_wav(path))

        if self.pairs:
            return self._get_pair(i, wav, label)

        if self.train:
            wav = time_shift(wav, self.max_shift)
            if is_silence:
                # default: silence always gets noise (TF reference). silence_zero_prob > 0
                # keeps some exactly-zero clips, matching val/test silence (all zeros).
                if random.random() >= self.silence_zero_prob:
                    wav = wav + random.uniform(0, 1) * random_noise_clip(self.noises, random)
            elif random.random() < self.noise_prob:
                vol = random.uniform(0, self.noise_vol)
                wav = wav + vol * random_noise_clip(self.noises, random)
        elif self.eval_snr_db is not None:  # deterministic noisy test set
            rng = random.Random(f"{self.seed}-{self.split}-{i}")
            wav = mix_at_snr(wav, random_noise_clip(self.noises, rng), self.eval_snr_db)

        feats = self._feat(wav)
        if self.spec_augment:
            for _ in range(2):
                feats = self.freq_mask(feats.unsqueeze(0)).squeeze(0)
                feats = self.time_mask(feats.unsqueeze(0)).squeeze(0)
        return feats.unsqueeze(0), label                      # (1, n_coef, 98)


def class_names():
    """Return the 12 label names in index order."""
    return CLASSES
