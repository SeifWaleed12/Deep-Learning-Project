"""Denoising autoencoder (DAE) front-end for MFCC features.

Input/output: (B, 1, 40, 98). It works in a per-coefficient normalized space and returns
values in the original MFCC scale, so any trained baseline can be placed after it
without retraining. The output layer starts at zero, so at initialization the DAE is
the identity (output = input); training learns the correction noisy -> clean.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def cbr(i, o, stride=1):
    """Conv 3x3 -> batch norm -> ReLU."""
    return nn.Sequential(nn.Conv2d(i, o, 3, stride=stride, padding=1, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class DenoisingAE(nn.Module):
    """Small convolutional encoder-decoder with skip connections. Predicts a correction to the input."""

    def __init__(self, n_feat=40, ch=8):
        super().__init__()
        self.ch = ch
        self.register_buffer("mean", torch.zeros(1, 1, n_feat, 1))
        self.register_buffer("std", torch.ones(1, 1, n_feat, 1))
        self.e1 = cbr(1, ch)
        self.e2 = cbr(ch, 2 * ch, 2)          # downsample x2
        self.e3 = cbr(2 * ch, 4 * ch, 2)      # downsample x2 (bottleneck)
        self.d2 = cbr(6 * ch, 2 * ch)         # upsample + skip from e2
        self.d1 = cbr(3 * ch, ch)             # upsample + skip from e1
        self.out = nn.Conv2d(ch, 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def set_stats(self, mean, std):
        """Store the mean and standard deviation of each MFCC coefficient."""
        self.mean.copy_(mean.reshape(1, 1, -1, 1))
        self.std.copy_(std.reshape(1, 1, -1, 1))

    def normalize(self, x):
        """Scale MFCCs to zero mean and unit variance per coefficient."""
        return (x - self.mean) / self.std

    def forward(self, x):
        z = self.normalize(x)
        e1 = self.e1(z)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        d2 = self.d2(torch.cat([F.interpolate(e3, size=e2.shape[-2:], mode="nearest"), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="nearest"), e1], 1))
        return (z + self.out(d1)) * self.std + self.mean


class DenoisedClassifier(nn.Module):
    """DAE followed by a (frozen or trained) classifier."""

    def __init__(self, dae, clf):
        super().__init__()
        self.dae = dae
        self.clf = clf

    def forward(self, x):
        return self.clf(self.dae(x))


def load_dae(path, device):
    """Load a trained autoencoder from a checkpoint."""
    ck = torch.load(path, map_location=device, weights_only=True)
    dae = DenoisingAE(ch=ck["ch"]).to(device)
    dae.load_state_dict(ck["state_dict"])
    return dae
