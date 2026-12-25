"""Baseline models. Input: (B, 1, 40, 98) = (batch, 1, MFCC coefficients, time frames).

  res8   : Tang & Lin 2018 (res8, n=45 feature maps, about 110K params)
  dscnn  : Zhang et al. 2017 (DS-CNN small: C(64,10,4,2,2) + 4 x DSC(64,3,1))
  kwt1   : Berg et al. 2021 (KWT-1: dim 64, MLP 256, 1 head, 12 layers, PostNorm)

Deviation shared by all models: a per-coefficient BatchNorm on the input
(MFCC values have very different scales). Document this in the report.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .labels import NUM_CLASSES


def count_params(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class InputNorm(nn.Module):
    """BatchNorm over each MFCC coefficient (treats the frequency axis as channels)."""

    def __init__(self, n_feat=40):
        super().__init__()
        self.bn = nn.BatchNorm2d(n_feat)

    def forward(self, x):                                   # (B, 1, F, T)
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


# ----------------------------------------------------------------- Paper 1: res8
class ResBlock(nn.Module):
    """conv3x3 -> ReLU -> BN -> conv3x3 -> ReLU -> BN, then add the input: H(x) = F(x) + x."""

    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = self.bn1(F.relu(self.conv1(x)))
        y = self.bn2(F.relu(self.conv2(y)))
        return x + y


class Res8(nn.Module):
    """Paper 1: one convolution, average pooling, then 3 residual blocks (45 channels)."""

    def __init__(self, n=45, num_classes=NUM_CLASSES, n_feat=40):
        super().__init__()
        self.norm = InputNorm(n_feat)
        self.conv0 = nn.Conv2d(1, n, 3, padding=1, bias=False)
        self.pool = nn.AvgPool2d((3, 4))       # 3 along frequency, 4 along time
        self.blocks = nn.Sequential(*[ResBlock(n) for _ in range(3)])
        self.fc = nn.Linear(n, num_classes)

    def forward(self, x):
        x = self.norm(x)
        x = self.pool(F.relu(self.conv0(x)))
        x = self.blocks(x)
        return self.fc(x.mean(dim=(2, 3)))


# ------------------------------------------------------- Paper 2: DS-CNN (small)
class DSBlock(nn.Module):
    """Depthwise 3x3 (one filter per channel) -> BN -> ReLU -> pointwise 1x1 -> BN -> ReLU."""

    def __init__(self, ch, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, 3, stride=stride, padding=1, groups=ch, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.pw = nn.Conv2d(ch, ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        x = F.relu(self.bn1(self.dw(x)))
        return F.relu(self.bn2(self.pw(x)))


class DSCNN(nn.Module):
    """Paper 2: one convolution, then 4 depthwise separable blocks (64 channels)."""

    def __init__(self, ch=64, n_blocks=4, num_classes=NUM_CLASSES, n_feat=40):
        super().__init__()
        self.norm = InputNorm(n_feat)
        # kernel 4 (frequency) x 10 (time), stride 2 x 2
        self.conv = nn.Conv2d(1, ch, (4, 10), stride=(2, 2), padding=(2, 5), bias=False)
        self.bn = nn.BatchNorm2d(ch)
        self.blocks = nn.Sequential(*[DSBlock(ch) for _ in range(n_blocks)])
        self.fc = nn.Linear(ch, num_classes)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(self.norm(x))))
        x = self.blocks(x)
        return self.fc(x.mean(dim=(2, 3)))


# ----------------------------------------------------------- Paper 3: KWT-1
class KWTBlock(nn.Module):
    """PostNorm encoder block: X = LN(X + MSA(X)); X = LN(X + MLP(X))."""

    def __init__(self, dim, mlp_dim, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln1 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim))
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.ln1(x + self.attn(x, x, x, need_weights=False)[0])
        return self.ln2(x + self.mlp(x))


class KWT(nn.Module):
    """Paper 3: each time frame is a token; the class token gives the prediction."""

    def __init__(self, dim=64, mlp_dim=256, heads=1, depth=12, n_feat=40,
                 n_frames=98, num_classes=NUM_CLASSES):
        super().__init__()
        self.norm = InputNorm(n_feat)
        self.proj = nn.Linear(n_feat, dim)                     # W0: F -> d
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))        # class token
        self.pos = nn.Parameter(torch.zeros(1, n_frames + 1, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([KWTBlock(dim, mlp_dim, heads) for _ in range(depth)])
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        x = self.norm(x).squeeze(1).transpose(1, 2)            # (B, T, F): one token per time window
        x = self.proj(x)
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], dim=1) + self.pos
        for blk in self.blocks:
            x = blk(x)
        return self.head(x[:, 0])


def build_model(name):
    """Create a model by name: "res8", "dscnn" or "kwt1"."""
    if name == "res8":
        return Res8()
    if name == "dscnn":
        return DSCNN()
    if name == "kwt1":
        return KWT()
    raise ValueError(f"unknown model {name}")
