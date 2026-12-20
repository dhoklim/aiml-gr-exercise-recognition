"""Models for the GR experiment. One frame = one pose (D numbers: 99 raw/norm, 198 with velocity).

baseline : the course ActionMLP, imported unchanged from p3_train_mlp.py (30-frame window).
cnn1d    : 1D CNN over a 30-frame window (my full-window model).
free     : count-free search model. Shared MLP per frame -> mean over the given 1..4 frames -> classifier.
fill     : slot-filling search model. 4 slots; with n < 4 frames the slots repeat them in time order
           (slot i = frame[i*n//4]: 2 frames -> a a b b, 3 frames -> a a b c); 4 slots concatenated -> MLP.
judge    : same structure as fill, trained on 4 frames only; reads the 4 kept frames together.
"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p3_train_mlp import ActionMLP  # noqa: E402,F401  (course baseline, unchanged)

SLOTS = 4


class Conv1DNet(nn.Module):
    def __init__(self, dim, num_classes, width=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(dim, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
            nn.Conv1d(width, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(width, num_classes))

    def forward(self, x):  # (B,T,D)
        return self.net(x.transpose(1, 2))


class SetFree(nn.Module):
    def __init__(self, dim, num_classes, width=256):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(dim, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, num_classes))

    def forward(self, x, n):  # x (B,K,D) with the first n[b] rows valid, n (B,)
        h = self.enc(x)
        mask = (torch.arange(x.shape[1], device=x.device)[None] < n[:, None]).float()
        h = (h * mask[..., None]).sum(1) / n[:, None].float()
        return self.head(h)


def fill_slots(x, n):
    """(B,K,D) with first n valid -> (B,4,D) by repeating in time order."""
    idx = (torch.arange(SLOTS, device=x.device)[None] * n[:, None]) // SLOTS  # (B,4)
    return torch.gather(x, 1, idx[..., None].expand(-1, -1, x.shape[2]))


class SetFill(nn.Module):
    def __init__(self, dim, num_classes, width=512):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(SLOTS * dim, width), nn.ReLU(),
                                 nn.Linear(width, width // 2), nn.ReLU(), nn.Linear(width // 2, num_classes))

    def forward(self, x, n):
        return self.net(fill_slots(x, n))


def build(kind, dim, num_classes, window=30):
    if kind == "baseline":
        return ActionMLP(input_size=window * dim, num_classes=num_classes)
    if kind == "cnn1d":
        return Conv1DNet(dim, num_classes)
    if kind == "free":
        return SetFree(dim, num_classes)
    if kind in ("fill", "judge"):
        return SetFill(dim, num_classes)
    raise ValueError(kind)


SET_MODELS = ("free", "fill", "judge")
WINDOW_MODELS = ("baseline", "cnn1d")
