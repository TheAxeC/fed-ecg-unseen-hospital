"""Networks. GroupNorm instead of BatchNorm everywhere, so no algorithm has to decide what to do with running
statistics that differ between clients."""
import os

import torch
from torch import nn


def seed_everything(seed):
    """Seed torch and make the CUDA kernels deterministic, so one seed gives one result. The cuBLAS workspace
    setting must be in place before the first cuBLAS call."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


class _TimeMean(nn.Module):
    """Mean over the time axis, keeping a length-1 time axis. AdaptiveAvgPool1d(1) computes the same value, but its
    CUDA backward pass is not deterministic."""

    def forward(self, x):
        return x.mean(dim=-1, keepdim=True)


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _ResBlock(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.a = nn.Sequential(nn.Conv1d(c_in, c_out, 9, stride=stride, padding=4, bias=False),
                               nn.GroupNorm(8, c_out), nn.ReLU(),
                               nn.Conv1d(c_out, c_out, 9, padding=4, bias=False), nn.GroupNorm(8, c_out))
        self.skip = (nn.Identity() if stride == 1 and c_in == c_out else
                     nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.GroupNorm(8, c_out)))

    def forward(self, x):
        return torch.relu(self.a(x) + self.skip(x))


class ECGResNet(nn.Module):
    """12-lead multi-label classifier: a 1-D ResNet over 10 s at 100 Hz, one logit per class."""

    def __init__(self, n_classes, n_leads=12, width=32):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv1d(n_leads, w, 15, stride=2, padding=7, bias=False),
                                  nn.GroupNorm(8, w), nn.ReLU())
        self.blocks = nn.Sequential(_ResBlock(w, w, 1), _ResBlock(w, 2 * w, 2), _ResBlock(2 * w, 4 * w, 2),
                                    _ResBlock(4 * w, 4 * w, 2), _TimeMean())
        self.head = nn.Linear(4 * w, n_classes)

    def features(self, x):
        return self.blocks(self.stem(x)).squeeze(-1)

    def forward(self, x):
        return self.head(self.features(x))
