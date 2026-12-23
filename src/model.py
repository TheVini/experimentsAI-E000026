import math
import torch
import torch.nn as nn


class WavKANLayer(nn.Module):
    """y_j = sum_i w_ij * psi((z_i - t_ij) / s_ij), psi = Mexican hat; w, s, t learnable per edge (as in E000003/E000011/E000012)."""

    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__()
        self.norm = nn.BatchNorm1d(d_in, affine=False)
        self.w = nn.Parameter(torch.randn(d_out, d_in) * (init_mult / math.sqrt(d_in)))
        self.t = nn.Parameter(torch.empty(d_out, d_in).uniform_(-1.5, 1.5))
        self.log_s = nn.Parameter(torch.zeros(d_out, d_in))

    def forward(self, x):
        z = (self.norm(x).unsqueeze(1) - self.t) / self.log_s.exp()
        psi = (1 - z * z) * torch.exp(-0.5 * z * z)
        return (psi * self.w).sum(-1)


class DenseSiLU(nn.Module):
    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)
        nn.init.normal_(self.lin.weight, std=init_mult / math.sqrt(d_in)); nn.init.zeros_(self.lin.bias)

    def forward(self, x):
        return nn.functional.silu(self.lin(x))


def mlp_params(d_in, h):
    return (d_in * h + h) + (h * h + h) + (h + 1)


def wav_params(d_in, h):
    return 3 * d_in * h + d_in + 3 * h * h + h + (h + 1)


def wav_width(d_in, target):
    """Hidden width of the Wav-KAN whose parameter count is closest to `target`."""
    return min(range(2, 400), key=lambda h: abs(wav_params(d_in, h) - target))


HIDDEN = 64      # MLP hidden width (the "small" size of E000012: about 4.5-5k parameters)


class FitNet(nn.Module):
    """d_in -> hidden -> hidden -> 1 (as E000012 `_s`). Wav-KAN width is chosen so that its parameter count matches the MLP's."""

    def __init__(self, arm, d_in, init_mult=1.0):
        super().__init__()
        kind, _ = arm.split("_")
        if kind == "mlp":
            self.net = nn.Sequential(DenseSiLU(d_in, HIDDEN, init_mult), DenseSiLU(HIDDEN, HIDDEN, init_mult), nn.Linear(HIDDEN, 1))
        else:
            h = wav_width(d_in, mlp_params(d_in, HIDDEN))
            self.net = nn.Sequential(WavKANLayer(d_in, h, init_mult), WavKANLayer(h, h, init_mult), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def matrix_params(self):
        """Parameters that Muon handles: the two hidden weight matrices (dense weights, or the KAN amplitude matrices `w`).
        Not handled by Muon (AdamW instead): the 1-row output layer, biases, and the KAN translations `t` and log-scales."""
        out = []
        for m in self.net:
            if isinstance(m, DenseSiLU):
                out.append(m.lin.weight)
            elif isinstance(m, WavKANLayer):
                out.append(m.w)
        return out
