"""Six regression tasks: two real tabular datasets and four closed-form physics formulas (inputs scaled to [-1, 1], target standardized)."""
import math
from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).resolve().parents[1] / "data"
SIZES = {"train": 5000, "val": 1000, "test": 5000}      # synthetic tasks

PHYS = {   # name: (input ranges, formula(torch tensors x0..))
    "gauss":   ([(-2, 2), (0.5, 2)],            lambda t, s: torch.exp(-t * t / (2 * s * s)) / (s * math.sqrt(2 * math.pi))),
    "relmom":  ([(1, 5), (0.1, 0.9)],           lambda m, v: m * v / torch.sqrt(1 - v * v)),
    "coulomb": ([(1, 5), (1, 5), (1, 5)],       lambda q1, q2, r: q1 * q2 / (r * r)),
    "planck":  ([(0.5, 5), (0.5, 3)],           lambda w, T: w ** 3 / torch.expm1(w / T)),
}
TASKS = ["california", "diabetes", "gauss", "relmom", "coulomb", "planck"]


def _split(x, y, n_tr, n_va, seed=777):
    g = torch.Generator().manual_seed(seed)
    p = torch.randperm(len(x), generator=g)
    i = {"train": p[:n_tr], "val": p[n_tr:n_tr + n_va], "test": p[n_tr + n_va:]}
    return {k: (x[v], y[v]) for k, v in i.items()}


def load(task, dev="cuda", data_seed=777):
    """data_seed 777 = the data of E000026 (used for tuning); the final runs of r2 use a new draw / split per seed."""
    if task in PHYS:
        ranges, f = PHYS[task]
        g = torch.Generator().manual_seed(data_seed)
        n = sum(SIZES.values())
        u = torch.rand(n, len(ranges), generator=g)
        raw = [lo + (hi - lo) * u[:, j] for j, (lo, hi) in enumerate(ranges)]
        x, y = u * 2 - 1, f(*raw)
        d = _split(x, y, SIZES["train"], SIZES["val"], data_seed)
    else:
        from sklearn.datasets import fetch_california_housing, load_diabetes
        if task == "california":
            b = fetch_california_housing(data_home=str(DATA))
            n_tr, n_va = 14448, 3096
        else:
            b = load_diabetes()
            n_tr, n_va = 309, 66
        x, y = torch.tensor(b.data, dtype=torch.float32), torch.tensor(b.target, dtype=torch.float32)
        d = _split(x, y, n_tr, n_va, data_seed)
        mu, sd = d["train"][0].mean(0), d["train"][0].std(0).clamp_min(1e-6)       # standardize features with train statistics
        d = {k: ((a - mu) / sd, b_) for k, (a, b_) in d.items()}
    mu, sd = d["train"][1].mean(), d["train"][1].std()
    return {k: ((a.to(dev)), ((b_ - mu) / sd).to(dev)) for k, (a, b_) in d.items()}
