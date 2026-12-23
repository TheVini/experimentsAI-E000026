"""Muon (Newton-Schulz orthogonalized Nesterov momentum; conv kernels reshaped to (out, in*k*k)) and the optimizer factory."""
import torch


@torch.no_grad()
def newton_schulz(g, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315                       # quintic coefficients (Jordan et al.)
    x = g.float()
    x = x / (x.norm() + 1e-7)
    tr = x.shape[0] > x.shape[1]
    if tr:
        x = x.T
    for _ in range(steps):
        m = x @ x.T
        x = a * x + (b * m + c * m @ m) @ x
    return (x.T if tr else x).to(g.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr, weight_decay, momentum=0.95, ns_steps=5):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("m", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(p.grad)
                upd = (p.grad + g["momentum"] * buf).reshape(p.shape[0], -1)       # Nesterov
                upd = newton_schulz(upd, g["ns_steps"]) * max(1.0, upd.shape[0] / upd.shape[1]) ** 0.5
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(upd.reshape(p.shape), alpha=-g["lr"])


def make(family_opt, model, cfg):
    """Return a list of optimizers. *_adamw: AdamW on every parameter. *_muon: Muon on model.matrix_params(), AdamW (aux_lr, no decay) on the rest."""
    if family_opt.endswith("adamw"):
        return [torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])]
    mats = model.matrix_params()
    ids = {id(p) for p in mats}
    rest = [p for p in model.parameters() if id(p) not in ids]
    return [Muon(mats, lr=cfg["lr"], weight_decay=cfg["weight_decay"]),
            torch.optim.AdamW(rest, lr=cfg["aux_lr"], weight_decay=0.0)]
