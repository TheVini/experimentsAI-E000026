"""E000026-r2 training entry point (revised version of E000026).

python -m src.main --stage smoke                         # 200 steps per (task, arm)
python -m src.main --stage tune  [--task T] [--arm A]    # random search per (task, arm): own draws, mean validation nRMSE over 3 tuning seeds
python -m src.main --stage final [--task T] [--arm A]    # 10 seeds per (task, arm); each seed also draws new data (synthetic) or a new split (real)
"""
import argparse, json, math, time, zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import data, runlog
from .model import FitNet
from .optim import Muon

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPACE = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
DEV = "cuda"
ARMS = list(SPACE["arms"])


def sample_trials(opt, task, arm):
    """INDEPENDENT draws: every (task, arm) has its own random stream (r2; E000026 shared the draws across arms)."""
    rng = np.random.default_rng([SPACE["sampler_seed"], zlib.crc32(f"{task}|{arm}".encode())])
    u = rng.uniform(size=(SPACE["n_trials"], 4))
    keys = list(SPACE["space"][opt])
    out = []
    for i in range(SPACE["n_trials"]):
        cfg = {}
        for j, k in enumerate(keys):
            lo, hi = SPACE["space"][opt][k]
            cfg[k] = float(math.exp(math.log(lo) + u[i, j] * (math.log(hi) - math.log(lo))))
        out.append(cfg)
    return out


def make_opts(model, opt, cfg):
    if opt == "adamw":
        return [torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=(0.9, 1.0 - cfg["one_minus_beta2"]))]
    mats = model.matrix_params()
    ids = {id(p) for p in mats}
    rest = [p for p in model.parameters() if id(p) not in ids]
    return [Muon(mats, lr=cfg["lr"], weight_decay=cfg["weight_decay"]), torch.optim.AdamW(rest, lr=cfg["aux_lr"], weight_decay=0.0)]


def fit_one(task, arm, cfg, seed, steps, d):
    torch.manual_seed(seed)
    xtr, ytr = d["train"]
    opt = arm.split("_")[1]
    model = FitNet(arm, xtr.shape[1], cfg["head_init_mult"]).to(DEV)
    opts = make_opts(model, opt, cfg)
    scheds = [torch.optim.lr_scheduler.CosineAnnealingLR(o, steps) for o in opts]
    t0 = time.monotonic()
    for _ in range(steps):
        model.train()
        loss = F.mse_loss(model(xtr), ytr)
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        for o, s in zip(opts, scheds):
            o.step(); s.step()
    torch.cuda.synchronize()
    secs = time.monotonic() - t0
    model.eval()
    with torch.no_grad():
        res = {k: float(F.mse_loss(model(d[k][0]), d[k][1]).sqrt()) for k in ("val", "test")}     # nRMSE (standardized target)
    div = not (math.isfinite(res["val"]) and math.isfinite(res["test"]))
    if div:
        res = {"val": 10.0, "test": 10.0}
    return {"val_nrmse": res["val"], "test_nrmse": res["test"], "train_seconds": secs, "diverged": div,
            "params": sum(p.numel() for p in model.parameters())}


def tune_trial(task, arm, cfg, d):
    """One trial = the same config trained with each of the tuning seeds; the score is the MEAN validation nRMSE."""
    rs = [fit_one(task, arm, cfg, sd, SPACE["steps"], d) for sd in SPACE["tune_seeds"]]
    return {"val_nrmse": float(np.mean([r["val_nrmse"] for r in rs])), "val_nrmse_by_seed": [r["val_nrmse"] for r in rs],
            "test_nrmse": float(np.mean([r["test_nrmse"] for r in rs])), "train_seconds": float(sum(r["train_seconds"] for r in rs)),
            "diverged": any(r["diverged"] for r in rs), "params": rs[0]["params"]}


def run_logged(name, fn):
    info = runlog.start_info()
    t0 = time.monotonic()
    status, result = 0, {}
    try:
        result = fn()
    except Exception as exc:   # failed runs are logged and count toward processing time
        status, result = 1, {"error": repr(exc)}
        raise
    finally:
        runlog.write({"name": name, **info, "duration_s": round(time.monotonic() - t0, 3), "status": status,
                      **{k: v for k, v in result.items() if k in ("test_nrmse", "diverged", "error")}})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "smoke"], required=True)
    ap.add_argument("--task", choices=SPACE["tasks"])
    ap.add_argument("--arm", choices=ARMS)
    a = ap.parse_args()
    tasks = [a.task] if a.task else SPACE["tasks"]
    arms = [a.arm] if a.arm else ARMS
    (RES / "tune").mkdir(parents=True, exist_ok=True); (RES / "final").mkdir(parents=True, exist_ok=True)
    for task in tasks:
        d = data.load(task, DEV)
        for arm in arms:
            opt = arm.split("_")[1]
            if a.stage == "smoke":
                cfg = {"lr": 3e-3 if opt == "adamw" else 2e-2, "weight_decay": 1e-4, "head_init_mult": 1.0, "aux_lr": 3e-3, "one_minus_beta2": 0.001}
                r = run_logged(f"smoke-{task}-{arm}", lambda: fit_one(task, arm, cfg, 0, 200, d))
                print(task, arm, r, flush=True)
            elif a.stage == "tune":
                for i, cfg in enumerate(sample_trials(opt, task, arm)):
                    out = RES / "tune" / f"{task}_{arm}_trial{i:02d}.json"
                    if out.exists():
                        continue
                    r = run_logged(f"tune-{task}-{arm}-t{i}", lambda: tune_trial(task, arm, cfg, d))
                    out.write_text(json.dumps({"task": task, "arm": arm, "trial": i, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                    print(task, arm, i, round(r["val_nrmse"], 4), flush=True)
            else:
                ts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{task}_{arm}_trial*.json"))]
                best = min(ts, key=lambda t: t["val_nrmse"])
                cfg = best["cfg"]
                (ROOT / "configs" / f"best_{task}_{arm}.yaml").write_text(yaml.safe_dump({"task": task, "arm": arm, "val_nrmse": best["val_nrmse"],
                    "median_val_nrmse": float(np.median([t["val_nrmse"] for t in ts])), **cfg}), encoding="utf-8")
                for seed in SPACE["final_seeds"]:
                    out = RES / "final" / f"{task}_{arm}_seed{seed}.json"
                    if out.exists():
                        continue
                    ds = data.load(task, DEV, SPACE["final_data_seed_base"] + seed)      # new data / split for every final seed
                    r = run_logged(f"final-{task}-{arm}-s{seed}", lambda: fit_one(task, arm, cfg, seed, SPACE["steps"], ds))
                    out.write_text(json.dumps({"task": task, "arm": arm, "seed": seed, "data_seed": SPACE["final_data_seed_base"] + seed, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                    print(task, arm, seed, round(r["test_nrmse"], 4), flush=True)


if __name__ == "__main__":
    main()
