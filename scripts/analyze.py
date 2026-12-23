"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}, results/ratio.png.
Per task: log(test nRMSE), Welch muon vs adamw, Cohen's d (pooled SD on log), TOST margin ln 1.10, Holm within each confirmatory family of 6 tasks.
Primary family P: wav_muon vs wav_adamw. Secondary family S: mlp_muon vs mlp_adamw. Exploratory (no correction): interaction and cross-model contrasts."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ALPHA = 0.05
MARGIN = math.log(1.10)
TASKS = ["california", "diabetes", "gauss", "relmom", "coulomb", "planck"]
FAMILIES = {"P (primary): Wav-KAN, Muon vs AdamW": ("wav_muon", "wav_adamw"), "S (secondary): MLP, Muon vs AdamW": ("mlp_muon", "mlp_adamw")}
EXPLORATORY = {"wav_adamw vs mlp_adamw (replicates E000012 `wav_s` vs `mlp_s`)": ("wav_adamw", "mlp_adamw"),
               "wav_muon vs mlp_muon": ("wav_muon", "mlp_muon")}


def load(task, arm, key="test_nrmse"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / "final").glob(f"{task}_{arm}_seed*.json"))])


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def compare(a, b):
    la, lb = np.log(a), np.log(b)
    na, nb = len(la), len(lb)
    va, vb = la.var(ddof=1), lb.var(ddof=1)
    diff = la.mean() - lb.mean()
    se = math.sqrt(va / na + vb / nb)
    df = se**4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tc = stats.t.ppf(1 - ALPHA / 2, df)
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    p = 2 * stats.t.sf(abs(diff / se), df)
    p_tost = max(stats.t.sf((diff + MARGIN) / se, df), stats.t.cdf((diff - MARGIN) / se, df))
    return {"ratio": math.exp(diff), "ratio_ci95": [math.exp(diff - tc * se), math.exp(diff + tc * se)], "cohens_d": diff / sp,
            "p_raw": p, "p_tost": p_tost, "equivalent": bool(p_tost < ALPHA), "beyond_margin": bool(abs(diff) >= MARGIN)}


def interaction(t):
    """Exploratory: (log wav_muon - log wav_adamw) - (log mlp_muon - log mlp_adamw); Welch-type CI on the exp scale."""
    g = {k: np.log(load(t, k)) for k in ("wav_muon", "wav_adamw", "mlp_muon", "mlp_adamw")}
    est = (g["wav_muon"].mean() - g["wav_adamw"].mean()) - (g["mlp_muon"].mean() - g["mlp_adamw"].mean())
    var = sum(v.var(ddof=1) / len(v) for v in g.values())
    se = math.sqrt(var)
    z = stats.norm.ppf(0.975)
    return math.exp(est), [math.exp(est - z * se), math.exp(est + z * se)]


def rows_for(tr, ba, holm_family=True):
    rows = []
    for t in TASKS:
        if not list((RES / "final").glob(f"{t}_{tr}_seed*.json")):
            continue
        a, b = load(t, tr), load(t, ba)
        r = compare(a, b)
        r.update({"task": t, "median_treatment": float(np.median(a)), "median_baseline": float(np.median(b)),
                  "sec_treatment": float(load(t, tr, "train_seconds").mean()), "sec_baseline": float(load(t, ba, "train_seconds").mean()),
                  "diverged": int(load(t, tr, "diverged").sum() + load(t, ba, "diverged").sum())})
        rows.append(r)
    if holm_family:
        for r, ph in zip(rows, holm(np.array([r["p_raw"] for r in rows]))):
            r["p_holm"] = float(ph)
    return rows


def table(rows, tr, ba, key="p_holm", label="Holm"):
    lines = [f"| Task | median nRMSE ({tr} / {ba}) | ratio (95% CI) | Cohen's d (log) | p ({label}) | p (TOST) | Verdict | diverged | s/run |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sig = r[key] < ALPHA and r["beyond_margin"]
        verdict = (f"{tr} better" if r["ratio"] < 1 else f"{ba} better") if sig else ("equivalent" if r["equivalent"] else "inconclusive")
        r["verdict"] = verdict
        lines.append(f"| {r['task']} | {r['median_treatment']:.4f} / {r['median_baseline']:.4f} | {r['ratio']:.2f} [{r['ratio_ci95'][0]:.2f}, {r['ratio_ci95'][1]:.2f}] | "
                     f"{r['cohens_d']:+.2f} | {r[key]:.4f} | {r['p_tost']:.4f} | {verdict} | {r['diverged']} | {r['sec_treatment']:.1f} / {r['sec_baseline']:.1f} |")
    return lines


def main():
    out = {"margin_ratio": 1.10, "families": {}, "exploratory": {}}
    lines = ["# E000026 results"]
    for fam, (tr, ba) in FAMILIES.items():
        rows = rows_for(tr, ba)
        out["families"][fam] = rows
        lines += ["", f"## {fam}: `{tr}` / `{ba}` (test nRMSE, lower is better; ratio of geometric means; Holm over {len(rows)} tasks; TOST margin ±10%)", ""] + table(rows, tr, ba)
    for name, (tr, ba) in EXPLORATORY.items():
        rows = rows_for(tr, ba, holm_family=False)
        for r in rows:
            r["p_holm"] = r["p_raw"]
        out["exploratory"][name] = rows
        lines += ["", f"## Exploratory (uncorrected p): {name}", ""] + table(rows, tr, ba, "p_holm", "raw")
    inter = {}
    lines += ["", "## Exploratory: interaction = (wav_muon/wav_adamw) / (mlp_muon/mlp_adamw), 95% CI (normal approximation)", "", "| Task | interaction ratio (95% CI) |", "|---|---|"]
    for t in TASKS:
        if list((RES / "final").glob(f"{t}_mlp_adamw_seed*.json")):
            e, ci = interaction(t)
            inter[t] = {"ratio": e, "ci95": ci}
            lines.append(f"| {t} | {e:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] |")
    out["interaction"] = inter
    tune = {}
    for p in (RES / "tune").glob("*_trial*.json"):
        j = json.loads(p.read_text(encoding="utf-8"))
        tune.setdefault(f"{j['task']}_{j['arm']}", []).append(j["val_nrmse"])
    out["tuning"] = {k: {"best_val": min(v), "median_val": float(np.median(v)), "trials": len(v)} for k, v in sorted(tune.items())}
    lines += ["", "## Tuning spread (validation nRMSE over the 16 trials; median / best; lower spread = less sensitive to the draw)", "", "| Task | wav_adamw | wav_muon | mlp_adamw | mlp_muon |", "|---|---|---|---|---|"]
    for t in TASKS:
        cells = []
        for arm in ("wav_adamw", "wav_muon", "mlp_adamw", "mlp_muon"):
            v = out["tuning"].get(f"{t}_{arm}")
            cells.append(f"{v['median_val']:.4f} / {v['best_val']:.4f}" if v else "—")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.5))
    w = 0.38
    for k, (fam, rows) in enumerate(out["families"].items()):
        ax.bar(np.arange(len(rows)) + (k - 0.5) * w, [r["ratio"] for r in rows], w, label=fam.split(":")[1].strip())
    ax.set_xticks(range(len(TASKS))); ax.set_xticklabels(TASKS, fontsize=8)
    ax.axhline(1, color="k", lw=0.8); ax.set_yscale("log"); ax.set_ylabel("test nRMSE ratio, Muon / AdamW"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(RES / "ratio.png", dpi=150)


if __name__ == "__main__":
    main()
