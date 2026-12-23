# E000026 results

## P (primary): Wav-KAN, Muon vs AdamW: `wav_muon` / `wav_adamw` (test nRMSE, lower is better; ratio of geometric means; Holm over 6 tasks; TOST margin ±10%)

| Task | median nRMSE (wav_muon / wav_adamw) | ratio (95% CI) | Cohen's d (log) | p (Holm) | p (TOST) | Verdict | diverged | s/run |
|---|---|---|---|---|---|---|---|---|
| california | 0.4335 / 0.4320 | 1.00 [0.98, 1.02] | +0.08 | 1.0000 | 0.0000 | equivalent | 0 | 62.3 / 54.0 |
| diabetes | 0.9929 / 0.9715 | 0.99 [0.91, 1.08] | -0.08 | 1.0000 | 0.0217 | equivalent | 0 | 66.6 / 30.7 |
| gauss | 0.0052 / 0.0025 | 2.17 [1.91, 2.46] | +5.75 | 0.0000 | 1.0000 | wav_adamw better | 0 | 60.5 / 45.6 |
| relmom | 0.0041 / 0.0024 | 1.79 [1.62, 1.97] | +5.61 | 0.0000 | 1.0000 | wav_adamw better | 0 | 11.6 / 10.5 |
| coulomb | 0.0156 / 0.0106 | 1.47 [1.30, 1.67] | +2.86 | 0.0000 | 0.9999 | wav_adamw better | 0 | 70.6 / 33.9 |
| planck | 0.0030 / 0.0013 | 2.55 [2.27, 2.87] | +7.62 | 0.0000 | 1.0000 | wav_adamw better | 0 | 63.0 / 46.1 |

## S (secondary): MLP, Muon vs AdamW: `mlp_muon` / `mlp_adamw` (test nRMSE, lower is better; ratio of geometric means; Holm over 6 tasks; TOST margin ±10%)

| Task | median nRMSE (mlp_muon / mlp_adamw) | ratio (95% CI) | Cohen's d (log) | p (Holm) | p (TOST) | Verdict | diverged | s/run |
|---|---|---|---|---|---|---|---|---|
| california | 0.4662 / 0.4586 | 1.03 [1.00, 1.05] | +0.91 | 0.1154 | 0.0000 | equivalent | 0 | 10.8 / 2.8 |
| diabetes | 0.8396 / 1.1327 | 0.74 [0.67, 0.82] | -2.84 | 0.0001 | 0.9996 | mlp_muon better | 0 | 25.4 / 7.6 |
| gauss | 0.0040 / 0.0059 | 0.65 [0.57, 0.75] | -2.99 | 0.0000 | 1.0000 | mlp_muon better | 0 | 30.8 / 3.9 |
| relmom | 0.0042 / 0.0047 | 0.89 [0.77, 1.03] | -0.76 | 0.1154 | 0.6191 | inconclusive | 0 | 6.7 / 2.2 |
| coulomb | 0.0071 / 0.0026 | 2.63 [2.23, 3.10] | +5.61 | 0.0000 | 1.0000 | mlp_adamw better | 0 | 22.6 / 5.6 |
| planck | 0.0013 / 0.0014 | 0.89 [0.81, 0.98] | -1.11 | 0.0693 | 0.6462 | inconclusive | 0 | 28.2 / 3.9 |

## Exploratory (uncorrected p): wav_adamw vs mlp_adamw (replicates E000012 `wav_s` vs `mlp_s`)

| Task | median nRMSE (wav_adamw / mlp_adamw) | ratio (95% CI) | Cohen's d (log) | p (raw) | p (TOST) | Verdict | diverged | s/run |
|---|---|---|---|---|---|---|---|---|
| california | 0.4320 / 0.4586 | 0.94 [0.92, 0.96] | -2.73 | 0.0000 | 0.0007 | equivalent | 0 | 54.0 / 2.8 |
| diabetes | 0.9715 / 1.1327 | 0.85 [0.76, 0.94] | -1.51 | 0.0043 | 0.9150 | wav_adamw better | 0 | 30.7 / 7.6 |
| gauss | 0.0025 / 0.0059 | 0.39 [0.34, 0.45] | -6.13 | 0.0000 | 1.0000 | wav_adamw better | 0 | 45.6 / 3.9 |
| relmom | 0.0024 / 0.0047 | 0.50 [0.44, 0.58] | -4.85 | 0.0000 | 1.0000 | wav_adamw better | 0 | 10.5 / 2.2 |
| coulomb | 0.0106 / 0.0026 | 4.17 [3.71, 4.70] | +11.30 | 0.0000 | 1.0000 | mlp_adamw better | 0 | 33.9 / 5.6 |
| planck | 0.0013 / 0.0014 | 0.83 [0.74, 0.94] | -1.43 | 0.0058 | 0.9249 | wav_adamw better | 0 | 46.1 / 3.9 |

## Exploratory (uncorrected p): wav_muon vs mlp_muon

| Task | median nRMSE (wav_muon / mlp_muon) | ratio (95% CI) | Cohen's d (log) | p (raw) | p (TOST) | Verdict | diverged | s/run |
|---|---|---|---|---|---|---|---|---|
| california | 0.4335 / 0.4662 | 0.92 [0.90, 0.95] | -2.89 | 0.0000 | 0.1768 | inconclusive | 0 | 62.3 / 10.8 |
| diabetes | 0.9929 / 0.8396 | 1.14 [1.05, 1.24] | +1.51 | 0.0039 | 0.8089 | mlp_muon better | 0 | 66.6 / 25.4 |
| gauss | 0.0052 / 0.0040 | 1.30 [1.16, 1.46] | +2.15 | 0.0001 | 0.9966 | mlp_muon better | 0 | 60.5 / 30.8 |
| relmom | 0.0041 / 0.0042 | 1.01 [0.90, 1.13] | +0.06 | 0.8997 | 0.0558 | inconclusive | 0 | 11.6 / 6.7 |
| coulomb | 0.0156 / 0.0071 | 2.33 [1.97, 2.77] | +4.74 | 0.0000 | 1.0000 | mlp_muon better | 0 | 70.6 / 22.6 |
| planck | 0.0030 / 0.0013 | 2.39 [2.18, 2.61] | +8.95 | 0.0000 | 1.0000 | mlp_muon better | 0 | 63.0 / 28.2 |

## Exploratory: interaction = (wav_muon/wav_adamw) / (mlp_muon/mlp_adamw), 95% CI (normal approximation)

| Task | interaction ratio (95% CI) |
|---|---|
| california | 0.98 [0.95, 1.01] |
| diabetes | 1.34 [1.19, 1.52] |
| gauss | 3.31 [2.79, 3.93] |
| relmom | 2.01 [1.71, 2.36] |
| coulomb | 0.56 [0.46, 0.68] |
| planck | 2.86 [2.49, 3.29] |

## Tuning spread (validation nRMSE over the 16 trials; median / best; lower spread = less sensitive to the draw)

| Task | wav_adamw | wav_muon | mlp_adamw | mlp_muon |
|---|---|---|---|---|
| california | 0.4512 / 0.4418 | 0.4496 / 0.4435 | 0.4661 / 0.4573 | 0.4890 / 0.4637 |
| diabetes | 0.9932 / 0.8748 | 0.9562 / 0.8865 | 1.4026 / 1.1498 | 1.0181 / 0.8361 |
| gauss | 0.0044 / 0.0023 | 0.0082 / 0.0050 | 0.0212 / 0.0069 | 0.0095 / 0.0044 |
| relmom | 0.0034 / 0.0019 | 0.0099 / 0.0037 | 0.0150 / 0.0047 | 0.0076 / 0.0024 |
| coulomb | 0.0168 / 0.0120 | 0.0227 / 0.0165 | 0.0088 / 0.0036 | 0.0147 / 0.0088 |
| planck | 0.0026 / 0.0011 | 0.0079 / 0.0029 | 0.0063 / 0.0014 | 0.0014 / 0.0010 |
