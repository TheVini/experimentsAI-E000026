# E000026-r2 — Muon vs AdamW for a wavelet-KAN and an MLP on regression tasks (revised version)

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000026 |
| Techniques | Muon optimizer, Wav-KAN, Kolmogorov-Arnold networks, scientific regression |
| References | [1], [2], [3], [4], [5] |
| Pros / cons | + Wav-KAN result replicated under a fairer protocol and larger (AdamW better by 47-155% on 4 of 6 tasks); Muon still lowers a small MLP's error by 26% (diabetes) and 35% (gauss); Version 1 and r2 differ only in the protocol, so the comparison isolates the tuning effect / − MLP gains from version 1 shrink (relmom 47% to 11%, planck 77% to 11%, inconclusive) when AdamW gets a fourth tuned hyperparameter; AdamW 2.6 times better on coulomb for the MLP; Noise-free formulas, 5k-parameter networks, full-batch, one tuning budget; five processes shared the GPU so run times are not comparable |
| Potential benefits | Fairer optimizer comparisons: give every arm the same number of tuned hyperparameters and independent draws before crediting Muon with a gain |
| Processing time | 13:02:24 |
| Conclusion | With four tuned hyperparameters in every arm, independent draws, three tuning seeds and new data for each seed (small networks, six tasks, one tuning budget), Muon again did not help a small Wav-KAN: its test error was 47-155% higher than with AdamW on four tasks (Holm p < 0.0001) and equivalent on two, while the Muon gain on a parameter-matched MLP shrank to 26% and 35% lower error on two tasks and became inconclusive on two others (version 1: 47-77%), so the Wav-KAN result replicates and the MLP result replicates only in direction |
| Concluded on | 2026-12-22 |
| Fields that may benefit | scientific machine learning, tabular regression |
| Relevance at conclusion | 2.65 |
| Relevance at last commit | 2.65 |
| DOI (Zenodo) | [10.5281/zenodo.25579571](https://doi.org/10.5281/zenodo.25579571) (all versions); v1.0.0: [10.5281/zenodo.25579572](https://doi.org/10.5281/zenodo.25579572) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000026](https://huggingface.co/datasets/Vigomba/experimentsAI-E000026) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

> This is revision 2 of the experiment (`E000026-r2`): it was rerun with a revised protocol (independent tuning draws per arm, tuning as long as the final stage, a replication criterion fixed before the first run). The first version was never published in a public repository.

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-22 · ERS at conclusion: 2.65 · ERS at last commit: 2.65 · Total processing time: 13:02:23 (sum of all run durations in `logs/runs.jsonl`, smoke tests included; five processes shared the GPU, wall-clock about 3 h 10 min) · Revised version (r2) of E000026, whose results stay unchanged as version 1 · Plan pre-registered by commit `f9916ac` (pushed to `origin/exp/E000026-r2` before the first tuning or final run).

## Why this revision exists

The critical review of 2026-12-22 (`docs/rigor-checklist.md`) found that version 1 could favour Muon: Muon had four tuned hyperparameters against three for AdamW and a wider learning-rate range; tuning used one seed and 12 draws shared by all arms; and the 10 seeds varied only the initialization on one data split per task, so the intervals understated the uncertainty. This revision keeps the question and the four arms of E000026 and removes those weaknesses.

## 1. Intention and hypothesis

**Question.** Does the version-1 result survive a stricter protocol? V1 found that Muon raised the test error of a small Wav-KAN by 20-43% on four of six tasks and lowered the error of a parameter-matched MLP by 32-77% on four of six tasks, so that the Wav-KAN advantage over the MLP (E000012) held only with AdamW.

**What changes (the protocol, not the question).**
1. Every (task, arm) tunes exactly **4** hyperparameters (AdamW now also tunes `1 - beta2`, which Muon's AdamW part keeps fixed; Muon tunes `aux_lr`).
2. **Independent** tuning draws per (task, arm): each has its own random stream (v1 paired the draws), **16** trials per arm (v1: 12).
3. **3 tuning seeds** per trial (1000, 1001, 1002); the trial score is the mean validation nRMSE (v1: one seed). The tuning run has the same 1 500 steps as the final runs (v1 was already this length).
4. **New data for every final seed:** each of the 10 final seeds (0-9) also uses a new random draw of the formula data (`gauss`, `relmom`, `coulomb`, `planck`) or a new random split of the real data (`california`, `diabetes`), data seed 100 + seed. Tuning used the data of version 1 (seed 777), so tuned settings are never selected on the final test points. The 10 seeds therefore vary initialization **and** data.

**Hypotheses (same families as v1; confirmatory, Holm within each family of 6 tasks).**
- **H1 (family P):** for each task, the geometric-mean test nRMSE of `wav_muon` differs from that of `wav_adamw` by at least 10% (two-sided, on log nRMSE). **Prediction from v1:** `wav_muon` is worse on gauss, relmom, coulomb, planck; equivalent or inconclusive on california and diabetes.
- **H0:** a difference beyond ±10% is rejected only if TOST at α = 0.05 (margin ±ln 1.10) shows the true ratio lies inside it; otherwise "inconclusive".
- **Family S (6 more comparisons, separate Holm):** `mlp_muon` vs `mlp_adamw`. **Prediction from v1:** Muon better on diabetes, gauss, relmom, planck; worse on coulomb; equivalent on california.
- **Replication criterion (decided now):** version 1 is called *replicated* for a family if the confirmatory verdict (Muon better / AdamW better / equivalent / inconclusive) agrees with v1 in at least 5 of the 6 tasks, and *not replicated* otherwise. The cell-by-cell comparison with v1 is reported either way.
- **Exploratory (uncorrected, labelled):** the interaction (Muon effect on the Wav-KAN divided by its effect on the MLP), `wav_adamw` vs `mlp_adamw`, `wav_muon` vs `mlp_muon`, and the spread of validation error over the 16 trials.

## 2. Methodology

### 2.1 Data
The six tasks of E000026: `california` (14 448 / 3 096 / 3 096), `diabetes` (309 / 66 / 67) and four noise-free closed-form formulas on uniform inputs (5 000 / 1 000 / 5 000): `gauss`, `relmom`, `coulomb`, `planck`; inputs scaled to [-1, 1], targets standardized with train statistics. Tuning uses data seed 777 (identical to v1); final seed s uses data seed 100 + s.

### 2.2 Models and arms
As in E000026 (about 4.4-5k parameters): `mlp` (SiLU, width 64) and `wav` (Wav-KAN, Mexican-hat wavelet per edge, width matched to the MLP parameter count), each with AdamW or Muon (Muon on the two hidden weight matrices, AdamW with `aux_lr` and no decay on the rest).

### 2.3 Training and tuning
Full-batch, 1 500 steps, cosine schedule to zero, fp32. Search spaces in `configs/search_space.yaml`: AdamW lr 1e-3..3e-2, weight decay 1e-6..1e-2, init multiplier 0.1..3, 1-beta2 1e-3..1e-1; Muon lr 2e-3..2e-1, weight decay 1e-6..1e-2, init multiplier 0.1..3, aux_lr 1e-3..3e-2 (log-uniform). Muon keeps the wider learning-rate range, as its useful learning rates are larger; the number of tuned hyperparameters and trials is equal.

### 2.4 Metrics
**Primary:** test nRMSE (standardized target), analysed as log nRMSE. **Secondary:** seconds per run, divergences (scored nRMSE 10, kept), tuning spread.

### 2.5 Procedure
Tune all (task, arm) → 10 final seeds per (task, arm) → `scripts/analyze.py` (unchanged analysis of E000026). Diverged runs are counted, no run is discarded, every run is in `logs/runs.jsonl`.

### 2.6 Statistics
Per task: Welch test on log test nRMSE, 95% CI on the geometric ratio (Muon / AdamW), Cohen's d, TOST margin ±ln 1.10, Holm over the 6 tasks within each family. Rule: Holm-significant and |ln ratio| ≥ ln 1.10 → "Muon better" or "AdamW better"; TOST significant → "equivalent"; otherwise "inconclusive".

### 2.7 Reproduce
`uv sync --frozen && bash scripts/reproduce.sh` (inside WSL2 Ubuntu; California Housing is downloaded by scikit-learn on first use).

### 2.8 Environment
Pinned `uv.lock`, one consumer GPU (RTX 3060 12 GB), PyTorch full-batch fp32.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered analysis. 6 tasks x 4 arms x 10 final seeds (each seed with new formula data or a new split of the real data), 16 independent tuning trials per arm with 3 tuning seeds each, no divergences.

### 3.1 Family P: `wav_muon` vs `wav_adamw` (ratio of test nRMSE, > 1 means Muon is worse)

| Task | r2 ratio (95% CI) | r2 d (log) | r2 Holm p | r2 verdict | v1 ratio | v1 verdict |
|---|---|---|---|---|---|---|
| california | 1.00 [0.98, 1.02] | +0.08 | 1.0000 | equivalent | 1.01 | equivalent |
| diabetes | 0.99 [0.91, 1.08] | -0.08 | 1.0000 | equivalent | 0.93 | inconclusive |
| gauss | 2.17 [1.91, 2.46] | +5.75 | < 0.0001 | AdamW better | 1.36 | AdamW better |
| relmom | 1.79 [1.62, 1.97] | +5.61 | < 0.0001 | AdamW better | 1.43 | AdamW better |
| coulomb | 1.47 [1.30, 1.67] | +2.86 | < 0.0001 | AdamW better | 1.20 | AdamW better |
| planck | 2.55 [2.27, 2.87] | +7.62 | < 0.0001 | AdamW better | 1.42 | AdamW better |

**Replicated** by the pre-registered criterion (5 of 6 verdicts agree; the one difference is "equivalent" in r2 against "inconclusive" in v1 on diabetes). The size of the Muon penalty is larger than in v1 (1.47-2.55 against 1.20-1.43).

### 3.2 Family S: `mlp_muon` vs `mlp_adamw` (ratio < 1 means Muon is better)

| Task | r2 ratio (95% CI) | r2 d (log) | r2 Holm p | r2 verdict | v1 ratio | v1 verdict |
|---|---|---|---|---|---|---|
| california | 1.03 [1.00, 1.05] | +0.91 | 0.1154 | equivalent | 1.03 | equivalent |
| diabetes | 0.74 [0.67, 0.82] | -2.84 | 0.0001 | Muon better | 0.68 | Muon better |
| gauss | 0.65 [0.57, 0.75] | -2.99 | < 0.0001 | Muon better | 0.28 | Muon better |
| relmom | 0.89 [0.77, 1.03] | -0.76 | 0.1154 | inconclusive | 0.53 | Muon better |
| coulomb | 2.63 [2.23, 3.10] | +5.61 | < 0.0001 | AdamW better | 1.28 | AdamW better |
| planck | 0.89 [0.81, 0.98] | -1.11 | 0.0693 | inconclusive | 0.23 | Muon better |

**Not replicated** by the pre-registered criterion (4 of 6 verdicts agree; relmom and planck change from "Muon better" to "inconclusive"). All directions are the same, but the Muon gains shrink a lot: gauss 72% -> 35% lower error, relmom 47% -> 11%, planck 77% -> 11%, diabetes 32% -> 26%; on coulomb AdamW is now 2.6 times better (v1: 1.28).

#### Exploratory (uncorrected p, labelled as such)
- `wav_adamw` vs `mlp_adamw` (replication of E000012): the Wav-KAN is better on gauss (0.39), relmom (0.50), planck (0.83), diabetes (0.85) and california (0.94, equivalent within the margin) and worse on coulomb (4.17).
- `wav_muon` vs `mlp_muon`: the MLP is better on diabetes, gauss, coulomb and planck; relmom is inconclusive; california inconclusive.
- Interaction (Muon effect on the Wav-KAN divided by its effect on the MLP): 0.56 (coulomb) to 3.31 (gauss); California 0.98.
- Tuning spread: with 4 tuned hyperparameters in every arm, the median validation nRMSE of AdamW is not systematically worse than that of Muon (for example planck: wav 0.0026 vs 0.0079, mlp 0.0063 vs 0.0014), so the "Muon is less sensitive to the draw" pattern of earlier experiments is not general.

### 3.3 Negative and unexpected findings
- The Muon advantage on the MLP depends strongly on how AdamW is tuned: giving AdamW a fourth tuned hyperparameter (beta2) and independent draws removed most of the advantage on relmom and planck. Version 1 therefore overstated the size of the Muon gain on small MLPs.
- The Wav-KAN advantage over the MLP with AdamW (E000012) survived the stricter protocol; with Muon it disappears, as in v1.
- Timing: five processes shared the GPU, so seconds per run in `results/summary.md` are inflated and not comparable with v1.

### 3.4 Threats to validity
- **What the seeds vary.** The 10 seeds vary the initialization and, new in this revision, the data (a new draw of the formula data or a new split of the real data per seed). The intervals therefore cover both, but only for these six tasks; they say nothing about other tasks.
- **Tuning.** 16 independent random-search trials per arm, 3 tuning seeds per trial, tuned on the data of version 1 and not on the final data; the configuration chosen on one data draw may be slightly sub-optimal for other draws, equally for all arms. Muon keeps a wider learning-rate range than AdamW (as its useful range differs); both tune 4 hyperparameters.
- **Compute and scope.** Equal steps (1 500) rather than equal wall-clock; networks of about 5k parameters trained full-batch, so the conclusions apply to small regression networks and one tuning budget, not to larger models or other optimizers' settings.
- **Data realism.** Four of six tasks are noise-free closed-form formulas on uniform inputs chosen by the author; two are real tabular sets; the Wav-KAN advantage in E000012 was found on the formulas.
- **Pre-registration.** Plan committed and pushed before the first run; the commit hash is in `experiment.yaml`. A 200-step smoke test per task and arm may precede the first tuning run (logged, counted, only to check that all arms run).
- **Replication.** This revision answers one question (does the v1 result survive); it is not a new hypothesis, and a result that differs from v1 is reported as such, with both versions kept.

- **Scope.** Six tasks, one model family at about 5k parameters, one tuning budget and one noise-free-formula design: the conclusion is for this setting only, not for other datasets or larger networks.
- **Added after the runs.** tuned settings were chosen on the data of version 1 (seed 777), not on the final data; the formulas are noise-free and chosen by the author; the full-batch 1 500-step protocol and 5k-parameter networks are small; Muon keeps a wider learning-rate range than AdamW.

### 3.5 Findings registered
- **F-078 (negative):** with a fair protocol (4 tuned hyperparameters in every arm, independent draws, 3 tuning seeds, new data for every final seed) Muon still did not help a small Wav-KAN on regression: test nRMSE was 47-155% higher than with AdamW on gauss, relmom, coulomb and planck (ratios 1.47-2.55, Holm p < 0.0001, d = 2.9-7.6), equivalent on california (1.00) and diabetes (0.99); 10 seeds. Revises the magnitude of F-065.
- **F-079 (mixed):** the Muon gain on a parameter-matched small MLP is much smaller than in version 1: 26% lower error on diabetes (Holm p = 0.0001) and 35% on gauss (p < 0.0001); inconclusive on relmom (0.89) and planck (0.89); AdamW 2.6 times better on coulomb; equivalent on california. Revises F-066.
- **F-080 (qualification of E000012, confirmed):** the Wav-KAN advantage over the MLP with AdamW holds under the stricter protocol (gauss 0.39, relmom 0.50, planck 0.83, diabetes 0.85; coulomb 4.17 against it), and with Muon on both the MLP is better on diabetes, gauss, coulomb and planck (exploratory, uncorrected p).

## 4. Paper draft

**Abstract.** In a first experiment, Muon raised the test error of a small wavelet-KAN (Wav-KAN) by 20-43% on four regression tasks while cutting the error of an MLP by up to 77%. That experiment tuned Muon with one more hyperparameter than AdamW, with one seed and shared draws. We repeat it with four tuned hyperparameters in every arm, independent random-search draws, three tuning seeds and new data for each of 10 final seeds. The Wav-KAN result is replicated and larger (AdamW better by 47-155% on four tasks, equivalent on two; Holm p < 0.0001); the MLP result is only partly replicated: Muon is still better on two tasks (26% and 35% lower error) but the gains on two others fall from 47% and 77% to an inconclusive 11%, and AdamW is 2.6 times better on one.

**Discussion.** A tuned-optimizer comparison is only as fair as the tuning of the weaker arm. Giving AdamW its missing hyperparameter (beta2) and independent draws removed most of the Muon advantage on two MLP tasks, so earlier reports of large Muon gains on small networks should be read with the tuning budget of both optimizers in mind. The Wav-KAN penalty did not depend on the protocol.

**Conclusion.** For small regression networks, do not expect Muon to help a Wav-KAN; for MLPs it helps on some tasks, by a smaller margin than a lightly tuned baseline suggests.

## 5. Relevance score

Both dates: 2026-12-22. ERS = **2.65** (N 1.5, E 4.0, R 2.5, TRL 3 → T 1.25, A 2.5, C 4.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.5 | Under-tuned AdamW baselines in optimizer comparisons are documented (Fantastic Pretraining Optimizers, arXiv:2509.02046) and Muon beats AdamW on tabular MLPs (arXiv:2604.15297); a replication of our own E000026 with equal tuned hyperparameters and independent draws, on Wav-KAN regression, was not found in searches of 2026-12-22, so novelty is limited to the stricter protocol. |
| E evidence | 4.0 | 6 tasks x 4 arms x 10 seeds with new data or split per seed, 16 independent trials x 3 tuning seeds, Holm and TOST. AdamW better on four Wav-KAN tasks (ratios 1.47-2.55, Holm p < 0.0001, d = 2.9-7.6) and Muon better on two MLP tasks (0.74 and 0.65); the MLP verdict changes on two tasks against v1 (4 of 6 agree). Limited to small networks, noise-free formulas and one tuning budget. |
| R reproducibility | 2.5 | Pinned `uv.lock`, committed code and configs, plan pushed before the first run (commit f9916ac); about 3 h 10 min wall-clock on one consumer GPU with five processes sharing it; not run from a clean clone, not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept on small benchmarks. |
| A applicability | 2.5 | Practical advice for small regression networks: do not use Muon for the Wav-KAN as built; for an MLP expect a smaller Muon gain than a lightly tuned AdamW baseline suggests (26-35% on two of six tasks); small scale limits transfer. |
| C timeliness | 4.0 | Muon and KANs are both active topics; scored 4.0 as for the other Muon experiments. |

Search queries: "Muon optimizer baseline tuning fairness AdamW hyperparameter budget small networks comparison"; "Kolmogorov-Arnold network optimizer comparison Muon wavelet KAN regression AdamW replication".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-22: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000022 | 2.0 | 3.0 | 3.0 | 3 | 1.25 | 3.5 | 3.5 | 2.70 |
| E000023 | 2.5 | 3.0 | 2.5 | 3 | 1.25 | 3.0 | 3.5 | 2.68 |
| E000024 | 1.5 | 3.0 | 3.5 | 3 | 1.25 | 3.5 | 3.5 | 2.65 |
| E000025 | 2.0 | 2.5 | 3.5 | 3 | 1.25 | 3.5 | 3.5 | 2.65 |
| E000026 | 2.5 | 3.5 | 2.5 | 3 | 1.25 | 2.5 | 3.5 | 2.73 |
| **E000026-r2 (this)** | 1.5 | 4.0 | 2.5 | 3 | 1.25 | 2.5 | 4.0 | 2.65 |

- WARN: T: justification text identical to E000026

<!-- END:ers-validation -->

## 6. References
See `experiment.yaml`; same references as E000026.
