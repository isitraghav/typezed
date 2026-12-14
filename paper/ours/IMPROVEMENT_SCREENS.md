# Improvement screens, 14 Dec 2026: the final mobile system, and what was dropped

Rule for keeping a change: it must beat noise on validation users only (never the test set). The bar: G = 1
calibrated global EER better by >= 0.05 pt (seed spread about 0.04), or a >= 10 % relative EER gain elsewhere
with no G = 1 loss. Validation numbers are on the validation scale (the server is about 0.8x).

## Kept: mobile ensemble, official 2.01 -> 1.83 % (submission 1110514)

The mobile SupCon model (configs/kvc_mobile_supcon.yaml, 60k steps; best checkpoint by training val: step 42.5k;
alone, G = 1 calibrated 2.15) fused with the earlier mobile model (configs/kvc_mobile_fewshot.yaml) by
`scripts/kvc_final.py` (runs/kvc_final_mobile_ens60k: fewshot : SupCon = 0.7 : 0.3, MLP calibrator, chosen on
validation users from the grid 0.7:0.3 / 0.5:0.5 / 0.3:0.7 x logistic / MLP):

| mobile system | G = 1 global EER | per-person EER (G = 5) |
|---|---|---|
| earlier submission: fewshot model, logistic calibration (2.01 official) | 2.216 +- 0.069 | 0.375 +- 0.022 |
| **ensemble (1.83 official)** | **1.961 +- 0.062** | **0.357 +- 0.021** |

Paired bootstrap at the official mobile test size (paper/ours/data/bootstrap_mobile_ens60k.json):
**-0.247 +- 0.027 pt**, i.e. roughly 2.01 -> 1.8 % expected on the server; the server gave 1.83. No new training
method: the desktop SupCon recipe trained on mobile, plus the existing ensemble calibration. With the SupCon model at
half its schedule (step 30k) the same ensemble gave 2.037 (bootstrap -0.170 +- 0.031,
paper/ours/data/bootstrap_mobile_ens.json): finishing the schedule was worth a further 0.08 pt.

## Dropped (within noise or worse; configs and code removed 14 Dec 2026)

6k-step fine-tunes of the desktop SupCon model on top of the per-person AAM loss (arm B of paper/ours/ID_SCALING.md,
G = 1 calibrated 1.330, rank-1 at 40k decoys with 5 sentences 93.0 %):

| change | G = 1 calibrated | rank-1, P = 5, 40k decoys |
|---|---|---|
| EMA of weights (decay 0.999) | 1.300 | 93.2 |
| look-alike batching from the AAM class vectors | 1.335 | 92.9 |
| SupCon additive margin 0.1 | 1.315 | 92.9 |

Mobile:
* annealing the half-trained SupCon model (6k steps, LR 1e-4 -> 1e-5): 2.27 -> 2.18 alone; superseded by training
  it to its full schedule;
* the per-person AAM loss on mobile: G = 1 calibrated 2.18 -> 2.23 (worse), G = 5 1.30 -> 1.21, rank-1 among 2,000
  77.9 -> 79.0; as a third model in the ensemble 1.976 -> 1.953 (noise).

Architecture variants and desktop-to-mobile transfer (12k-step screens): see paper/ours/ABLATIONS.md, "tried, not
adopted".
