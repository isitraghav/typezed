# Ablations for the paper (KVC development data, 2,000 validation users)

14 Dec 2026. Each arm changes one thing from its task's reference and trains 12k steps from scratch, one run each
(seed 0), with the same laptop memory settings (crop 160, activation checkpointing). Scored with
scripts/fewshot_val.py under KVC rules: single-sentence samples, scores averaged over G enrolment sentences,
10 genuine probes and 20 demographic impostors per user; calibrated = quality-aware calibration, cross-fitted over
two halves of the users. Seed-to-seed spread of G = 1 global EER is about 0.04 pt, so differences below about
0.05 are noise. Raw per-run results: runs/abl_*/kvc_val.json; queue log: runs/queue/.

Reference (`abl_d_ref`, configs/ablation_kvc/d_ref.yaml): ConformerLite width 192, SupCon loss with learnable
temperature, one whole sentence per sample, 32 people x 8 sentences per batch, hard-negative curriculum,
population-relative timing features, attentive statistics pooling.

## Desktop

EER %, lower is better. Delta = change in calibrated G = 1 global EER from the reference.

| arm | G = 1 global, raw | G = 1 global, calibrated | delta | G = 1 per-person | G = 5 global | G = 5 per-person |
|---|---|---|---|---|---|---|
| **reference** | 2.535 | **2.235** | - | 1.095 | 0.967 | 0.315 |
| *recipe: loss and sampling* | | | | | | |
| old recipe (AP prototypes, 1-3 sentences, 85 x 3) | 2.760 | 2.467 | +0.23 | 1.310 | 0.990 | 0.275 |
| SupCon loss, old sampling | 2.420 | 2.337 | +0.10 | 1.188 | 1.010 | 0.342 |
| AP loss, new sampling | 2.855 | 2.518 | +0.28 | 1.295 | 1.000 | 0.300 |
| no hard-negative curriculum | 2.840 | 2.552 | **+0.32** | 1.280 | 1.177 | 0.402 |
| *architecture* | | | | | | |
| TypeNet backbone (2-layer LSTM) | 6.470 | 6.160 | **+3.93** | 4.647 | 3.165 | 1.977 |
| no convolution module (Transformer + RoPE) | 2.578 | 2.330 | +0.10 | 1.185 | 1.005 | 0.340 |
| mean + std pooling instead of attentive | 2.580 | 2.262 | +0.03 | 1.203 | 1.000 | 0.302 |
| *input features* | | | | | | |
| no population-relative timing features | 2.560 | 2.240 | +0.01 | 1.105 | 0.995 | 0.310 |
| *tried, not adopted* | | | | | | |
| time-aware rotary positions (2 of 4 heads) | 2.530 | 2.230 | -0.01 | 1.148 | 0.967 | 0.290 |
| multi-scale feature aggregation (MFA) | 2.510 | 2.255 | +0.02 | 1.145 | 0.990 | 0.290 |
| session-relative timing inputs | 2.515 | 2.258 | +0.02 | 1.122 | 0.990 | 0.290 |

## Mobile

Reference `abl_m_ref`: the desktop reference trained on the mobile development set.

| arm | G = 1 global, raw | G = 1 global, calibrated | delta | G = 1 per-person | G = 5 global | G = 5 per-person |
|---|---|---|---|---|---|---|
| **reference** | 2.631 | **2.392** | - | 1.275 | 1.441 | 0.505 |
| old recipe | 2.687 | 2.504 | +0.11 | 1.509 | 1.395 | 0.571 |
| started from the desktop reference's weights | 2.738 | 2.506 | +0.11 | 1.326 | 1.489 | 0.566 |

## What the ablations support

1. **The loss and the sampling work only together.** SupCon with the old sampling recovers less than half of the
   gain (2.467 -> 2.337); the old loss with the new sampling is worse than the old recipe (2.518). SupCon needs many
   single sentences of each person in every batch. Same direction on mobile (2.504 -> 2.392).
2. **The hard-negative curriculum is the largest single component** (+0.32 without it; per-person EER at G = 5
   0.315 -> 0.402).
3. **The backbone matters most**: the TypeNet LSTM with the same recipe is almost 3x worse (6.16).
4. **The convolution module helps** (+0.10 without it).
5. **Neutral on calibrated single pairs**: attentive pooling (+0.03) and the population-relative timing features
   (+0.01). Both help raw scores a little (about 0.03-0.05); do not present them as accuracy contributions.
6. **Not adopted**: time-aware positions, MFA pooling and session-relative inputs are all within noise; desktop
   weights do not transfer to mobile (+0.11).
7. **Multi-sentence enrolment moves differently from single pairs**: the old prototype recipe has the lowest
   per-person EER at G = 5 (0.275 vs 0.315) while being worse at G = 1, consistent with the per-person loss
   results in paper/ours/ID_SCALING.md.

Limits: one seed per arm; 12k-step screens (the submitted models trained 60k steps); width 192 (the submitted
SupCon models are width 256).
