# Results

All numbers are EER in % (lower is better) unless stated. How to rebuild every number: [REPRODUCE.md](REPRODUCE.md).

## 1. Official KVC-onGoing results (constrained track)

Scored by the organisers' server on the official evaluation set (desktop: 15,000 people, mobile: 5,000; 2.25M and
0.75M comparisons). Constrained track: trained on the KVC development data only, no other data and no pretrained
typing models.

| | Desktop | Mobile |
|---|---|---|
| System | 3 models (3.6M + 6.3M + 6.3M parameters), weights 1:1:4 | 2 models (3.6M + 6.3M), weights 0.7:0.3 |
| **Global EER** | **0.95** | **1.83** |
| FNMR at 0.1 % FMR | 8.71 | 29.68 |
| FNMR at 1 % FMR | 0.89 | 4.17 |
| FNMR at 10 % FMR | 0.06 | 0.11 |
| AUC | 99.93 | 99.79 |
| **Mean per-person EER** | **0.091** | **0.32** |
| Mean per-person rank-1 | 99.79 | 98.95 |

Fairness (server): desktop STD 0.25, SER 1.008, GARBE 0.133, SIR (age) 1.23 %, SIR (gender) 0.91 %; mobile STD 0.33,
SER 1.013, GARBE 0.140, SIR (age) 1.62 %, SIR (gender) 1.53 %. Accuracy by age-gender group: desktop 98.3-99.1 %,
mobile 97.5-98.8 %.

## 2. Comparison with published methods

### KVC-onGoing, as reported in each paper

| Method | Desktop global | Desktop per-person | Mobile global | Mobile per-person |
|---|---|---|---|---|
| Type2Branch (Gonzalez et al., IEEE TIFS 2025) | 3.33 * | 0.77 * | - | 1.03 * |
| EERLoss (Gonzalez et al., 2026) | 2.74 (1.37 *) | 2.05 (0.92 *) | - | - |
| VeriKVC | - | 1.32 | - | 1.35 |
| MSTE (Gaffarov et al., CRiSIS 2026) | 1.18 | - | 2.32 | - |
| **Ours** | **0.95** | **0.091** | **1.83** | **0.32** |

\* With 5 enrolment sentences averaged, an easier setting than single pairs. Our global EER is the official server
score, which pools single comparisons. "-" = not reported.

### Aalto 136M Keystrokes, under each paper's own protocol

Our model trained on our Aalto training users and evaluated on our unseen Aalto test users (split published in
`splits/aalto_kvc/`). Published rows use the papers' own users.

TypeNet protocol (Acien et al. 2021; 1,000 users, 50-keystroke samples), per-user / global EER:

| Method | G = 1 | G = 5 | G = 10 |
|---|---|---|---|
| TypeNet (IEEE TBIOM 2021) | 5.4 / - | 2.2 / - | 1.6 / - |
| Transformer (Momeni & BabaAli, Soft Computing 2025) | 0.076 / 0.46 | 0.021 / 0.18 | 0.016 / 0.13 |
| Ours | 0.58 / 1.76 | 0.11 / 0.64 | 0.06 / 0.47 |

We do not claim the best result under this protocol. Our re-implementation of the Momeni & BabaAli Transformer,
trained and tested on our split, gives 2.20 / 3.96 at G = 1, 29x its published number; `scripts/momeni_gap.py`
tests the explanations we could check.

KAformer protocol (Wang et al., Complex & Intelligent Systems 2026; 100 users, 50-key windows, 10 reference
windows): KAformer 0.56 (per-user classifiers); ours 0.08 (mean of 2 runs, no per-user training).

## 3. Ablations (KVC validation users)

One change at a time from the reference, 12k-step training runs, single-pair EER after calibration. Seed-to-seed
spread is about 0.04, so differences below 0.05 are noise. Full tables: [paper/ours/ABLATIONS.md](paper/ours/ABLATIONS.md).

| Desktop: change | EER | vs reference |
|---|---|---|
| reference (Conformer, SupCon, 32 people x 8 single sentences, hard-negative curriculum) | 2.24 | - |
| Conformer -> TypeNet LSTM | 6.16 | +3.93 |
| no hard-negative curriculum | 2.55 | +0.32 |
| old loss (prototypical) with the new sampling | 2.52 | +0.28 |
| old recipe (old loss and old sampling) | 2.47 | +0.23 |
| SupCon with the old sampling | 2.34 | +0.10 |
| no convolution module | 2.33 | +0.10 |
| mean + std pooling instead of attentive | 2.26 | +0.03 |
| no population-relative timing features | 2.24 | +0.01 |

## 4. Identification (1:N, desktop)

Rank-1 accuracy when the right person must be found among N enrolled people (unseen people plus held-out training
people as decoys, up to 113k). With 5 probe sentences: 99.1 % at 2k, 97.3 % at 10k, 90.8 % at 50k, 85.1 % at
113k; the right person is in the top 10 for 99.0 % of probes at 113k. Details and error analysis:
[paper/ours/ID_SCALING.md](paper/ours/ID_SCALING.md).

## 5. Protocol notes

* Validation: 2,000 development users held out from training (split seed 1234). Every choice (checkpoints,
  ensemble weights, calibrators) was made on them; the test sessions were only scored by the server.
* No absolute timestamps are used: each comparison is scored from its own two sessions.
* Test-set noise: a paired bootstrap at the official test size (`scripts/kvc_bootstrap.py`) gives a standard
  deviation of about 0.02 pt (desktop) and 0.06 pt (mobile) for one system's global EER.
