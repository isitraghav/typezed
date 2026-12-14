# Identification at 10k–1M people: what limits it and what is certain to help

13 Dec 2026. CPU only, from rank-1 numbers already measured. No new training or inference.

## Measured rank-1 accuracy (unseen people; the true person's template is among N)

| model, protocol | N = 100 | N = 1,000 | N = all | source |
|---|---|---|---|---|
| Aalto old model, 1-sentence probe, template from 5 single sentences | 95.4 | 85.9 | **64.1** (15,000) | runs/_archive/aalto_conformer_24k |
| same model, 3-sentence probe, enrolment 2 × 3 sentences | 99.7 | 98.9 | **94.3** (15,000) | same |
| same model, 3-sentence probe, enrolment 1 × 3 sentences | 99.5 | 96.9 | 87.7 (15,000) | same |
| KVC desktop SupCon, 1-sentence probe, template from 5 sentences | 98.8 | 95.6 | 93.5 (2,000) | runs/kvc_desktop_supcon training log, step 60k |
| KVC mobile SupCon (step 32.5k), same protocol | 96.5 | 82.8 | 76.6 (1,961) | runs/kvc_mobile_supcon training log |

## Model of the tail

Rank-1 = P(genuine score > best of N − 1 impostor scores). The genuine score is modelled as normal
(centre μ, spread σ) in units of the impostor spread. Two impostor tails were fitted to each curve:
Gaussian, and heavy-tailed (Student-t, 5 degrees of freedom).

* **The Gaussian tail fits every measured curve to within 0.7 points**, including the three Aalto
  curves at 15,000 people. The heavy tail misses by up to 28 points (66.0 fitted vs 94.3
  measured). So up to 15k people, the impostor tail behaves like a Gaussian. There is no sign
  that hubs or look-alikes dominate.
* With a Gaussian tail, each 10× increase in N costs only about **+0.47** of separation. That's
  the logarithmic growth of the maximum of N Gaussians.

Fitted separations:

| setting | μ (genuine centre) | σ (genuine spread) |
|---|---|---|
| Aalto old model, 1 sentence | 4.30 | 0.94 |
| Aalto old model, 3-sentence probe, 6 enrolment sentences | 5.40 | 0.86 |
| KVC desktop SupCon, 1 sentence | 5.04 | 1.00 |

Separation needed for 99 % rank-1:

| N | needed (σ = 0.86) | needed (σ = 1.00) |
|---|---|---|
| 10k | 6.0 | 6.3 |
| 100k | 6.5 | 6.8 |
| 1M | 7.0 | 7.3 |

Predicted rank-1 (Gaussian extrapolation):

| setting | 10k | 100k | 1M |
|---|---|---|---|
| Aalto 1-sentence | 67 | 47 | 28 |
| Aalto 3-sentence (2 × 3 enrolment) | 95 | 87 | 74 |
| KVC desktop SupCon 1-sentence | 87 | 74 | 57 |
| KVC mobile SupCon 1-sentence | 56 | 27 | 9 |

The Aalto extrapolation reaches 7× beyond the measured 15k. The KVC extrapolations reach 50×
beyond 2k, so they are less reliable.

## What is certain, and why

1. **More keystrokes per decision.** This is measured: on 15,000 unseen people, going from a
   1-sentence to a 3-sentence probe (with a 6-sentence enrolment) took rank-1 from 64.1 % to
   94.3 %, a separation gain of +1.10. The one large model change we have (old recipe →
   SupCon) gained about +0.74, and that comparison is across datasets. Theory (Chernoff–Stein)
   says the evidence needed grows only with log N, and the fits confirm it (+0.47 per 10×).
   Measured scaling: separation ∝ (sentences)^0.21. From SupCon's 5.04 that means about
   3–4 probe sentences for 99 % at 100k, and 5–6 for 1M (extrapolated). No training needed.
2. **Sequential decisions.** Score after each sentence and stop once the posterior over the
   gallery passes the target. Wald's SPRT and its M-ary form (MSPRT) are optimal: no
   fixed-length rule reaches the same error with fewer sentences on average. Easy probes stop
   after one sentence, hard ones get more. No training needed; it requires calibrated scores,
   which the calibrator already provides.

## What this rules out (for identification range)

* Getting 1-sentence identification to 99 % at 100k needs separation 5.04 → 6.8, i.e. +1.8:
  more than two improvements the size of the whole SupCon recipe change. Training tweaks
  (loss, pooling, features) are not a realistic way to buy range. They are still the way to
  improve the single-pair KVC leaderboard, which is a different goal.
* Tail fixes (CSLS, whitening, look-alike mining) were motivated by a heavy tail. The 15k data
  shows no heavy tail, so they are low priority for range unless the measurement beyond 15k
  finds one.

## Measured (13 Dec 2026, later the same evening): the predictions failed

`scripts/id_scaling.py` (results: `paper/ours/data/id_scaling_desktop.json`): KVC desktop SupCon, 5-sentence
templates, 2,000 unseen people plus 113,120 training people as decoys.

Training-people decoys behave like unseen people where both exist: rank-1 98.8 / 95.0 / 92.7 %
vs 98.8 / 94.7 / 92.8 % at N = 100 / 1k / 2k. So the curve up to 113k can be trusted.

| probe | 2k | 10k | 50k | 100k | 113k | rank-10 at 113k |
|---|---|---|---|---|---|---|
| 1 sentence | 92.7 | 83.9 | 69.5 | **62.1** (predicted 74) | 60.7 | 88.0 |
| 5 sentences (mean of 5 single-sentence embeddings) | 99.1 | 97.3 | 90.8 | **86.1** (predicted ≥ 97) | 85.1 | **99.0** |

* The tail is heavier at scale than the 2k points suggested; the Gaussian extrapolation was too
  optimistic. More evidence is still by far the largest lever (60.7 → 85.1 % at 113k), but it
  is not enough on its own.
* **Errors are near-misses:** with 5 sentences the right person is in the top 10 for 99.0 % of
  probes at 113k. The open problem is choosing among about 10 candidates, not searching 113k.

### No-training fixes, tested on the CPU (`scripts/id_fixes.py`)

Transforms were fitted on one half of the training people and evaluated with the other half as
decoys. At 56k people, P = 5, rank-1: cosine 90.0, centred 88.6, ZCA 86.8, WCCN 88.3, cosine +
CSLS 84.5. **Every geometry or hubness fix lowers rank-1** at every size and probe length. The
SupCon space is already well-conditioned; ruled out.

### Open-set (is this person enrolled at all?)

At FPIR 1 % the miss rate (FNIR) is 97.7 % at 113k, even with 5 sentences. The best stranger's
raw score is above most genuine scores. Deciding on the gap between the top-1 and top-2 scores
(a ratio test) helps (P = 5: 86.6 → 64.4 % at 10k, 97.7 → 89.2 % at 113k) but does not solve it.
The arithmetic: FPIR 1 % over 113k decoys needs a per-comparison false-match rate of about
1e-7, far beyond what 5 sentences of typing give.

### What this leaves

1. More evidence: confirmed by measurement; the largest lever.
2. A second stage among the top 10 candidates, which hold the right person 99 % of the time:
   more typing scored only against those 10, an ensemble of the already-trained models, or a
   trained pairwise re-scorer.
3. Open-set at 100k from typing alone is not realistic. Use typing as a shortlist plus a second
   factor, or restrict the gallery with context.

### Ensemble and sequential probes (`scripts/id_ensemble.py`, `paper/ours/data/id_ensemble_desktop.json`)

Rank-1 % at 113k people:

| scorer | 1 sentence | 5 sentences |
|---|---|---|
| SupCon alone | 60.7 | 85.1 |
| fewshot alone (old recipe) | 59.2 | 86.3 |
| w256 alone (old recipe) | 59.8 | 86.5 |
| ensemble 1:1:4 (weights fixed from verification) | 62.9 | 86.7 |
| ensemble 1:1:1 | 62.9 | 86.9 |

* The ensemble adds about +2 points: real, but small.
* SupCon wins with 1-sentence probes; the old prototype-based recipe wins with 5-sentence probes.
  This matches the KVC finding that SupCon's gain is at single pairs.
* **Sequential (stop when the top-1 vs top-2 gap ≥ τ), ensemble:** 86.4 % with 3.2 sentences on
  average, against 86.7 % with all 5; 84.8 % with 2.4. That is 36 % less typing for −0.3 points.
  It saves typing but doesn't raise the ceiling.

### What the remaining errors are (cached embeddings, SupCon)

* **Systematic:** of the 1,079 people misidentified on at least 2 single sentences, in 31 % the
  same stranger wins at least twice. Among 113k random strangers that would be about 0 %.
* With 5-sentence probes, the wrong match is the person's template-level nearest stranger in
  58 % of errors.
* **Demographic doubles:** the wrong match has the same gender in 88 % of errors (49 % for a
  random stranger) and the same age band in 82 % (33 %).
* **Restricting the gallery to the same gender and age band** (about 19k people left): 1
  sentence 60.7 → 71.5 %, 5 sentences 85.1 → 87.4 %. That's small at 5 sentences, because the
  culprits are already in the same group. A random 19k gallery would give about 94.7 %, so the
  filter removes only the easy decoys.
* The nearest stranger's template is close: median cosine 0.752, against a median 0.795 for a
  person's own 5-sentence probe.

**Conclusion.** The ceiling comes from person-level look-alikes inside demographic groups. They
can't be fixed by more search tricks: linear re-projections (WCCN/LDA/ZCA) all lost, so the
existing embedding can't separate them linearly. The fix has to come from the encoder's
training, with a loss that acts on persons rather than samples (class prototypes over all
training people, or mining each person's doubles). The old prototype recipe beating SupCon at 5
sentences supports that direction.

## Experiment: a per-person loss removes part of the ceiling (13 Dec 2026, 10:01–11:09 PM)

Two fine-tunes of the submitted desktop SupCon model, 6k steps each, identical except for one thing
(configs/ft_id/). 40k training people are held out of both fine-tunes and used as decoys.

* **A (control):** SupCon only.
* **B:** SupCon + AAM class loss over the 73,120 fine-tune people. Class vectors start at each
  person's centroid; SGD for the class matrix; margin 0.2, scale 30, warm-up 500 steps.

Training-time validation (2,000 unseen people; EER with 5-sentence enrolment):

| model | EER | per-person EER | rank-1 @ 100 / 1k / 2k |
|---|---|---|---|
| original | 0.787 | 0.163 | 98.8 / 95.6 / 93.5 |
| A control | 0.797 | 0.165 | 98.7 / 95.4 / 93.2 |
| **B + per-person loss** | **0.502** | **0.102** | **99.2 / 96.3 / 94.2** |

The control doesn't move, so the gain is caused by the per-person loss, not by the extra training:
−36 % EER and −37 % per-person EER.

Identification against the 40k held-out decoys (rank-1 %, original → B):

| probe | 2k | 10k | 20k | 40k |
|---|---|---|---|---|
| 1 sentence | 92.6 → 93.7 | 83.9 → 85.2 | 78.5 → 80.0 | 71.8 → 73.1 |
| 5 sentences | 99.0 → 99.6 | 96.9 → 97.7 | 95.1 → 95.8 | 91.9 → 93.0 |

B is better at every gallery size and probe length (+0.1 to +1.5 points).

Arm A on the same decoy test (14 Dec): P5 at 40k 91.85 % (original 91.9, B 93.0). The control does not move.

### KVC scoring on the validation users (scripts/fewshot_val.py; global EER %, raw / calibrated qcal)

| model | G = 1 | G = 2 | G = 5 | G = 10 |
|---|---|---|---|---|
| A control | 1.53 / 1.33 | 1.03 / 0.88 | 0.84 / 0.72 | 0.73 / 0.59 |
| **B + per-person loss** | **1.38** / 1.33 | **0.77 / 0.79** | **0.56 / 0.56** | **0.47 / 0.44** |

* Single pairs (G = 1, the KVC leaderboard metric): B is better on raw scores (−0.15) but equal after
  calibration. The calibrator already fixed what the AAM loss fixes at G = 1.
* With 2 or more enrolment sentences, B is clearly better (calibrated G = 5: 0.72 → 0.56, −22 %).
* The final leaderboard pipeline (scripts/kvc_final.py, ensemble + MLP calibration) with B in place of
  SupCon: G = 1 1.175 % against 1.17 % (run removed 14 Dec 2026). **No change on the leaderboard
  metric**; keep the submitted pipeline.

### Identification ensemble with B (40k held-out decoys; runs/ft_id/id_ensemble_B.json)

| scorer | P1 10k | P1 40k | P5 10k | P5 40k |
|---|---|---|---|---|
| SupCon alone | 83.9 | 71.8 | 96.9 | 91.9 |
| old ensemble 1:1:4 | 85.5 | 73.8 | 97.8 | 92.8 |
| B alone | 85.2 | 73.1 | 97.7 | 93.0 |
| **fewshot : w256 : B = 1:1:4** | **86.1** | **74.5** | 97.8 | 93.3 |
| fewshot : w256 : B = 1:1:1 | 85.7 | 74.4 | **97.9** | **93.5** |

Sequential with the B ensemble (40k): 92.4 % with 2.18 sentences on average, 93.2 % with 2.94, against 93.3 % with 5.

## Original plan for the measurement (kept for the record)

`scripts/id_scaling.py`: KVC desktop SupCon, 1- and 5-sentence probes, 2,000 unseen people plus
up to 113k training people as decoys. It tests two **predictions stated before measuring**:
* the 1-sentence curve follows the Gaussian fit (about 87 / 74 % at 10k / 100k);
* 5-sentence probes stay at or above 97 % at 100k.

If the 1-sentence curve falls clearly below the fit beyond 15k, the tail is heavy there, and
the tail fixes come back into play.
