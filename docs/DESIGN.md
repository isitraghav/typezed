# Design notes: why the model looks the way it does

Goal (typezed): a **small** encoder that maps the keystroke timing of **2-3 typed sentences**
(~100-250 keystrokes) to an embedding that separates people and keeps working on
unseen users, keyboards, browsers and datasets.

## Evidence that shaped the design

| Finding | Source | Consequence here |
|---|---|---|
| Loss choice matters more than architecture: triplet instead of set-margin loss made EER **+132 %** worse; removing a whole branch cost 6-20 %. Same conclusion in a separate transformer study. | Type2Branch ablations (arXiv 2405.01088); Momeni & BabaAli (arXiv 2310.11640) | Loss is the main experimental axis: angular prototypical (default), AAM-softmax, triplet, set-margin |
| Metric learning matches classification losses in speaker verification: angular prototypical (AP) needs no class matrix. | Chung et al., *In defence of metric learning for speaker recognition*, Interspeech 2020 | AP is the default; it learns from pairs even with only 15 sentences per user |
| KVC-onGoing desktop leaderboard: 1. bi-GRU + 1D-conv + attention (3.33 % EER), 2. CNN + ArcFace (4.03 %), TypeNet LSTM 6.76 %. Pure transformers placed lower on desktop. | KVC-onGoing (arXiv 2412.20530) | Hybrid local-conv + global-context encoder (Conformer-lite) |
| More training users keeps helping: 1k -> 25k subjects took EER from 6.51 % to 4.07 %. | Type2Branch | Use all ~115k Aalto users with a classifier loss that scales (AAM) |
| Cross-dataset gap is large: 0.77 % in-domain vs 9.10 % on Clarkson II; mobile <-> desktop transfer poorly. | Type2Branch | Multi-store training, held-out-dataset evaluation, domain-adversarial head, device-specific heads/conditioning |
| Population-relative ("synthetic") timing features help (+5.6 %). | Type2Branch | `TimingPrior` residual features |
| Speaker verification solved the same "short sample -> identity vector, open set, domain shift" problem: attentive statistics pooling, AAM-softmax, large-margin fine-tuning on longer crops, cohort score normalisation. | ECAPA-TDNN, CAM++, 3D-Speaker | All four are implemented |

## Pipeline

```
raw events (key code, press ms, release ms) per sentence
  -> key-code normalisation (JS keyCode space; ASCII auto-detected)          data/keyboard.py
  -> augmentation: event drop, tempo x0.85-1.18, +-4 ms jitter,
     timer quantisation (1 / 2 / 8.33 / 16.67 ms)                           data/augment.py
  -> per-keystroke features                                                   data/features.py
       slog timings: hold, press-press, release-press, release-release
       residuals vs population bigram prior (r_ht, r_pp, r_rp)
       flags: segment start, rollover, modifier held, backspace
  -> token = MLP[key embedding (32) | physical x,y,hand,known | features]    models/common.py
  -> 6 x Conformer-lite block (d=192, 4 heads, RoPE, depthwise conv k=7)    models/conformer_lite.py
  -> attentive statistics pooling (mean+std, context aware)
  -> BN -> Linear -> BN -> 256-d embedding (cosine scoring)
```

3.61 M parameters in the encoder. The loss adds only 2 (scale and bias).
Training runs at ~1,300 samples/s on an RTX 4050 Laptop GPU (6 GB) with
`torch.compile` and bf16.

### Generalisation measures
* **Content invariance**: residual timings, 10 % key-id dropout (the key's physical
  position is dropped with it), random crops that start mid-sentence.
* **Device / browser invariance**: tempo, jitter and quantisation augmentations;
  keyboard geometry instead of only key identity; optional gradient-reversal
  domain head (`loss.domain_adv_weight`) when training on several stores.
* **Hard negatives** (adapted from Type2Branch's curriculum of nearest subjects): every epoch, nearest-neighbour user groups are computed
  (from embedding centroids, or from class centres when AAM is the main loss),
  and half of each batch is filled with them.
* **Length robustness**: samples of 1-3 sentences and 32-160 keystrokes in stage 2;
  stage 3 fine-tunes on 2-3 sentences / 96-256 keystrokes.

## Training stages
1. *(optional)* `configs/aalto_mtm_pretrain.yaml`: masked timing modelling. Spans
   of 2-5 keystrokes have their features hidden and their timings regressed. The
   following keystroke's latencies are hidden too: `pp - rp` of keystroke i+1
   equals the hold time of keystroke i, so leaving them visible would leak it.
2. `configs/aalto_conformer.yaml`: angular prototypical loss over P=128 users x K=2
   samples per batch (learnable scale and bias), plus a hard-negative curriculum.
   From epoch 3 on, every epoch embeds one sentence of each of the 151k training
   users and fills half of each batch with groups of nearest neighbours (~75 s
   per refresh).
3. `configs/aalto_conformer_ft.yaml`: fine-tune on 2-3-sentence samples (96-256
   keys) at low learning rate with a harder curriculum.

### Negative result: AAM-softmax with AdamW (`runs/failed_aam_adamw/`)
The initial default was sub-center AAM-softmax over all 151,593 training users.
It did not converge: training accuracy stayed at 0, the loss rose from 12.3 to
14.8 as the margin warmed up, and validation EER was 33.8 % after 2,500 steps.
There are two causes. (a) Each user has only ~15 sentences, so every class is
seen ~4 times per epoch, which is too few to learn a proxy. (b) AdamW normalises
each parameter's update, so all 151k class vectors move by ~lr every step even
when their gradient is ~0, which buries the signal. Angular prototypical, with
the same model, data and schedule, reached 3.5 % validation EER after the same
2,500 steps. AAM is still available; use it with `optim.head_optimizer: sgd`,
or as an auxiliary loss.

## Evaluation (`keyembed/eval/protocol.py`)
Unseen users only. Enrolment = the user's first sessions, probes = the next ones.
* `kvc_like`: 5 enrolment sentences, 10 single-sentence probes (mirrors KVC).
* `three_sentence`: 2 enrolment samples x 3 sentences, 3 probes x 3 sentences.
* `one_vs_three`: 1 enrolment sample of 3 sentences, 4 probes of 3 sentences.

Reported: global EER, FNMR at FMR 0.1 / 1 / 10 %, AUC, mean per-subject EER, and
closed-set rank-1 identification at several gallery sizes. Optional AS-norm.
Numbers on our Aalto split are *comparable in spirit* to KVC (same source data,
similar protocol, random rather than demographic-matched impostors). Official KVC
numbers require their evaluation set and CodaLab (`scripts/kvc_predict.py`).

## Baselines
* `configs/aalto_typenet.yaml`: TypeNet-style LSTM + batch-hard triplet.
* `configs/aalto_type2branch.yaml`: Type2Branch-style dual branch + set-margin
  loss with radius penalty. Re-implemented from the paper's description, so
  approximate.

## Ablations worth running (each is one `--set`)
`scripts/run_ablations.py` runs the first group below (residuals, curriculum,
augmentation, 1-sentence samples, set-margin loss, TypeNet backbone with our recipe,
small model) on `configs/ablation.yaml` (12k steps), with three reference seeds;
the table is `runs/_archive/ablation_summary.md` (the paper's ablations moved to KVC: `paper/ours/ABLATIONS.md`). AAM is left out: it did not converge
with AdamW (`runs/failed_aam_adamw`), and an SGD-head run is a tuning project of its own.

| Question | Override |
|---|---|
| Do residual timings help? | `model.use_residuals=false` |
| AP vs triplet vs AAM (SGD head) on the same backbone | `loss.type=triplet_hard` / `loss.type=aam optim.head_optimizer=sgd` |
| AP + auxiliary AAM | `loss.aux={type: aam} loss.aux_weight=0.2 optim.head_optimizer=sgd` |
| Curriculum on/off | `curriculum.hard_frac=0` |
| Augmentations on/off | `data.augment.enabled=false` |
| Does MTM pre-training help? | stage 1 then `--set init_from=runs/aalto_mtm_pretrain/best.pt --set init_heads=false` |
| Model size | `model.d_model=128 model.n_layers=4` (~1.5 M) vs `d_model=256` |
| Robustness to coarse timers | `scripts/evaluate.py --set quantize_ms=16.67` |
| Which user groups are hardest (keyboard type, layout, fingers, gender) | `scripts/evaluate.py --set group_by=KEYBOARD_TYPE` |
| EERLoss as main / auxiliary loss | `loss.type=eerloss` / `loss.aux={type: eerloss} loss.aux_weight=1.0` |
| Multi-shot prototypes (1- and 2-sample enrolment in one batch) | `data.batch.users_per_batch=85 data.batch.samples_per_user=3 loss.shots=[1,2]` |

## Research goal: least reference material (`scripts/min_reference.py`)
The sweep in the README shows the **enrolment amount is the bottleneck**.
With 1 enrolment sentence, rank-1 among 15k plateaus at ~59% however long the
probe is. With 5 enrolment sentences, a 3-sentence probe already gives 93%.
Ideas for reducing the reference material, roughly in order of expected payoff:
1. **Train for the asymmetry.** Done, see "Few-shot enrolment" below: plain K = 3-5
   samples per user costs G = 1; multi-shot prototypes (1- and 2-sample enrolment
   trained in the same batch) help every G.
2. **Train longer.** Done for the few-shot recipe (60k steps, below).
3. **Better templates from few samples.** Add the other probes in a session to the
   template as they arrive (template adaptation), and pool with quality weights
   instead of a plain mean.
4. **Enrol from free text you already have** (chat, email drafts) instead of
   prompted sentences. This needs a free-text dataset to validate.
5. **Report against keystrokes, not sentences.** The keystroke curve (probe 10-200
   keys) is the cleanest x-axis for a paper.

## Few-shot enrolment (KVC G = 1-2): `configs/aalto_fewshot.yaml`
Goal: lower global EER with 1-2 enrolment sentences under the KVC-onGoing rules, without
losing ground at G ≥ 5, so that the recipe beats EERLoss (arXiv 2606.24586) when it is
retrained on the official KVC desktop data. All choices were made on the 2,000 validation
users (`scripts/fewshot_val.py`, KVC rules, 20 demographic impostors per user; full table
in `runs/fewshot_val.md`); the 15k test users were scored once per final recipe (after
stage 3, and after stage 5 for the recipe without augmentation), never to choose a setting.
Each setting is `configs/ablation.yaml` (12k steps) plus one change, with ≥ 2 seeds
(seed-to-seed sd ≈ 0.04 pt), queued by `scripts/run_fewshot.py`.

**Where the G = 1 error comes from.** Per-subject EER at G = 1 is ~40% lower than global
EER (2.23 vs 3.77%, baseline seed 0), so much of the global error is a threshold problem,
not a ranking problem. Mean impostor scores are near 0 for every enrolment (0.01 whatever
the sentence length; sd over users 0.045), but genuine scores move with the samples: the
per-user genuine mean has sd 0.10, and short sentences score lower (genuine mean 0.58 for
the shortest fifth of enrolment sentences, 17-32 keys, vs 0.68 for the longest, 66-133).
One global threshold then rejects users whose sentences are short or erratic. Centring
each enrolment on its own impostor mean, even with the true impostors (an oracle Z-norm),
leaves global EER at 3.77; the usual cohort normalisations (Z-, T-, AS-norm) make it worse
(3.98-4.06), and test-time augmentation (averaging jittered views) does nothing
(3.81-3.83).

**1. EERLoss** (`loss.type=eerloss`, ported from github.com/BiDAlab/EERLoss; matches the
official loss and gradients, `tests/test_metrics_losses.py`). As the main loss it fails
at this budget (G = 1 12.2% vs 3.8%). Our reading: with 2 samples per user a batch holds
128 genuine pairs against 32k impostor pairs, so the smooth EER threshold rests on a few
genuine pairs, and the area term only pulls pairs on the wrong side of that threshold,
while the AP loss pushes every sample away from all 127 other users. As an
auxiliary loss next to AP (`loss.aux={type: eerloss}`, weight 1 = equal gradient norms)
it helps raw scores at G ≥ 2 a little (-0.06 to -0.17 pt) and not at G = 1 (+0.04), and the
gain is gone once scores are calibrated (+0.37 pt at G = 1, +0.03 to +0.17 at G ≥ 2). Not used.

**2. Asymmetric batches** (`data.batch.samples_per_user` = 3, 4, 5 at the same 255-256
samples per batch). More samples per user help G ≥ 5 slightly (-0.01 to -0.11 pt) but cost
G = 1, more so as K grows (+0.09, +0.12, +0.30 pt for K = 3, 4, 5; 2 seeds each): with
K = 2 the AP loss trains exactly the 1-vs-1 comparison of G = 1, and larger K trades users
(negatives) for a comparison that is not the G = 1 one.

**3. Multi-shot prototypes (`loss.shots=[1, 2]` with K = 3; a small extension of the AP loss of
Chung et al. 2020, whose prototype is always the mean of the other M - 1 samples).** Each sample is
classified, with the AP loss's learned scale and bias, against prototypes built from m
other samples of every user in the batch, for every m in `shots`, and the losses are
averaged: 1-shot is the G = 1 comparison, 2-shot the G = 2 one (a mean of enrolment
embeddings, like the KVC score). The same batch therefore trains both enrolment sizes,
at no extra cost. Against the baseline (K = 2, 2 seeds each): -0.30 pt at G = 1, -0.26 at
G = 2, -0.22 at G = 5, -0.18 at G = 10; against plain K = 3 (the one change): -0.39 pt at
G = 1. This is the stage-1/2 winner.

**4. Quality-aware score calibration (post-hoc, `keyembed/eval/kvc.py`).** Taken from speaker
verification, where quality measure functions in a logistic calibration are standard
(Mandasari et al., IEEE TASLP 2013, for utterance duration; Thienpondt et al., VoxSRC-20,
arXiv 2010.11255); to our knowledge not used for keystroke dynamics before. A
logistic regression per G on the cosine score plus quality measures of the enrolment and
probe samples, and score × quality interactions: log number of keys, the raw embedding
norm, log median press-press interval and cohort hubness (mean of the top-200 cosine
similarities to 10k training sentences). It learns that a modest score from a short or
atypical sentence is stronger evidence than the same score from a long one, i.e. a
quality-dependent threshold. Class-balanced, L2 1e-3, fitted on the validation users
(`runs/<run>/qcal_val.json`; selection numbers are out-of-fold over two halves of the
users). On the 12k- and 24k-step models it cuts global EER by 11-13% at G = 1, 14-17% at
G = 2 and 17-26% at G ≥ 5; on the final 60k-step model by only 4-7% (test, pairwise): the
better embedding leaves less for it to fix. A KVC submission scores single pairs
and the server averages them over G, so `scripts/kvc_predict.py --qcal` applies the G = 1
model to every pair (both role orders, averaged) and submits the log-odds, mapped
affinely to [0, 1]; the server's average is then the average log-odds over the G
enrolment samples, which loses almost nothing against a model per G (`qcal_pair` in the
tables). Submitting probabilities instead would be a mistake: their average over G is
worse than no calibration (60k model seed 0, validation, G = 2: 1.52% vs 1.46% raw vs
1.37% for log-odds).

**Stage 3: full schedule.** k3_ms on the 60k-step schedule of `configs/aalto_conformer.yaml`
(= `configs/aalto_fewshot.yaml`; runs `fs_final60k_s{0,1}`). Validation, mean of 2 seeds,
global EER at G = 1 / 2 / 5 / 10: 2.60 / 1.44 / 0.89 / 0.69% raw (seeds 2.67 and 2.53 at
G = 1) against 3.32 / 2.03 / 1.37 / 1.11% for the current 24k-step model, and 2.46 / 1.36 /
0.83 / 0.64% with the pairwise calibration. The validation EER used for checkpoint
selection fell from 1.27% to 0.85%. To separate the longer schedule from the recipe,
`ref60k` trains the baseline recipe (K = 2, no multi-shot) on the same 60k steps (1 seed):
2.98 / 1.71 / 1.11 / 0.90% raw. Of the -0.72 pt at G = 1, the schedule gives -0.33 and the
recipe -0.39 (G = 2 / 5 / 10: -0.27 / -0.23 / -0.21), so the 12k-step gain of multi-shot
(-0.30) holds, and grows a little, on the full schedule. After the quality calibration the
recipe's share is smaller (-0.16 / -0.10 / -0.09 / -0.10 pt, vs 2.61 / 1.47 / 0.92 / 0.70%
for `ref60k`): both attack the same G = 1 threshold problem, and they add up only in part.

**Test (15k unseen users; `runs/kvc_compare.md`)**, global / per-subject EER %. Each recipe
was scored once on the test users: the stage-3 recipe (mean of 2 seeds, which differ by
≤ 0.04 pt) and, after stage 5, the final recipe without augmentation (mean of 2 seeds, which
differ by ≤ 0.10 pt):

| | G=1 | G=2 | G=5 | G=7 | G=10 |
|---|---|---|---|---|---|
| typezed, 24k steps (before) | 3.15 / 1.82 | 1.95 / 0.92 | 1.37 / 0.51 | 1.25 / 0.39 | 1.16 / 0.24 |
| stage-3 recipe (multi-shot, 60k steps), raw scores | 2.44 / 1.33 | 1.40 / 0.57 | 0.91 / 0.28 | 0.82 / 0.21 | 0.75 / 0.12 |
| stage-3 recipe + pairwise calibration | 2.34 / 1.29 | 1.33 / 0.55 | 0.86 / 0.26 | 0.76 / 0.19 | 0.70 / 0.11 |
| final recipe (+ no augmentation), raw scores | 1.55 / 0.65 | 0.86 / 0.28 | 0.59 / 0.14 | 0.53 / 0.12 | 0.47 / 0.07 |
| **final recipe + pairwise calibration (as submitted to KVC)** | **1.48 / 0.63** | **0.82 / 0.27** | **0.55 / 0.13** | **0.50 / 0.11** | **0.44 / 0.07** |
| *EERLoss, official KVC desktop (published)* | *2.74 / 2.05* | *1.79 / 1.43* | *1.37 / 0.92* | *1.29 / 0.87* | *1.15 / 0.92* |

Our users are not KVC's evaluation users (same Aalto source, same protocol, different
people), so this is a close but not a head-to-head comparison; the official one needs the
recipe retrained on the KVC dev set (below) and a CodaLab submission.

**Stage 4: better features (after the first test run; chosen on validation users).** One
change each against k3_ms (12k steps, 2 seeds), queued as stage 4 in `scripts/run_fewshot.py`:

* *Pair-logistic auxiliary loss* (new, `loss.aux={type: pair_logistic}`): a class-balanced
  logistic loss on every pair of the batch with one learned scale and bias, i.e. one global
  accept threshold for all users, aimed at the gap between global and per-subject EER.
  Raw scores improve a little (-0.06 / -0.00 / -0.05 / -0.08 pt at G = 1 / 2 / 5 / 10), but
  per-subject EER does not move and the gain is gone after the quality calibration
  (+0.02 / +0.05 / -0.02 / -0.02): like EERLoss, it fixes the threshold, which the
  calibration already does, not the features.
* *Cross-batch memory* (XBM, Wang et al. 2020; `loss.memory=8192 loss.memory_start=3000`): the
  last 8,192 embeddings as extra negatives, so each sample meets thousands of users per step,
  not 85. It collapses: once the memory is on, the training loss climbs from 1.1 to 7-8 and
  validation EER is 26% at step 5k (2.4% without), with every score near cosine 0.94. With
  the learning rate still high, the loss falls fastest by moving all current embeddings
  away from the stale ones in the memory, not by separating users. Stopped after seed 0
  (`runs/fs_ms_xbm_s0_failed2_collapsed`).
* *One sentence per training sample* (as KVC scores single sentences): not run, the earlier
  ablation already answered it (`abl_one_sentence`: 1 vs 1 EER +7%, 3 seeds).
* *No training augmentation* (`data.augment.enabled=false`): the large one. Global EER
  -0.87 / -0.53 / -0.32 / -0.30 pt raw and -0.73 / -0.36 / -0.24 / -0.20 pt calibrated at
  G = 1 / 2 / 5 / 10 (seeds within 0.05 pt): 2.68 / 1.65 / 1.12 / 0.89% raw, 2.42 / 1.49 /
  0.96 / 0.73% calibrated, so at G = 1 a 12k-step model is level with the 60k-step recipe
  above. The earlier ablation saw the same in-domain gain (`abl_no_augment`: val EER -25%,
  1 vs 1 -26%) and its cost: cross-dataset (zero-shot) 3+3 EER +11% on the seven public
  datasets. The augmentations (tempo, jitter, timer quantisation, event and key drop) buy
  robustness to other keyboards and timers; KVC desktop is Aalto data, so for the KVC
  recipe they only cost accuracy. On the full schedule (`final60k_noaug` = final60k without
  augmentation) the gap holds and widens: checkpoint-selection EER at
  the same steps 1.43 vs 1.62% at 10k, 0.83 vs 1.12% at 25k, 0.62 vs 0.98% at 40k (final60k
  ends at 0.85%), with no sign of overfitting on the validation users despite a training
  loss of 0.11 (about 0.6 with augmentation); it ends at 0.51% (best checkpoint; seed 1:
  0.53%). Under the KVC rules (validation users, mean of 2 seeds, which differ by 0.08 pt at
  G = 1) global / per-subject EER at G = 1 / 2 / 5 / 10 is 1.65 / 0.72, 0.93 / 0.31,
  0.56 / 0.16, 0.48 / 0.06% raw and 1.57 / 0.88 / 0.54 / 0.46% global with the pairwise
  calibration: -0.94 / -0.51 / -0.32 / -0.21 pt raw and -0.89 / -0.48 / -0.29 / -0.19 pt
  calibrated against final60k, a 36% cut at G = 1. It is now the recipe
  (`configs/aalto_fewshot.yaml`, inherited by `configs/kvc_fewshot.yaml`); test scores in
  the table above.

**Person or device? (`scripts/device_check.py`, `runs/device_check.md`, validation users).** The
augmentations removed above also hide a device fingerprint. Key times sit on a grid for many
users: 8 ms (125 Hz USB keyboard polling; that such timing fingerprints the device is known: Monaco,
"Device fingerprinting with peripheral timestamps", IEEE S&P 2022; Maxion, CMU-CS-20-134, 2020, on
polling artefacts in keystroke data) for 594 of the 2,000 validation users, 16.7 / 16 / 15.6 ms
for 102, 10, 5 or 4 ms for 77, none found for 1,227 (Rayleigh test on all intervals of a user's
15 sentences). A model that sees the grid can tell users apart by their keyboard. So the KVC
protocol is re-scored with impostors drawn from users on the same timer grid with the same
keyboard type and layout (`same_device`) instead of from everyone (`random`). Global EER %:

| G = 1 | random | same device | other grid | same device / random |
|---|---|---|---|---|
| final60k (with augmentation) | 2.48 | 2.61 | 2.39 | 1.05 |
| final60k_noaug | 1.49 | 2.10 | 1.20 | 1.41 |
| k3_ms, 12k (2 seeds) | 3.40 | 3.58 | 3.33 | 1.05 |
| ms_noaug, 12k (2 seeds) | 2.59 | 2.97 | 2.42 | 1.15 |

With augmentation, EER hardly depends on the impostors' device (ratio 1.05-1.15 at every G):
the model cannot see it. Without, it partly identifies the device (ratio 1.4-1.55 at 60k steps,
1.15-1.3 at 12k: the longer it trains, the more it uses the grid). But most of the gain is not
the device: against same-device impostors the model without augmentation is still better,
2.10 vs 2.61% at G = 1 (-20%), 1.21 vs 1.49 at G = 2, 0.80 vs 0.94 at G = 5, 0.70 vs 0.77 at
G = 10, i.e. about half of the G = 1 gain under random impostors. KVC's demographic impostors
behave like random ones here (`kvc` ≈ `random`), so KVC-rules numbers, ours and the published
ones, include whatever device cues a model uses. The strongest baseline, our re-implementation of
the Momeni & BabaAli Transformer (also trained without augmentation), shows no device effect
(same device / random 1.04-1.06 at every G; `runs/device_check_momeni.md`), and against
same-device impostors typezed without augmentation still leads it by far: 2.10 vs 3.84% at
G = 1, 1.21 vs 2.69 at G = 2, 0.80 vs 2.06 at G = 5, 0.70 vs 1.84 at G = 10 (validation). A recipe that keeps only the device-hiding
augmentations (jitter, timer quantisation) and drops the rest is the obvious next experiment.

**Retraining on KVC.** KVC is built from Aalto, so a model trained on our Aalto split may
have seen KVC evaluation users. `configs/kvc_fewshot.yaml` retrains the same recipe from
scratch on the KVC desktop development set (2,000 dev users held out for checkpoint
selection and the calibration), and the file's header lists the four commands from
`prepare_kvc.py` to the CodaLab predictions file.

## Measured on Aalto (15k unseen users), for reference
* Timer resolution 16.67 ms: 3-sentence EER 0.24% -> 0.28%; 1-sentence 1.43% -> 1.72%.
* Keyboard type (full / laptop / on-screen / small): 0.23 / 0.26 / 0.16 / 0.06% EER.
* Fingers used: 1-2 fingers 0.36% vs 9-10 fingers 0.21% EER (hunt-and-peck is hardest).
* KVC-style demographic impostors cost +0.1 pt EER on single sentences.
* AS-norm: no gain. Long-sample fine-tuning: no meaningful gain.

## Known limitations
* Aalto users typed short, transcribed sentences in one sitting, so long-term
  template ageing is not covered. Use Clarkson II for that.
* Zero-shot generalisation is measured on seven public test sets (20-488 people;
  docs/DATASETS.md). Near-domain crowd-worker text (Banerjee) is almost as good as
  in-domain. A new language, keyboard or logger costs ~6x at 3 + 3 windows, and a
  noisy long-term logger (LSIA) ~30x. Clarkson II and Buffalo need a data
  request. Mobile is untested.
* **Synthetic forgeries.** The embedding alone accepts informed forgeries (histogram
  timings from the victim's past samples: 63.5% at 1% FMR). Forgery-aware fine-tuning
  (`configs/aalto_forgery_ft.yaml`) trains on forgeries synthesised from Aalto
  training users. It adds a liveness head and a "below the hardest stranger"
  hard-negative term. The gate blocks the public dataset's forgeries (≤1.7%), and
  identification gets no worse. Costs and gaps:
  (a) unfair rejection: 47% of Parkinson's patients vs 27% of controls at the strict
  gate, 7.8% vs 0.3% at the loose one;
  (b) only per-keystroke i.i.d. synthesisers are tested; sequence-model attacks,
  replay of real recordings and human imitation are not;
  (c) the liveness threshold needs per-population calibration.
  Next: train the gate with augmentations that mimic motor variability (tremor
  jitter, slow tempo), so slow typists stop looking synthetic. Then add a
  sequence-model attacker (e.g. a small autoregressive timing model fitted per
  victim) to both training and test.
* Embeddings also carry soft-biometric and possibly health information. Treat
  them as personal data.
