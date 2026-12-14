# typezed: the Aalto-split work (before the KVC results)

This is the project's earlier README, kept for the work on the public Aalto 136M Keystrokes data that came before
the KVC-onGoing results: baselines, the first ablations, zero-shot tests on other datasets, forgery and liveness
tests, and the tools for recording your own typing. Its data and weights were removed on 13 Dec 2026 (configs, logs
and summaries kept locally); the Aalto data is re-downloadable (`scripts/download_aalto.py`, docs/DATASETS.md).
For the current model and results see the [README](../README.md) and [RESULTS.md](../RESULTS.md).

Turns the keystroke timing of **2-3 typed sentences** into a 256-d, L2-normalised
embedding. Same typist means high cosine similarity. The model is built to
generalise to unseen users, keyboards, browser timer resolutions and datasets.

* **Model**: Conformer-lite (3.6 M parameters) with attentive statistics pooling.
* **Training**: angular prototypical loss (in-batch metric learning), a
  hard-negative curriculum, fine-tuning on long samples, and optional
  masked-timing pre-training. AAM-softmax (ArcFace) is available as an option.
  Two pieces are borrowed from Type2Branch (González et al., TIFS 2025): the
  population-relative ("synthetic") timing features and the nearest-neighbour
  curriculum. The ablations show neither carries the result.
* **Few-shot enrolment (1-2 sentences, KVC rules)**: multi-shot prototypes (each
  sample is matched against 1- and 2-sample enrolment prototypes in the same batch), no
  training augmentation (in-domain data: it only blurs the timing that identifies people)
  and a quality-aware score calibration (`configs/aalto_fewshot.yaml`; docs/DESIGN.md,
  "Few-shot enrolment").
* **Related work and how typezed compares**: [RESULTS.md](../RESULTS.md).
* **Baselines**: TypeNet-style LSTM, Type2Branch-style dual branch (the
  KVC-onGoing winner).
* **Evaluation**: open-set verification (EER, FNMR@FMR, AUC, per-subject EER)
  and rank-1 identification at several gallery sizes.

Why each piece is there (with the papers behind it): [docs/DESIGN.md](DESIGN.md).

## Layout

```
typo/
├── keyembed/                 the library
│   ├── data/
│   │   ├── keyboard.py       key-code normalisation (JS keyCode / ASCII) + physical layout
│   │   ├── store.py          memory-mapped on-disk format (one dir per dataset)
│   │   ├── features.py       per-keystroke timings, population-residual prior, flags
│   │   ├── augment.py        tempo / jitter / timer-quantisation / event-drop
│   │   ├── forgery.py        synthetic-timing forgeries (5 synthesisers) for forgery-aware training
│   │   ├── dataset.py        corpus + user-disjoint splits, PK sampler, datasets, collate
│   │   └── sources/          aalto.py, kvc.py, csv_source.py, synthetic.py,
│   │                         public.py (CMU, neuroQWERTY, KeyRecs, Banerjee, LSIA, liveness zip)
│   ├── models/               conformer_lite.py (main), baselines.py, common.py
│   ├── losses/               angular prototypical, AAM-softmax, batch-hard/all triplet, set-margin
│   ├── eval/                 metrics.py, protocol.py (verification + identification),
│   │                         templates.py (multi-sample templates), digraph_baseline.py
│   ├── train.py              training loop (embed / mtm tasks)
│   └── infer.py              TypingEncoder: load a run, embed raw keystrokes
├── scripts/                  download_aalto (any URL, parallel), prepare_{aalto,kvc,csv,public}, make_synthetic,
│                             train, evaluate, min_reference (how much typing?), cross_dataset (zero-shot on
│                             public datasets), forgery_test + liveness_check (attacks, false rejections),
│                             identify / whois / compare (your recordings), summarize, kvc_predict,
│                             run_queue (the paper's ablation queue), run_ablations (older Aalto ablation queue)
├── configs/                  YAML experiments (extends: base.yaml)
├── tools/collect.html        local browser recorder for your own typing data (CSV export)
├── tests/                    pytest suite (features, losses, metrics, models, end-to-end)
├── docs/DESIGN.md            research rationale, ablation plan, limitations
├── docs/DATASETS.md          public keystroke datasets: links, access, what each one tests
├── paper/ours/               our paper: results, ablations, identification study, related work, table data
├── paper/<id>/               PDFs of published papers we compare against (git-ignored)
├── data/raw/                 downloads          (git-ignored)
├── data/processed/           converted stores   (git-ignored)
├── runs/<name>/              checkpoints, logs, results (git-ignored)
└── tmp/                      ALL temp/cache files: pip/uv, torch, triton, pytest (git-ignored)
```

Every script calls `keyembed.utils.setup_tmp()`. It points `TMP`, `TEMP`,
`TMPDIR`, the torch/inductor/triton caches and the pytest base dir at `./tmp`,
so nothing is written outside this folder.

## Setup (already done here)

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -e ".[dev]" "triton-windows<3.8"   # triton: torch.compile on Windows
```

Run everything with `.venv/Scripts/python.exe` (Windows) from the project root.

## Quick check (synthetic typists, ~2 min)

```bash
python -m pytest -q
python scripts/make_synthetic.py --users 600 --out data/processed/synthetic
python scripts/train.py --config configs/smoke_synthetic.yaml
```

## Real data: Aalto 136M keystrokes (desktop, ~168k people)

```bash
python scripts/download_aalto.py          # 1.5 GB, resumable, parallel ranges
python scripts/prepare_aalto.py           # parses straight from the zip -> data/processed/aalto_desktop
python scripts/train.py --config configs/aalto_conformer.yaml        # stage 2: main training
python scripts/train.py --config configs/aalto_conformer_ft.yaml     # stage 3: large-margin fine-tune
python scripts/evaluate.py --run runs/aalto_conformer_ft --set as_norm=true
```

Optional stage 1 (self-supervised), then start stage 2 from it:

```bash
python scripts/train.py --config configs/aalto_mtm_pretrain.yaml
python scripts/train.py --config configs/aalto_conformer.yaml --set name=aalto_conformer_mtm \
    --set init_from=runs/aalto_mtm_pretrain/best.pt --set init_heads=false
```

Baselines: `configs/aalto_typenet.yaml`, `configs/aalto_type2branch.yaml`.
Ablations and seeds: `python scripts/run_ablations.py` (unattended, restartable queue: seven
ablation arms plus three reference seeds on a 12k-step schedule, two more seeds of the full
model, each followed by the zero-shot evaluation); the table from that work is `runs/_archive/ablation_summary.md`.
The paper's ablations are on KVC: `python scripts/run_queue.py`, results in `paper/ours/ABLATIONS.md`.
Any config value can be overridden: `--set optim.total_steps=20000 --set data.num_workers=12`.

Aalto data is free for research and non-commercial use with attribution:
Dhakal, Feit, Kristensson & Oulasvirta, *Observations on Typing from 136 Million
Keystrokes*, CHI 2018.

## Other datasets and cross-dataset generalisation

[`docs/DATASETS.md`](DATASETS.md) lists every public keystroke dataset
checked, with links, access status and what each one tests.

* **CMU free-vs-transcribed, neuroQWERTY, KeyRecs, Banerjee, LSIA** (free downloads):
  `scripts/prepare_public.py --dataset <name> --root <download>`, then
  `scripts/cross_dataset.py --run runs/<run> --store data/processed/<name> --baseline`.
* **Synthetic-forgery attacks**: `scripts/forgery_test.py --run runs/<run> --subset REVIEW`.
* **KVC** (desktop + mobile; enrol at the challenge to get the data):
  `scripts/prepare_kvc.py --dev .../desktop_dev_set.npy --device desktop --out data/processed/kvc_desktop`.
  For an official score, run `scripts/kvc_predict.py` and upload the result to CodaLab.
  KVC is built from Aalto, so retrain on the KVC dev set first: `configs/kvc_fewshot.yaml`
  lists the four commands (prepare, train, fit the calibration on held-out dev users,
  `kvc_predict.py --qcal`).
* **Anything else** (Buffalo, Clarkson II, GREYC, BB-MAS, your own logs): convert
  it to one row per keystroke (`user,session,keycode,press_ms,release_ms`), then
  run `scripts/prepare_csv.py`.
* **Zero-shot on a dataset never trained on**:
  `scripts/evaluate.py --run runs/<run> --heldout data/processed/<store>`.
* **Train on several datasets with one held out**: see `configs/multi_dataset.yaml`
  (`role: heldout`, `loss.domain_adv_weight`).

## Recording your own data

Open `tools/collect.html` in a browser. It runs entirely locally. Enter a
participant ID, type the sentences shown (Enter moves to the next one), then
click **Download CSV**. After that you can:

```bash
python scripts/compare.py --run runs/aalto_conformer_24k_ft --csv p01.csv --csv p02.csv   # who matches whom
python scripts/prepare_csv.py --csv all_participants.csv --name mine --out data/processed/mine  # a new dataset
python scripts/evaluate.py --run runs/aalto_conformer_24k_ft --heldout data/processed/mine     # zero-shot on it
```

## Using a trained model

```python
from keyembed.infer import TypingEncoder
enc = TypingEncoder.from_run("runs/aalto_conformer_ft")
# a sample = list of sentences; a sentence = (js_keycodes, press_ms, release_ms)
a = enc.embed([[sent1, sent2, sent3]])
b = enc.embed([[sent4, sent5]])
enc.similarity(a, b)      # cosine; threshold chosen from the EER / FMR operating point
```

## Results (Aalto, 15,000 typists never seen in training)

Model: `runs/aalto_conformer_24k`. Conformer-lite with the angular prototypical
loss, 24k steps, about 1h45 on an RTX 4050 Laptop GPU.

### How little typing is enough? (`scripts/min_reference.py`)
A median sentence is 47 keystrokes, about 9.7 s of typing. The enrolment
template is your first E sentences, and the probe is the typing to identify.

EER / rank-1 identification among **all 15,000** users:

| enrol \ probe | 1 sent. (~10 s) | 2 sent. | 3 sent. (~29 s) | 5 sent. | 7 sent. |
|---|---|---|---|---|---|
| **1 sentence** | 3.19% / 29.1% | 1.96% / 44.8% | 1.67% / 51.9% | 1.42% / 57.0% | 1.37% / 58.7% |
| **2 sentences** | 1.84% / 47.4% | 0.77% / 69.2% | 0.58% / 77.4% | 0.47% / 83.0% | 0.46% / 84.1% |
| **3 sentences** | 1.42% / 56.6% | 0.49% / 79.7% | 0.41% / 87.2% | 0.31% / 91.1% | 0.27% / 91.8% |
| **5 sentences** | 1.12% / 65.5% | 0.31% / 87.7% | 0.21% / 93.0% | 0.20% / 95.4% | 0.18% / 95.9% |
| **8 sentences** | 0.87% / 72.3% | 0.20% / 92.4% | 0.15% / 96.0% | 0.14% / 97.4% | 0.13% / 97.4% |

Probe length in keystrokes, with 3 enrolment sentences:

| probe keys (~time) | 10 (2 s) | 20 (4 s) | 30 (6 s) | 50 (10 s) | 75 (15 s) | 100 (21 s) | 150 (31 s) | 200 (41 s) |
|---|---|---|---|---|---|---|---|---|
| EER | 8.95% | 3.55% | 2.03% | 0.99% | 0.59% | 0.46% | 0.37% | 0.33% |
| FNMR @ 1% FMR | 36.8% | 10.8% | 4.2% | 0.98% | 0.36% | 0.25% | 0.20% | 0.17% |
| rank-1 among 1,000 | 25.0% | 52.2% | 69.5% | 86.4% | 93.7% | 95.8% | 97.4% | 98.0% |

Rules of thumb:
* **Verify a claimed identity** at about 1% EER: enrol 3 sentences (~30 s), then
  about 50 keystrokes (~10 s) per check.
* **Pick someone out of 1,000**: about 3 + 3 sentences gives ~99% (see
  `three_sentence` below).
* **Out of 15,000**: about 5 + 3 sentences gives 93%.
* **The enrolment size is the bottleneck.** With 1 enrolment sentence, even 7
  probe sentences reach only 59% rank-1. Collect more reference material first.

### Standard protocols
| protocol | EER | FNMR@1%FMR | FNMR@0.1%FMR | per-subject EER | rank-1 (1k) | rank-1 (15k) |
|---|---|---|---|---|---|---|
| `kvc_like`: 1-sentence probe vs 5 enrolled | 1.30% | 1.78% | 12.6% | 0.48% | 85.9% | 64.1% |
| ↳ KVC-style demographic impostors | 1.41% | 2.08% | 14.5% | 0.54% | 85.9% | 64.1% |
| `three_sentence`: 3-sentence probe vs 2×3 enrolled | **0.25%** | **0.12%** | 0.39% | 0.03% | **98.9%** | **94.3%** |
| ↳ demographic impostors | 0.27% | 0.12% | 0.54% | 0.04% | 98.9% | 94.3% |
| `one_vs_three`: 3 sentences vs 3 enrolled | 0.36% | 0.16% | 1.05% | 0.05% | 96.9% | 87.7% |

Baselines trained the same way: same data, split and test users, 6.1M training
samples each, each with its own paper's loss and single-sentence inputs:

| model (params) | `kvc_like` EER / FNMR@1% / rank-1 (15k) | `three_sentence` EER / rank-1 (15k) | `one_vs_three` EER |
|---|---|---|---|
| **typezed Conformer-lite (3.6M)** | **1.30% / 1.78% / 64.1%** | **0.25% / 94.3%** | **0.36%** |
| TypeNet re-implementation (0.2M; LSTM + triplet) | 3.92% / 19.4% / 16.8% | 2.17% / 27.0% | 3.10% |
| Type2Branch re-implementation (16.4M; set-margin) | 4.88% / 28.3% / 6.9% | 2.34% / 16.6% | 3.11% |

Zero-shot on the seven public test sets, 3 + 3 windows across sessions, EER (lower
is better). For the baselines this is the better of embedding one window at a
time (as they were trained) and three at a time:

| test set (users) | typezed | TypeNet | Type2Branch | classic digraph |
|---|---|---|---|---|
| Banerjee reviews (488) | **0.86%** | 4.88% | 6.11% | 17.0% |
| Banerjee gay-marriage (399) | **0.73%** | 4.67% | 5.29% | 14.5% |
| Banerjee gun-control (399) | **0.66%** | 4.37% | 5.48% | 14.8% |
| KeyRecs (98) | **2.65%** | 6.73% | 7.45% | 18.2% |
| neuroQWERTY (31) | **2.32%** | 9.45% | 6.36% | 11.0% |
| CMU (20) | **2.50%** | 10.5% | 12.0% | 18.4% |
| LSIA (136) | **11.5%** | 15.7% | 16.3% | 20.9% |

* typezed's EER is 2.5-6.6× lower than the best baseline on six of the seven
  test sets, and 1.4× lower on the noisy LSIA logs.
* TypeNet's 3.92% on single sentences is in line with the 6.76% TypeNet scored
  on the KVC leaderboard (which uses harder, demographically matched impostors),
  so that baseline is not crippled.
* **My Type2Branch re-implementation underperforms its published result** (3.33%
  KVC EER for the original). It is rebuilt from the paper's description and not
  tuned, and at an equal sample budget the 16M-parameter model is probably
  under-trained: validation EER was still falling (5.0% → 4.8% over the last
  2,500 steps). Treat it as a lower bound for that architecture. The numbers are
  from the step-15,000 checkpoint (of 15,360; learning rate already ~2e-6): the
  run hung in its last curriculum refresh after a low-memory process kill.
  Files: `runs/aalto_type2branch/eval_test_*.json`, `cross_dataset_chunk*.json`.
  The official code (github.com/lsia/tifs-type2branch, its small configuration; the
  large one does not fit this GPU) trained on our split scores about the same on the
  KVC-style test (G = 5: 5.18 / 3.05% global / per-subject vs 4.94 / 3.77% for the
  re-implementation), so the gap is the configuration, the unpublished "synthetic"
  features and the schedule, not the re-implementation (RESULTS.md, item 2).
  EERLoss's official loss on that same official code and split lowers global EER by 13%
  against Type2Branch's loss (G = 1: 7.18 vs 8.25%; G = 5: 4.51 vs 5.18%), the gain the
  EERLoss paper reports at G = 1 (it reports more at larger G); typezed scores 1.48 and
  0.55% (RESULTS.md, item 4).
  The Transformer of Momeni & BabaAli (arXiv 2310.11640), re-implemented from its paper and
  trained on our split with its schedule, is the strongest baseline: 3.71 / 2.30% at G = 1
  and 2.11 / 1.07% at G = 5 under KVC rules, and 2.20% per-user EER at G = 1 under the
  TypeNet protocol, 29x above its published 0.0756% (RESULTS.md, item 3).

For reference, the KVC-onGoing desktop winner (Type2Branch) reports 3.33% EER,
11.96% FNMR@1%FMR and 0.77% per-subject EER on single ~50-key samples. Our
`kvc_like` + demographic setting mirrors that protocol on Aalto users. It is
**not** the official KVC evaluation set, so use `scripts/kvc_predict.py` +
CodaLab for a citable comparison.

### Few-shot enrolment under KVC rules (`configs/aalto_fewshot.yaml`, `runs/kvc_compare.md`)
One-sentence samples, a probe's score averaged over G enrolment sentences, 20 demographic
impostors per user, 15,000 test users. Global / mean per-subject EER %:

| model | G=1 | G=2 | G=5 | G=10 |
|---|---|---|---|---|
| typezed (24k steps; mean of 2 seeds) | 3.15 / 1.82 | 1.95 / 0.92 | 1.37 / 0.51 | 1.16 / 0.24 |
| few-shot, multi-shot prototypes, 60k steps (mean of 2 seeds) | 2.44 / 1.33 | 1.40 / 0.57 | 0.91 / 0.28 | 0.75 / 0.12 |
| ↳ + pairwise quality calibration | 2.34 / 1.29 | 1.33 / 0.55 | 0.86 / 0.26 | 0.70 / 0.11 |
| few-shot recipe, no augmentation (mean of 2 seeds) | 1.55 / 0.65 | 0.86 / 0.28 | 0.59 / 0.14 | 0.47 / 0.07 |
| ↳ + pairwise quality calibration (`kvc_predict.py --qcal`) | **1.48 / 0.63** | **0.82 / 0.27** | **0.55 / 0.13** | **0.44 / 0.07** |
| *EERLoss (arXiv 2606.24586), official KVC desktop* | *2.74 / 2.05* | *1.79 / 1.43* | *1.37 / 0.92* | *1.15 / 0.92* |

All settings were chosen on validation users (`runs/fewshot_val.md`; experiments and
negative results in docs/DESIGN.md, "Few-shot enrolment"). The EERLoss row is on KVC's own
evaluation users, which ours are not, so it is a close comparison, not a head-to-head one.
The KVC evaluation data is not public; head-to-head comparisons are on our split instead,
which is published in Aalto's own identifiers with a numpy-only scorer
(`splits/aalto_kvc/`): any model trained on its training users can be scored on exactly our
test trials. Published Aalto protocols re-run on our users (TypeNet's, KAformer's) are in
RESULTS.md, "Fair comparison without the KVC-onGoing data"; 95% bootstrap
intervals over users for every head-to-head gap are in `runs/kvc_compare_ci.md` (G = 1:
typezed 1.50 and 1.60% for the two seeds, the next model 3.71%, gap 2.09-2.24 pt).
Without augmentation the model partly recognises the keyboard (key times sit on an 8 ms USB
polling grid for many users): against impostors with the same timer grid, keyboard type and
layout its G = 1 EER rises from 1.49 to 2.10% (validation), but it still beats the model with
augmentation (2.61%), whose EER does not depend on the impostors' device
(`scripts/device_check.py`, `runs/device_check.md`).

### Robustness (fine-tuned run `aalto_conformer_24k_ft`, `three_sentence`)
| condition | EER | rank-1 (15k) |
|---|---|---|
| as trained | 0.24% | 94.4% |
| 16.67 ms browser timer resolution | 0.28% | 92.8% |
| keyboard: full / laptop / on-screen / small | 0.23% / 0.26% / 0.16% / 0.06% | |
| fingers used: 1-2 / 3-4 / 5-6 / 7-8 / 9-10 | 0.36% / 0.26% / 0.21% / 0.23% / 0.21% | |
| AS-norm score normalisation | 0.24% (no gain) | |

### Zero-shot on other datasets (`scripts/cross_dataset.py`)
The model was trained on Aalto only and tested unchanged on **seven** public test
sets from five sources (links, access and conversion notes are in
[`docs/DATASETS.md`](DATASETS.md)). Recordings are cut into 50-keystroke
windows, about one Aalto sentence. The template is E windows from the first
session(s). The probes are P windows from **later sessions**: the next day for
CMU, a later clinic visit for neuroQWERTY, the second set of passages for KeyRecs,
and later essays or samples for Banerjee and LSIA. All other users are impostors.
The classic baseline is mean hold per key plus mean key-down-key-down per digraph,
compared over shared n-graphs, on the same trials.

EER / rank-1 among all users of that dataset (enrol + probe windows):

| test set (users) | what is new vs. Aalto | 1 + 1 | 3 + 1 | 3 + 3 | 5 + 5 | 10 + 5 | 3 + 3 centred | baseline 3 + 3 |
|---|---|---|---|---|---|---|---|---|
| *Aalto, in-domain (15k)* | | *3.19%* | *1.42%* | *0.41%* | *0.20%* | | | |
| Banerjee reviews (488) | crowd workers composing their own text | 3.87% / 61.7% | 2.05% / 84.0% | 0.86% / 95.3% | 0.47% / 98.5% | 0.35% / 99.0% | 0.82% | 17.0% |
| Banerjee gun-control essays (399) | ″ | 3.13% / 69.1% | 1.80% / 87.2% | 0.63% / 97.3% | 0.40% / 98.9% | 0.32% / 99.0% | 0.55% | 14.9% |
| Banerjee gay-marriage essays (399) | ″ | 3.54% / 70.1% | 1.68% / 87.2% | 0.73% / 97.6% | 0.58% / 98.9% | 0.55% / 99.1% | 0.63% | 14.5% |
| KeyRecs (98) | 20 countries, own keyboards and layouts | 7.76% / 66.9% | 4.47% / 83.7% | 2.65% / 93.9% | 1.53% / 97.1% | 1.53% / 97.7% | 2.45% | 18.2% |
| neuroQWERTY (30) | Spanish, Linux laptop, Parkinson's, 2nd visit | 7.67% / 87.7% | 4.56% / 95.3% | 2.36% / 97.6% | 1.15% / 96.4% | 1.31% / 98.2% | 1.92% | 11.4% |
| CMU LASER-2012 (20) | free composition, lab keyboard, next day | 9.00% / 78.5% | 3.95% / 91.0% | 2.50% / 96.0% | 2.53% / 97.5% | 1.63% / 97.5% | 1.34% | 18.4% |
| LSIA (136) | 100 samples per person, 8 ms timer, logging gaps | 18.8% / 34.7% | 14.7% / 51.5% | 12.0% / 64.4% | 10.8% / 68.5% | 9.78% / 75.2% | 11.1% | 21.8% |

What this shows:
* **It generalises without any data from the new dataset.** At 3 + 3 windows
  (150 keystrokes each, ~30 s), six of the seven test sets land at 0.6-2.7% EER.
  On those six, the classic method gives 11-18% on the same trials. Banerjee (crowd
  workers, like Aalto's volunteers, but writing their own text) is almost as good
  as in-domain (0.6-0.9% vs 0.41%). New languages, keyboards, operating systems and loggers cost about
  6× (2.4-2.7%).
* **Unsupervised mean-centring helps when the domain shifts most.** Subtracting
  the dataset's average embedding uses no labels and helps only a little on
  near-domain data (Banerjee 0.63-0.86% → 0.55-0.82%). It takes CMU from 2.50%
  to 1.34% and neuroQWERTY from 2.36% to 1.92%.
* **Free vs. copied text barely matters.** On CMU, enrolling on transcription and
  probing on free composition the next day gives 2.76% (3 + 3), against 2.50%
  for any next-day session.
* **Parkinson's disease does not break it** (neuroQWERTY, 3 + 3, second visit):
  2.14% EER for patients vs 1.97% for controls.
* **LSIA is the hard case** (12% at 3 + 3; the baseline also fails at 22%). Its
  holds are quantised to 8 ms, 6% of them are zero (missing), and the logs have
  gaps. Template ageing also hurts. If sample numbers are chronological, probes
  from the samples right after enrolment give 8.1% EER, against 14.1% from the
  last samples.
* **Caveats**: galleries are small (20-488 people), so rank-1 here is easier than
  among Aalto's 15k. EER does not depend on gallery size. CMU's 20 users give
  wide error bars (one genuine trial = 0.5 pt). Full grids:
  `runs/aalto_conformer_24k/cross_dataset*.json`.

### Synthetic forgeries (`scripts/forgery_test.py`)
The liveness dataset (González et al. 2022) pairs every human sample with 25
forgeries. Each forgery has the same keys with synthetic timing: 5 synthesis
methods, each fitted with 5 levels of attacker knowledge about the victim. On
Banerjee reviews (351 victims), the template is 3 windows of the victim's first
review. The genuine probe is 3 windows of their second review, and the attacks
are forgeries of that second review. The threshold is set on zero-effort
impostors at 1% FMR. At that threshold every genuine probe is accepted, and the
zero-effort EER is 0.32%.

Share of forgeries accepted (IAPMR, ISO/IEC 30107-3):

| attacker knows | uniform | average | Gaussian | histogram | non-stationary histogram |
|---|---|---|---|---|---|
| only other people's typing | 0.6% | 0.3% | 0.6% | 0.0% | 1.4% |
| 100 of the victim's keystrokes | 0.6% | 0.3% | 0.9% | 1.1% | 1.1% |
| 500 keystrokes | 10.5% | 6.8% | 4.6% | 21.4% | 12.3% |
| 2,500 keystrokes | 44.7% | 28.8% | 32.2% | 61.8% | 35.9% |
| all the victim's past samples | 43.9% | 28.8% | 29.3% | 63.5% | 48.7% |

* **Population-level forgeries are no threat.** An attacker who knows only how
  people type in general, or has 100 of the victim's keystrokes, is no better
  than a random impostor (≤1.4%).
* **An attacker holding a few thousand of the victim's keystrokes often gets
  through.** Histogram synthesis passes 62-64% of the time. Timing alone cannot
  stop an informed attacker who can inject keystrokes. Full table, including
  1-window probes and 10-window templates:
  `runs/aalto_conformer_24k/forgery_REVIEW.json`.

### Forgery-aware training (`configs/aalto_forgery_ft.yaml`)
This is a 4,000-step fine-tune of the main model (about 20 minutes). Every batch
adds 64 forged twins: the same keys and crop as a real sample, with timing
synthesised from the victim's other sentences (100 keys, 500 keys, all of them)
or from another person (`keyembed/data/forgery.py`). The forgeries are generated
only from **Aalto training users**, by my own versions of the same five
synthesiser families. The public forgeries above (other code, other people)
remain an unseen-attack test.
* **Arm A** adds a liveness head: human vs. synthetic, read from the embedding.
* **Arm B** also adds a hard-negative term. Each forgery must look no more like
  its victim than the most similar stranger in the batch does.

Banerjee reviews, 3 + 3 windows, identity threshold at 1% FMR:

| | Aalto EER (3-sent. / 1-sent.) | worst attack, identity only | worst attack, + liveness gate (rejects 5% of genuine) | liveness AUC, human vs. forgery |
|---|---|---|---|---|
| base model | 0.25% / 1.30% | 63.5% | – | – |
| A: + liveness head | 0.23% / 1.29% | 57.5% | 1.7% | 0.974-1.000 |
| B: + liveness head + hard negatives | 0.23% / 1.29% | **43.6%** | **1.4%** | 0.976-1.000 |

* **The liveness head transfers to forgeries it never saw.** It was trained only
  on my synthetic forgeries from Aalto users. Gated, the strongest public
  attacks pass 0-1.7% of the time instead of 43-64%. Identification does not get
  worse on Aalto. On the seven zero-shot test sets (3 + 3 windows) everything
  stays within ±0.4 pt: KeyRecs and neuroQWERTY slightly worse, Banerjee and LSIA
  slightly better (`runs/aalto_forgery_*/cross_dataset.json`).
* **The hard-negative term helps the embedding by itself** (63.5% → 43.6%), but
  only the liveness gate stops informed attacks.
* ⚠ **The gate rejects some real people, unevenly.** Tuned to reject 5% of
  genuine Banerjee probes, it rejects 5-11% of genuine typing on Aalto, CMU,
  Banerjee and KeyRecs, but 22.5% on LSIA and **37% on neuroQWERTY**: 47% of Parkinson's patients vs.
  27% of controls, and more of the slowest typists. A looser gate (logit 0.72)
  rejects 0.3-2.4% of genuine typing everywhere except neuroQWERTY (4.0%; 7.8%
  of patients vs. 0.3% of controls). Informed uniform/average forgeries then pass
  up to 11%, histogram and Gaussian ≤0.6%
  (`runs/aalto_forgery_hn_ft/liveness_check_*.json`, `forgery_REVIEW_bpcer1.json`).
* **Untested**: attackers who model typing as a sequence (a generative model),
  replay real recordings of the victim, or imitate by hand. The synthesisers
  here draw each keystroke independently. That leaves cues (no rhythm, no
  fatigue, no word-level structure) a stronger attacker would not leave.

### Out-of-distribution check (n = 1, anecdotal)
One volunteer recorded 6 sentences with `tools/collect.html` (different
keyboard, browser and year from Aalto). Their 3-sentence probe matched their
3-sentence enrolment at cosine 0.80, against 0.61 for the closest of the 15,000
unseen Aalto users, so they ranked **1 of 15,001** (`scripts/identify.py`).
`scripts/whois.py` also correctly named the typist of an "anonymous" recording,
from 3 new sentences, against 2 enrolled people plus 15,000 distractors.

### Negative results (kept on purpose)
* **AAM-softmax + AdamW did not converge** (val EER 34% after 2.5k steps).
  Details in `runs/failed_aam_adamw/NOTE.md` and `docs/DESIGN.md`.
* **Long-sample fine-tuning**: +0.01 pt on 3-sentence EER, -0.13 pt on
  1-sentence EER. Not worth its cost here. It is not better zero-shot either:
  on 3 + 3 windows across sessions it gets CMU 2.89%, neuroQWERTY 2.36% and KeyRecs
  2.55%, against 2.50%, 2.36% and 2.65% for the base run.
* **The first forgery hard-negative loss never fired.** It compared each forgery
  with the victim's own genuine similarity (~0.7 cosine), far above the accept
  threshold (~0.4), and was inactive from step 300. The fixed version compares
  against the most similar stranger in the batch.
* **Margin warm-up and batch-hard triplets collapse the baselines.** TypeNet with
  batch-hard triplets mapped every input to one point (loss = margin, gradient ~0),
  with or without a margin warm-up. Batch-all triplets, closer to the paper's random
  triplets, train normally.
* **Memory on Windows**: every DataLoader worker costs ~700 MB, and the training
  workers and curriculum-refresh workers coexist. Type2Branch's main process also
  grew to ~10 GB of committed (mostly non-resident) memory. Claude Code's
  low-memory guard stopped the job twice; the second time the surviving process
  hung in the final refresh. Big models: `data.num_workers: 4`,
  `curriculum.embed_workers: 2`, `curriculum.embed_batch: 256`.

* **Few-shot enrolment dead ends** (validation users, `runs/fewshot_val.md`): EERLoss as
  the main loss (G = 1 EER 12.2% vs 3.8%); EERLoss as an auxiliary loss (no gain once
  scores are calibrated); 3-5 samples per user without multi-shot prototypes (G = 1
  worse by 0.1-0.3 pt); Z-, T- and AS-norm and test-time augmentation (no gain or worse);
  a pair-logistic auxiliary loss with one global threshold (raw scores -0.06 pt at G = 1,
  nothing left after calibration); a cross-batch memory of 8,192 past embeddings as extra negatives
  (collapses: validation EER 26%).

### All runs (auto-generated by `scripts/summarize.py --write-readme`)
<!-- RESULTS -->
| run | eval | protocol | users | EER | FNMR@1%FMR | FNMR@0.1%FMR | per-subject EER | rank-1 (1k) | rank-1 (all) |
|---|---|---|---|---|---|---|---|---|---|
| aalto_conformer_24k | train | kvc_like | 15000 | 1.30% | 1.78% | 12.61% | 0.48% | 85.85% | 64.12% |
| aalto_conformer_24k | train | three_sentence | 15000 | 0.25% | 0.12% | 0.39% | 0.03% | 98.93% | 94.31% |
| aalto_conformer_24k | train | one_vs_three | 15000 | 0.36% | 0.16% | 1.05% | 0.05% | 96.92% | 87.67% |
| aalto_conformer_24k | test_demographic | kvc_like | 15000 | 1.41% | 2.08% | 14.52% | 0.54% | 85.86% | 64.12% |
| aalto_conformer_24k | test_demographic | three_sentence | 15000 | 0.27% | 0.12% | 0.54% | 0.04% | 98.93% | 94.31% |
| aalto_conformer_24k_ft | train | kvc_like | 15000 | 1.43% | 2.06% | 13.67% | 0.52% | 85.38% | 63.44% |
| aalto_conformer_24k_ft | train | three_sentence | 15000 | 0.24% | 0.12% | 0.41% | 0.03% | 98.97% | 94.36% |
| aalto_conformer_24k_ft | train | one_vs_three | 15000 | 0.35% | 0.17% | 1.01% | 0.05% | 97.28% | 87.80% |
| aalto_conformer_24k_ft | test_asnorm | kvc_like +AS-norm | 15000 | 1.48% | 2.23% | 14.02% | 0.53% | 85.38% | 63.44% |
| aalto_conformer_24k_ft | test_asnorm | three_sentence +AS-norm | 15000 | 0.24% | 0.12% | 0.42% | 0.02% | 98.97% | 94.36% |
| aalto_conformer_24k_ft | test_by_fingers | three_sentence | 15000 | 0.24% | 0.12% | 0.41% | 0.03% | 98.97% | 94.36% |
| aalto_conformer_24k_ft | test_by_keyboard | three_sentence | 15000 | 0.24% | 0.12% | 0.41% | 0.03% | 98.97% | 94.36% |
| aalto_conformer_24k_ft | test_demographic | kvc_like | 15000 | 1.53% | 2.39% | 15.86% | 0.59% | 85.38% | 63.44% |
| aalto_conformer_24k_ft | test_demographic | three_sentence | 15000 | 0.26% | 0.13% | 0.52% | 0.03% | 98.97% | 94.36% |
| aalto_conformer_24k_ft | test_timer16ms | three_sentence | 15000 | 0.28% | 0.14% | 0.56% | 0.03% | 98.63% | 92.82% |
| aalto_conformer_24k_ft | test_timer16ms | kvc_like | 15000 | 1.72% | 3.07% | 17.74% | 0.72% | 81.89% | 57.46% |
| smoke_synthetic | train | kvc_like | 150 | 3.33% | 12.80% | 31.40% | 1.27% | - | 85.07% |
| smoke_synthetic | train | three_sentence | 150 | 0.60% | 0.00% | 5.78% | 0.07% | - | 98.22% |
<!-- /RESULTS -->

## Responsible use

Typing rhythm is a behavioural biometric. It can identify people without their
knowledge and it also carries soft-biometric signals (age, gender, motor
condition). Use it for authentication, anti-fraud and privacy research (for
example, measuring how much identity leaks through keystroke anonymisers like
kloak). Treat embeddings as personal data.
