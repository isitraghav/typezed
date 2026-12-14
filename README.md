# typezed: keystroke-dynamics verification from a single typed sentence

typezed turns the key-press and key-release timing of typed text into a 256-dimensional identity embedding: two
samples typed by the same person have a high cosine similarity. It is trained for the hardest setting of the
KVC-onGoing benchmark, where each comparison is between **two single sentences** from unseen people.

**Official KVC-onGoing results (constrained track):**

| | Global EER | Mean per-person EER | Rank-1 |
|---|---|---|---|
| Desktop (15,000 people) | **0.95 %** | **0.091 %** | 99.79 % |
| Mobile (5,000 people) | **1.83 %** | **0.32 %** | 98.95 % |

Comparison with published methods, ablations and identification at up to 113k people: [RESULTS.md](RESULTS.md).
Rebuilding every official number: [REPRODUCE.md](REPRODUCE.md).

(The Python package is called `keyembed`.)

## Method in brief

* **Encoder**: ConformerLite, 6 blocks (self-attention with rotary positions plus a convolution module), attentive
  statistics pooling, 256-d L2-normalised output; 3.6M parameters at width 192, 6.3M at width 256.
* **Inputs**: per key, the key code, its keyboard position, four timing intervals (hold, press-press,
  release-press, release-release; signed-log scaled), their deviation from what an average typist does for the
  same key pair, and flags (rollover, modifier held, Backspace). No absolute timestamps.
* **Training**: supervised contrastive loss over batches of 32 people x 8 single sentences each, with a
  hard-negative curriculum that puts similar typists in the same batch.
* **Scoring**: a small ensemble of models; the fused cosine is calibrated with session-quality features (length,
  speed, cohort statistics) by a small MLP fitted on held-out validation users.

## Install

Python 3.10+ and PyTorch 2.2+. Versions used for the paper: [requirements-lock.txt](requirements-lock.txt).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -e ".[dev]"
python -m pytest -q
```

## Pretrained weights

The five models and the two fitted ensemble calibrators behind the official results are attached to the GitHub
release `kvc-v1` as `typezed-kvc-weights-v1.zip` (about 100 MB). Unzip it in the repository root: it creates
`runs/kvc_*` folders, which the scripts read. Licence: CC BY-NC 4.0 ([LICENSE-WEIGHTS](LICENSE-WEIGHTS)); details:
[WEIGHTS.md](WEIGHTS.md).

Embedding your own typing:

```python
from keyembed.infer import TypingEncoder

enc = TypingEncoder.from_run("runs/kvc_desktop_supcon")
# a sample is a list of sentences; a sentence is (js_keycodes, press_ms, release_ms)
a = enc.embed([[sentence1]])
b = enc.embed([[sentence2]])
print(enc.similarity(a, b))   # cosine similarity
```

Scoring the official KVC-onGoing comparisons (needs the KVC data from the organisers, for the test sessions and
the calibration cohort):

```bash
python scripts/prepare_kvc.py --dev <KVC>/desktop/desktop_dev_set.npy --device desktop --out data/processed/kvc_desktop
python scripts/kvc_final.py predict --dir runs/kvc_final_desktop3s \
    --sessions <KVC>/desktop/desktop_test_sessions.npy --comparisons <KVC>/desktop/desktop_comparisons.txt \
    --out submission/desktop_predictions.txt
```

## Repository layout

```
keyembed/            the package: data loading and features, models, losses, training, evaluation, inference
configs/             training configs (YAML, `extends:` a parent config)
  kvc_*.yaml           the submitted models
  ablation_kvc/        the ablations in RESULTS.md
  ft_id/               per-person loss fine-tunes (identification study)
  aalto_*.yaml         the Aalto-split models and baselines (docs/AALTO.md)
scripts/             command-line entry points, grouped in scripts/README.md
reproduce/           one-command rebuilds of the desktop and mobile submissions
splits/aalto_kvc/    our published Aalto split and trials, with a numpy-only scorer
paper/ours/          material behind the paper's tables (ablations, identification, data)
docs/                design notes, public datasets, the earlier Aalto work
tests/               pytest suite
tools/collect.html   a local browser page for recording your own typing (CSV)
```

Data, weights and run outputs are not in git (`data/`, `runs/`); see REPRODUCE.md.

## Data

The KVC-onGoing data is distributed by its organisers after registration and cannot be redistributed here. It is
derived from the Aalto 136M Keystrokes (desktop) and Aalto typing37k (mobile) datasets, which are free for research
and non-commercial use with attribution:

* V. Dhakal, A. M. Feit, P. O. Kristensson, A. Oulasvirta. Observations on Typing from 136 Million Keystrokes. CHI 2018.
* K. Palin, A. M. Feit, S. Kim, P. O. Kristensson, A. Oulasvirta. How do People Type on Mobile Devices? Observations
  from a Study with 37,000 Volunteers. MobileHCI 2019.
* G. Stragapede, R. Vera-Rodriguez, R. Tolosana, A. Morales, et al. KVC-onGoing / Keystroke Verification Challenge
  (IEEE Access 2023; IEEE BigData 2023).

## Licence

Code: PolyForm Noncommercial 1.0.0 ([LICENSE](LICENSE)). Model weights: CC BY-NC 4.0
([LICENSE-WEIGHTS](LICENSE-WEIGHTS)). Both allow research and other non-commercial use; commercial use needs a
separate licence from the author. If you use typezed, please cite it ([CITATION.cff](CITATION.cff)).

## Responsible use

Typing rhythm is a behavioural biometric. It can identify people without their knowledge and also carries
soft-biometric signals (age, gender, motor condition). Use it for authentication, anti-fraud and privacy research
(for example, measuring how much identity leaks through keystroke anonymisers), with the consent of the people
whose typing you record. Treat embeddings as personal data.
