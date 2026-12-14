# Aalto KVC-style split

The users, sentences and impostors behind typezed's test and validation tables
(`runs/kvc_compare.md`, `runs/fewshot_val.md`), in the identifiers of the public
**Aalto 136M Keystrokes** data (Dhakal et al., CHI 2018; desktop;
https://userinterfaces.aalto.fi/136Mkeystrokes/, research and non-commercial use). The
official KVC-onGoing evaluation set is built from the same population but is not public, so
this split is what comparisons in this repository rest on: any model trained on
`train_users.txt` and scored with `score.py` on `trials_test.csv` is directly comparable
with every row of `runs/kvc_compare.md`.

Made by `scripts/export_split.py` (split seed 1234; participants with at least 5 valid
sentences, a valid sentence having at least 10 keystrokes, at least 80% of them with a
press time and a hold time between 0 and 5 s).

## Files

| file | content |
|---|---|
| `train_users.txt` | 151,593 PARTICIPANT_IDs for training (any of their sentences) |
| `val_users.txt` | 2,000 for model selection and score calibration |
| `test_users.txt` | 15,000, scored once per final model |
| `trials_val.csv`, `trials_test.csv` | one row per evaluation user, see below |
| `score.py` | reference scorer (numpy only) |

Columns of `trials_*.csv`:

* `PARTICIPANT_ID`;
* `s0` .. `s14`: the TEST_SECTION_IDs of the user's first 15 valid sentences, in the order
  they were typed;
* `i0` .. `i19`: impostor PARTICIPANT_IDs, all of them users of the same file. `i0`..`i9` have
  the same gender and KVC age group as the user (10-13, 14-17, 18-26, 27-35, 36-44, 45-79), `i10`..`i19`
  differ in both, as in KVC-onGoing (random users top up the rare groups that are too small);
* `j0` .. `j19`: which probe sentence of each impostor is used (see below).

## Protocol (KVC-onGoing rules)

A sample is one sentence. For G = 1, 2, 5, 7, 10 enrolment samples:

* enrolment: sentences `s0`..`s(G-1)` of the user;
* Q = min(10, 15 - G) genuine probes: sentences `sG`..`s(G+Q-1)`;
* 20 impostor probes: for impostor k, that impostor's sentence `s(G + (jk mod Q))`;
* score of a probe: its similarity to each of the G enrolment samples, averaged
  (cosine similarity, or minus the Euclidean distance);
* global EER: one threshold over all users' scores; per-subject EER: one EER per user
  (Q genuine against 20 impostor scores), averaged over users.

```
python splits/aalto_kvc/score.py EMB.npy --split test --metric cosine
```

`EMB.npy` is `[15000, 15, D]`: row u is the user on row u of `trials_test.csv`, sentence k the
one in column `sk`. Check: the official Type2Branch embeddings of
`runs/kvc_compare.md` give 8.25 / 5.95 % (G = 1) ... 4.61 / 1.96 % (G = 10) global / per
subject with `--metric euclidean`, the same numbers as typezed's scorer; typezed's own
embeddings give its rows with `--metric cosine` (checked by `scripts/kvc_audit.py`).

## Device caveat

Many users' key times sit on an 8 ms grid (125 Hz USB polling) or another timer grid, and
KVC's demographic impostors are about random with respect to the device. A model can
therefore gain by recognising the keyboard. `scripts/device_check.py` re-scores the
validation users with impostors on the same timer grid, keyboard type and layout; report
that too when a model is trained without timing augmentation (docs/DESIGN.md, "Person or
device?").
