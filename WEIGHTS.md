# Pretrained weights: typezed KVC-onGoing models (release kvc-v1)

`typezed-kvc-weights-v1.zip`, attached to the GitHub release `kvc-v1`. Unzip it in the repository root.

| folder | model | parameters | trained on | used in |
|---|---|---|---|---|
| `runs/kvc_desktop_fewshot` | ConformerLite, width 192, prototypical loss | 3.6M | KVC desktop development set | desktop ensemble |
| `runs/kvc_desktop_w256` | ConformerLite, width 256, prototypical loss | 6.3M | KVC desktop development set | desktop ensemble |
| `runs/kvc_desktop_supcon` | ConformerLite, width 256, SupCon loss | 6.3M | KVC desktop development set | desktop ensemble |
| `runs/kvc_mobile_fewshot` | ConformerLite, width 192, prototypical loss | 3.6M | KVC mobile development set | mobile ensemble |
| `runs/kvc_mobile_supcon` | ConformerLite, width 256, SupCon loss | 6.3M | KVC mobile development set | mobile ensemble |
| `runs/kvc_final_desktop3s` | ensemble weights 1:1:4 + MLP score calibrator | - | 2,000 held-out validation users | official desktop result (0.95 %) |
| `runs/kvc_final_mobile_ens60k` | ensemble weights 0.7:0.3 + MLP score calibrator | - | 1,961 held-out validation users | official mobile result (1.83 %) |

Each model folder holds `best.pt` (weights, the training config, the step), `prior.npz` (population timing
statistics per key pair, needed for the input features), `config.yaml`, `qcal_val.json` (single-model score
calibration) and its validation results. The checkpoints contain no per-person data: the loss heads are single
scalars.

## Intended use

Research on keystroke-dynamics verification and identification, and non-commercial applications, under CC BY-NC 4.0
([LICENSE-WEIGHTS](LICENSE-WEIGHTS)). The training data (KVC-onGoing, derived from the Aalto 136M Keystrokes and
typing37k datasets) is licensed for research and non-commercial use with attribution; see README, "Data".

## Limits

* Trained on English-language free text typed in a web browser (desktop: physical keyboards; mobile: touch
  keyboards). Other languages, keyboards and input methods were not tested on this release.
* The scores are calibrated for the KVC-onGoing population. A different population needs its own threshold.
* Accuracy depends on how much is typed: single sentences of fewer than about 30 keys produce most of the errors.
* Mild demographic differentials: impostors of the same age band and gender score slightly higher (official
  SIR: desktop 1.23 % age, 0.91 % gender; mobile 1.62 %, 1.53 %).
* Typing rhythm is personal data and a biometric: record and compare it only with consent (README, "Responsible use").

## Using them

Embeddings: `keyembed.infer.TypingEncoder.from_run("runs/kvc_desktop_supcon")`. Official comparisons:
`scripts/kvc_final.py predict --dir runs/kvc_final_desktop3s ...` (README). The ensemble calibration computes
cohort statistics from the KVC development set, so the official-comparison scoring needs the prepared KVC store.
