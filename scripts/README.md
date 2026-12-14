# scripts/

Command-line entry points. Run them from the repository root (`python scripts/<name>.py --help`); each one imports
`_bootstrap.py` first, which puts the project on the path and keeps temporary files in `./tmp`.

## Data preparation

| script | what it does |
|---|---|
| `prepare_kvc.py` | KVC-onGoing development set (`.npy`) -> a store in `data/processed/kvc_{desktop,mobile}` |
| `download_aalto.py` | download the Aalto 136M Keystrokes archive (parallel, resumable) |
| `prepare_aalto.py` | Aalto archive -> store |
| `prepare_public.py`, `prepare_csv.py` | other public datasets, or any one-row-per-keystroke CSV -> store |
| `make_synthetic.py` | synthetic typists, for a quick pipeline check |

## Training

| script | what it does |
|---|---|
| `train.py` | train one model from a YAML config (`--set key=value` overrides) |
| `run_queue.py` | the paper's ablation and fine-tune queue: train, score, summarise, recover from crashes |

## KVC-onGoing: scoring and submission

| script | what it does |
|---|---|
| `fewshot_val.py` | KVC-rule scores (G = 1, 2, 5, 10 enrolment sentences) of a run on the validation users; fits its quality calibration |
| `kvc_final.py` | `fit`: choose ensemble weights and calibrator on validation users; `predict`: score the official comparisons |
| `kvc_predict.py` | score the official comparisons with a single run (used by the earlier single-model submissions) |
| `kvc_bootstrap.py` | paired bootstrap at the official test size: how much of a gap is noise |
| `kvc_sir.py` | skewed impostor ratio (fairness metric) on validation users |
| `kvc_time_leak.py` | data audit: how much session start times alone reveal (why we never use them) |
| `device_check.py` | is the model recognising the person or the device? (impostors matched on device) |

## Identification (paper/ours/ID_SCALING.md)

| script | what it does |
|---|---|
| `id_scaling.py` | rank-1 identification as the gallery grows to 113k people |
| `id_ensemble.py` | identification with the model ensemble, and sequential (stop-when-sure) probes |
| `id_fixes.py` | no-training score normalisations for large galleries (all ruled out) |

## Comparisons on the public Aalto data (RESULTS.md, section 2)

| script | what it does |
|---|---|
| `kvc_compare.py` | KVC-style scores on our Aalto test users for every model; shared loaders used by other scripts |
| `kvc_audit.py` | re-scores the reported models with the numpy-only scorer and adds bootstrap confidence intervals |
| `export_split.py` | export the Aalto split and trials in Aalto's own identifiers (`splits/aalto_kvc/`) |
| `typenet_protocol.py` | scores under the TypeNet protocol (Acien et al. 2021) |
| `kaformer_protocol.py` | scores under the KAformer protocol (Wang et al. 2026) |
| `momeni_gap.py` | why the Momeni & BabaAli Transformer scores 29x better in its paper than in our re-implementation |
| `evaluate.py`, `summarize.py` | evaluate a run on any store; one table of all runs |
| `cross_dataset.py`, `min_reference.py` | zero-shot tests on other datasets; how much typing is enough |
| `run_ablations.py`, `run_fewshot.py` | the earlier Aalto ablation and few-shot queues (docs/AALTO.md); `fewshot_val.py` imports shared settings from them |

## Tools for your own recordings (tools/collect.html)

| script | what it does |
|---|---|
| `compare.py` | compare recordings with a trained model |
| `identify.py`, `whois.py` | find a typist among many; open-set identification |
| `forgery_test.py`, `liveness_check.py` | do synthetic forgeries fool the verifier; how often the liveness check rejects real people |
