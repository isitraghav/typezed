# Reproducing the KVC-onGoing results

Every official number in the paper, the files it came from, and the commands that rebuild it.
Official scores are global EER % on the KVC-onGoing Codabench server (constrained track: KVC
development data only, no other data and no pretrained typing models).

| Task | Official global EER | Submission | System | Scoring |
|---|---|---|---|---|
| Desktop | **0.95** | 1110514, `final3s_mobile_ens60k_all_tasks.zip` (desktop file unchanged since 1101085) | ensemble of 3 models (weights 1:1:4) + MLP calibrator | `scripts/kvc_final.py` |
| Mobile | **1.83** | 1110514, same zip | ensemble of 2 models (weights 0.7:0.3) + MLP calibrator | `scripts/kvc_final.py` |

The unconstrained-track files in the zip are copies of the constrained ones (no outside data was used).

## 1. Environment

* Python 3.12, PyTorch 2.11 + CUDA 12.8; `pip install -e .` (dependencies in `pyproject.toml`).
* Hardware used: NVIDIA RTX 4050 Laptop GPU (6 GB), Windows 11; one segment on a Colab T4 (below).
* Data: the KVC-onGoing files from the organisers (registration required, not redistributable):
  `<KVC>/desktop/{desktop_dev_set.npy, desktop_dev_set_demographic_labels.json, desktop_test_sessions.npy, desktop_comparisons.txt}`
  and the same for `mobile`.

## 2. Commands

`reproduce/desktop.ps1` and `reproduce/mobile.ps1` run the whole chain (prepare, train, validate,
calibrate, predict, zip). Step by step:

```powershell
# prepare the stores (once per task)
python scripts/prepare_kvc.py --dev <KVC>/desktop/desktop_dev_set.npy --device desktop --out data/processed/kvc_desktop
python scripts/prepare_kvc.py --dev <KVC>/mobile/mobile_dev_set.npy  --device mobile  --out data/processed/kvc_mobile

# desktop: three models, then the ensemble calibrator, then the official comparisons
python scripts/train.py --config configs/kvc_fewshot.yaml          # runs/kvc_desktop_fewshot
python scripts/train.py --config configs/kvc_fewshot_w256.yaml     # runs/kvc_desktop_w256
python scripts/train.py --config configs/kvc_fewshot_supcon.yaml   # runs/kvc_desktop_supcon (see 4.)
python scripts/kvc_final.py fit --runs runs/kvc_desktop_fewshot,runs/kvc_desktop_w256,runs/kvc_desktop_supcon `
    --weights "1:1:0,1:1:1,1:1:2,1:1:3,1:1:4,0:1:1,1:0:1,0:1:2,0:0:1" --out runs/kvc_final_desktop3s
python scripts/kvc_final.py predict --dir runs/kvc_final_desktop3s --sessions <KVC>/desktop/desktop_test_sessions.npy `
    --comparisons <KVC>/desktop/desktop_comparisons.txt --out <zipdir>/desktop_predictions.txt

# mobile: two models, then the ensemble calibrator, then the official comparisons
python scripts/train.py --config configs/kvc_mobile_fewshot.yaml   # runs/kvc_mobile_fewshot
python scripts/train.py --config configs/kvc_mobile_supcon.yaml    # runs/kvc_mobile_supcon
python scripts/kvc_final.py fit --runs runs/kvc_mobile_fewshot,runs/kvc_mobile_supcon `
    --weights "0.7:0.3,0.5:0.5,0.3:0.7" --out runs/kvc_final_mobile_ens60k
python scripts/kvc_final.py predict --dir runs/kvc_final_mobile_ens60k --sessions <KVC>/mobile/mobile_test_sessions.npy `
    --comparisons <KVC>/mobile/mobile_comparisons.txt --out <zipdir>/mobile_predictions.txt
```

The zip holds `desktop_predictions.txt`, `mobile_predictions.txt` and copies named
`desktop_unconstrained_predictions.txt`, `mobile_unconstrained_predictions.txt` (organisers' data
page, update of 19 June 2023). One file per task, one line, a Python list of scores in comparison order.

## 3. Seeds and selection

| What | Value |
|---|---|
| Model seed | 0 for every model (`seed` in the configs) |
| Validation users | 2,000 dev users held out, split seed 1234 (`data.split`); never trained on |
| Cohort for quality features | 10,000 training users, seed 0, top-200 cosines |
| Calibrator training pairs | all genuine pairs + 300k random impostor pairs of the validation users, seed 0 |
| MLP calibrator | 3 seeds (0, 1, 2), logits averaged; 2 x 32 hidden, 30 epochs |
| Ensemble weights | chosen on validation users, cross-fitted over two halves; grid in the command above |
| Checkpoint | `best.pt` = best validation EER (G = 5, KVC-like) during training |

All choices were made on the validation users. The test sessions were only scored by the server.
Official desktop submissions made: 1.30 (single model), 1.18 (2-model ensemble), 0.95 (this one),
0.96 (4-model ensemble, files no longer kept). Mobile: 2.01 (one model with quality calibration), 1.83 (this one).

## 4. Training history and compute

From each run's `log.jsonl` (wall-clock training time, including validation passes).

| Model | Params | Steps | Hardware | Hours | Best val step | Notes |
|---|---|---|---|---|---|---|
| `kvc_desktop_fewshot` | 3.6M | 60k | RTX 4050 | 3.8 | 57,500 | uninterrupted, config as committed |
| `kvc_desktop_w256` | 6.3M | 60k | RTX 4050 | 5.2 | 55,000 | uninterrupted |
| `kvc_desktop_supcon` | 6.3M | 60k | T4, then RTX 4050 | 6.5 | 60,000 | **resumed twice**, see below |
| `kvc_mobile_fewshot` | 3.6M | 60k | RTX 4050 | 3.7 | 60,000 | uninterrupted |
| `kvc_mobile_supcon` | 6.3M | 60k | RTX 4050 | 4.8 | 42,500 | resumed once (step 35,000), config as committed |
| ensemble calibration + prediction | | | RTX 4050 | < 1 | | |

`kvc_desktop_supcon` did not run as one job:

* steps 0-10,500: Colab T4, fp16, crop 256 (exactly `configs/kvc_fewshot_supcon.yaml` + `optim.amp=fp16`);
* steps 10,000-45,000: laptop, resumed from the step-10,000 checkpoint, bf16, **crop 160** and
  `model.grad_ckpt=3` to fit 6 GB (grad_ckpt does not change the gradients; crop 160 does change the data);
* steps 45,000-60,000: laptop, resumed again with the same settings.

Checkpoints hold no optimiser state, so each resume restarted AdamW. A clean rerun from the config
(one job, crop 256) will not give bit-identical weights; its validation EER should be compared with
1.245 % (G = 1, MLP calibrator, alone). Logs: `runs/kvc_desktop_supcon/logs/`.

Totals: about 24 GPU-hours for the five submitted models. Screening runs (12k steps each, about
0.7-0.9 h) and the earlier Aalto work are not included.

## 5. What is kept in this repository

| Path | Content | In git |
|---|---|---|
| `configs/kvc_fewshot*.yaml`, `configs/kvc_mobile_*.yaml` | the submitted models (see the table in 4.) | yes |
| `configs/kvc_scr_*.yaml`, `configs/ablation_kvc/` | the ablations (`paper/ours/ABLATIONS.md`); `kvc_scr_*` are their bases | yes |
| `configs/ft_id/` | per-person loss fine-tunes for identification (`paper/ours/ID_SCALING.md`) | yes |
| `configs/aalto_*.yaml`, `ablation.yaml` | earlier work on the public Aalto split | yes |
| `runs/kvc_desktop_*`, `runs/kvc_mobile_fewshot` | weights (`best.pt`), timing prior, config, training log, validation results | no (`runs/` ignored) |
| `runs/kvc_final_desktop3s`, `runs/kvc_final_mobile_ens60k` | fitted ensemble calibrators (`final.pt`), validation grids (`final_val.json`), logs | no |
| `runs/kvc_submission_zips/final3s_mobile_ens60k_all_tasks.zip` | the submitted file (all four tasks) | no |
| `runs/_archive/` | configs, logs and results (no weights) of every other run | no |
| `data/processed/kvc_{desktop,mobile}` | prepared stores (rebuild with `prepare_kvc.py`) | no |
| `external/kvc_official_starter` | the organisers' starter kit (licence not stated) | no |
| `paper/<id>/` | PDFs of related papers | no |

Deleted on 13 Dec 2026 to keep only what the paper needs: weights of screening, failed and Aalto runs;
the Aalto and other public datasets (re-downloadable: `scripts/download_aalto.py`, `docs/DATASETS.md`);
the official Type2Branch and EERLoss code and our runs of it (github.com/lsia/tifs-type2branch,
github.com/BiDAlab/EERLoss); compiler caches and old launcher scripts.

## 6. Verification

The released weights (README, "Pretrained weights") regenerate the submitted predictions (checked 14 Dec 2026,
`kvc_final.py predict` with `runs/kvc_final_desktop3s` and `runs/kvc_final_mobile_ens60k`, against the files in the
submitted zip). They match to rounding, not byte for byte: desktop scores differ by at most 1e-6 (2 % of the
2.25M scores), mobile by at most 1.3e-4 (1.5 % of 750k; mean difference 3e-8); the correlation with the submitted
scores is 0.999999999999 (desktop) and 0.99999999996 (mobile). The cause is non-deterministic GPU arithmetic in
mixed precision and a different inference batch order; differences this small should not move an EER at two
decimals. (Desktop was byte-identical on 13 Dec 2026, before inference switched to length-sorted batches.)

## 7. Ablations (training queue)

`python scripts/run_queue.py` trains, validates and summarises every run behind the paper's ablation and
identification tables (`configs/ablation_kvc/`, `configs/ft_id/`; 12k-step screens, seed 0, one run each), skipping
finished ones. Results: `runs/queue/summary.md` and `paper/ours/ABLATIONS.md`; log: `runs/queue/queue.log`. The queue
runs with `data.num_workers=2` (more exceeded the Windows commit limit on a 16 GB laptop); the worker count changes
the order of batches, not the recipe.

Removed on 14 Dec 2026: improvement screens that did not beat noise (EMA weights, look-alike batching from class
vectors, a SupCon margin, mobile fine-tunes, a third mobile model), never-run optional ablations, superseded
ensembles and submission files, and the calibration research scripts that were not adopted (n-graph and
key-by-key scores, split-half and richer calibration features). Their results are in
`paper/ours/IMPROVEMENT_SCREENS.md`; their code is in `runs/_archive/pre_cleanup_2026-12-14.zip`.
