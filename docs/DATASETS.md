# Keystroke datasets for testing (and training) typezed

The model was trained only on Aalto 136M (desktop, transcribed English sentences
typed in a browser). Every dataset below differs in at least one way: who typed,
language, keyboard, operating system, logging software, or free vs. copied text.
All of them work as **zero-shot** tests, because the model never trains on them.

## Used here (free download, converter included)

| dataset | typists | text | what differs from Aalto | converter |
|---|---|---|---|---|
| **CMU free vs. transcribed** (Killourhy & Maxion, LASER 2012) | 20 | 4 sessions over 2 days: 2 free compositions, 2 transcriptions (~2,000 keys each) | free text, lab Mac keyboard, 2011, X11 logger | `prepare_public.py --dataset cmu_laser` |
| **neuroQWERTY MIT-CSXPD** (Giancardo et al., Sci. Rep. 2016; PhysioNet, ODC-By) | 85 (43 with Parkinson's) | free typing for ~15 min; 31 people on two visits | **Spanish**, Linux laptop, older typists, motor impairment | `--dataset neuroqwerty` |
| **KeyRecs** (Dias et al., Data in Brief 2023; Zenodo, CC BY 4.0) | 99 from 20 countries (Prolific) | 2 transcription sessions of 5 passages each, one sitting (~2,700 keys per session) | mostly non-native English, own keyboards with national layouts, at home | `--dataset keyrecs` |
| **Banerjee et al. 2014** (deceptive-writing study, via the liveness archive below) | 488 / 399 / 399 crowd workers | 4 reviews, 4 gun-control essays, 4 gay-marriage essays each | self-composed text; the largest free-text test here | `--dataset banerjee_review` / `banerjee_gay` / `banerjee_gun` |
| **LSIA** (González & Calot 2015, via the liveness archive) | 136 | 100 free-text samples per person (~370 keys each) | Spanish (by letter frequencies), Windows logger with an 8 ms timer, gaps, long time span | `--dataset lsia` |
| **Liveness / synthetic forgeries** (González, Calot, Ierache & Hasperué, Data in Brief 2022; Mendeley) | all of the above + CMU | every human sample + 25 synthetic forgeries with the same keys (5 synthesisers × 5 levels of attacker knowledge) | tests **attacks**, not just zero-effort impostors | `scripts/forgery_test.py` reads the zip directly |

Download links:
* CMU: <https://www.cs.cmu.edu/~keystroke/laser-2012/> (`DSL-Free-vs-Transcribed.zip`, 2.4 MB)
* neuroQWERTY: <https://physionet.org/content/nqmitcsxpd/1.0.0/> (7.3 MB)
* KeyRecs: <https://zenodo.org/records/7886743> (`free-text.csv`, 25 MB)
* Liveness: <https://data.mendeley.com/datasets/mzm86rcxxd/2> (1.35 GB;
  `scripts/download_aalto.py --url ... --parts 16` downloads it in parallel)

Reconstruction notes:
* CMU and KeyRecs ship hold and key-down-to-key-down times, not raw timestamps.
  Raw press/release times are rebuilt exactly (press_{i+1} = press_i + DD,
  release_i = press_i + hold_i). KeyRecs also has press-to-release-of-next, so even
  the last key's release is exact.
* CMU's `Delete` is the Mac backspace key, and `Remove` is forward delete.
* neuroQWERTY uses the dataset's own sanity filter (0 ≤ hold < 5 s,
  non-decreasing press times, no mouse events).
* Liveness archive files are `VK,HT,FT`: Windows virtual-key code, hold ms, and
  press-to-press ms. The KM subset reproduces CMU LASER-2012 exactly, which
  confirms the column meaning. Every negative FT is exactly -1, a logging gap, so
  samples are split there. Keys with HT = 0 (6% of LSIA) are dropped. Left/right
  modifier codes (160-165) map to Shift/Ctrl/Alt.
* ⚠ **Banerjee IDs do not carry across topics.** 398 worker IDs appear in all
  three topic folders. Yet enrolling on one topic and probing another is at chance
  for both typezed and the digraph baseline (EER ~50%), while within a topic
  the same IDs match at <1% EER. The three topics are therefore separate test sets.
* Long recordings are cut into **50-keystroke windows** (about one Aalto
  sentence). Each window remembers its recording, so enrolment and probe can come
  from different sessions or days.

## Available, not used yet

| dataset | why interesting | catch |
|---|---|---|
| Aalto **Typing37k** mobile (Palin et al., MobileHCI 2019) <https://userinterfaces.aalto.fi/typing37k/> | 37k people on phones: cross-device test | 5.6 GB; touch typing transfers poorly from desktop (KVC, Type2Branch) |
| Aalto **ITE typing** (Zenodo 12528163, 2024) | 46k English + 8.6k Finnish mobile typists, with autocorrect labels | 7.3 GB, mobile |
| CMU **DSL-StrongPassword** (Killourhy & Maxion, DSN 2009) | the classic 51-person password benchmark | 11-key fixed password, a very different task |
| KEasyLogger (Zenodo 6535004) | 17 people, months of free text | only digraph times, not sequences; cannot be rebuilt |

## On request only

| dataset | access | notes |
|---|---|---|
| **Buffalo** keystroke + mouse (Sun et al., WIFS 2016) | email shambhu@buffalo.edu (CUBS page) | 148 typists, 3 sessions, keyboard changes across sessions. Widely used. |
| **Clarkson II** (Murphy et al., IJCB 2017) | licence agreement with Clarkson University | 103 people, 12.9M keystrokes of real-life typing over years. Type2Branch (trained on Aalto) drops to 9.1% EER there. |
| **KVC-onGoing** desktop/mobile | register on CodaLab | ⚠ built from Aalto 136M, so its users may overlap our training users. Before an official KVC score is meaningful, retrain without them (match sessions by key sequence). |
| GREYC keystroke / web-GREYC | the author's server now refuses downloads | fixed passwords, many sessions over weeks (template ageing) |
| BB-MAS (Belman et al., 2019) | IEEE DataPort account | the same 117 people on desktop, tablet and phone |
| IKDD (Tsimperidis et al., Information 2024) | via the authors | 164 people, Greek + English free text |
| EmoSurv (2021) | IEEE DataPort | free + fixed text with emotion labels |

## Running the tests

```bash
python scripts/prepare_public.py --dataset cmu_laser   --root data/raw/cmu_laser
python scripts/prepare_public.py --dataset neuroqwerty --root data/raw/neuroqwerty/neuroqwerty-mit-csxpd-dataset-1.0.0
python scripts/prepare_public.py --dataset keyrecs     --root data/raw/keyrecs
python scripts/cross_dataset.py --run runs/aalto_conformer_24k \
    --store data/processed/cmu_laser --store data/processed/neuroqwerty --store data/processed/keyrecs --baseline
python scripts/cross_dataset.py ... --center                # unsupervised dataset mean-centering
python scripts/cross_dataset.py ... --group-by parkinsons   # per-group rows
# Banerjee + LSIA straight from the liveness zip, then the forgery attack test
python scripts/download_aalto.py --url https://data.mendeley.com/public-files/datasets/mzm86rcxxd/files/34073bac-7929-4168-aa36-cda0c4e42724/file_downloaded --out data/raw/liveness/DATASET.zip --parts 16
python scripts/prepare_public.py --dataset banerjee_review --root data/raw/liveness/DATASET.zip   # also banerjee_gay, banerjee_gun, lsia
python scripts/forgery_test.py --run runs/aalto_conformer_24k --subset REVIEW
```

Results are in the README ("Zero-shot on other datasets" and "Synthetic forgeries").
