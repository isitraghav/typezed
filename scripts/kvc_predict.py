"""Score the official KVC evaluation comparisons and write a CodaLab submission file.

    python scripts/kvc_predict.py --run runs/aalto_conformer --device desktop \
        --sessions data/raw/kvc/desktop/desktop_test_sessions.npy \
        --comparisons data/raw/kvc/desktop/desktop_comparisons.txt \
        --out runs/aalto_conformer/kvc_submission/desktop_predictions.txt
Zip the folder containing desktop_predictions.txt / mobile_predictions.txt and upload it.

``--qcal``: quality-aware calibration (keyembed/eval/kvc.py). Every pair's cosine is calibrated
with the G = 1 model fitted on the run's validation users (runs/<run>/qcal_val.json, from
scripts/fewshot_val.py) from the quality of both sessions: keystroke count, embedding norm,
typing speed and hubness against a cohort of the run's training users (so the run's training
store must be on disk). Each pair is scored both ways round and averaged, since the file does
not say which session is the enrolment one. The output is the calibrated log-odds mapped
affinely to [0, 1] (0.5 + logit / 100, clipped at |logit| = 50), not the probability: the KVC
server averages the submitted pair scores over the G enrolment sessions, and averaging log-odds
is what was validated (``qcal_pair``). Averaging probabilities instead is worse than no
calibration at G >= 2 (fs_final60k_s0, validation users, G = 2: 1.52% vs 1.37% global EER;
raw cosine 1.46%), and probabilities of easy pairs round to exactly 0 or 1.
"""

import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from keyembed.data.sources.kvc import convert_session, load_pickled_dict, read_comparisons, time_scale_to_ms
from keyembed.data.keyboard import detect_scheme
from keyembed.infer import TypingEncoder
from keyembed.utils import resolve

LOGIT_RANGE = 50.0   # --qcal output: 0.5 + logit / (2 * LOGIT_RANGE), clipped to [0, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", choices=["desktop", "mobile"], required=True)
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--comparisons", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--qcal", action="store_true", help="quality-aware calibration fitted on the run's val users")
    a = ap.parse_args()
    enc = TypingEncoder.from_run(a.run)
    sessions = load_pickled_dict(resolve(a.sessions))
    ids = list(sessions)
    arrays = [np.asarray(sessions[i]) for i in ids[:2000]]
    scheme = detect_scheme(np.concatenate([x[:, 2] for x in arrays]))
    scale = time_scale_to_ms(arrays)
    print(f"{len(ids)} sessions; key codes '{scheme}', time scale x{scale}")
    samples = []
    for i in ids:
        k, p, r = convert_session(sessions[i], scheme, scale)
        samples.append([(k, p - (p.min() if p.size else 0), r - (p.min() if p.size else 0))])
    raw = enc.embed(samples, keycode_scheme="js", raw=True, amp=a.qcal)  # already normalised ids
    emb = raw / np.linalg.norm(raw, axis=1, keepdims=True).clip(1e-12) if enc.metric == "cosine" else raw
    index = {sid: j for j, sid in enumerate(map(str, ids))}
    pairs = read_comparisons(resolve(a.comparisons))
    ia = np.array([index[x] for x, _ in pairs])
    ib = np.array([index[y] for _, y in pairs])
    if a.qcal:
        scores = calibrated_pair_scores(a.run, enc, samples, raw, emb, ia, ib)
    elif enc.metric == "cosine":
        scores = (np.sum(emb[ia] * emb[ib], axis=1) + 1.0) / 2.0
    else:
        d = np.linalg.norm(emb[ia] - emb[ib], axis=1)
        scores = 1.0 - d / d.max()
    out = resolve(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(str([round(float(s), 6) for s in scores]), encoding="utf-8")
    print(f"wrote {len(scores)} scores to {out}")


def load_samples(path):
    sessions = load_pickled_dict(resolve(path))
    ids = list(sessions)
    arrays = [np.asarray(sessions[i]) for i in ids[:2000]]
    scheme = detect_scheme(np.concatenate([x[:, 2] for x in arrays]))
    scale = time_scale_to_ms(arrays)
    print(f"{len(ids)} sessions; key codes '{scheme}', time scale x{scale}")
    samples = []
    for i in ids:
        k, p, r = convert_session(sessions[i], scheme, scale)
        samples.append([(k, p - (p.min() if p.size else 0), r - (p.min() if p.size else 0))])
    return ids, samples


def calibrated_pair_scores(run, enc, samples, raw, emb, ia, ib):
    from keyembed.data.dataset import Corpus
    from keyembed.eval.kvc import apply_logistic, cohort_items, pair_features, quality_measures
    from keyembed.eval.protocol import embed_items

    run = resolve(run)
    calib = json.loads((run / "qcal_val.json").read_text(encoding="utf-8"))
    p = calib["G"]["1"]
    cfg = torch.load(run / "best.pt", map_location="cpu", weights_only=False)["config"]
    corpus = Corpus(cfg["data"]["stores"], cfg["data"].get("split"), int(cfg["data"].get("min_train_sessions", 2)))
    coh = embed_items(enc.model, corpus, cohort_items(corpus, 10000, seed=0), enc.prior, 512, enc.device, 512)
    coh = F.normalize(coh, dim=-1).to(enc.device)
    sess = [(s[0][0], s[0][1]) for s in samples]   # one sentence per KVC session
    qual = quality_measures(sess, torch.as_tensor(raw), coh, 200)
    s = np.sum(emb[ia] * emb[ib], axis=1)
    logit = 0.5 * (apply_logistic(p, pair_features(s, qual[ia], qual[ib]))
                   + apply_logistic(p, pair_features(s, qual[ib], qual[ia])))
    clipped = np.abs(logit) > LOGIT_RANGE
    if clipped.any():
        print(f"{clipped.sum()} of {len(logit)} calibrated log-odds beyond +-{LOGIT_RANGE:g} were clipped")
    return np.clip(0.5 + logit / (2 * LOGIT_RANGE), 0.0, 1.0)


if __name__ == "__main__":
    main()
