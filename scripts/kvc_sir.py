"""Skewed impostor ratio (SIR, KVC-onGoing fairness) of a run on its VALIDATION users, under several score scales.

SIR as the KVC server computes it (checked against a published heat map): mean impostor score per
(enrolled-user group, impostor group) cell, then SIR = mean(diagonal cells) / mean(off-diagonal cells) - 1.
Age groups: KVC's six; gender: M / F. Impostors as in KVC: 10 of the same gender+age group and 10 of a
different gender AND age group per user, 5 enrolment sessions, every impostor-vs-enrolment pair scored.

SIR is a ratio of raw scores, so it changes with any offset of the scores. Reported per scale:
  submitted  the --qcal submission mapping (0.5 + logit/100), as uploaded
  cos01      (cosine + 1) / 2, the plain submission mapping
  minmax     cosine min-max rescaled over all scored pairs to [0, 1]
  anchored   cosine mapped affinely so the impostor mean is IMP_REF and the genuine mean GEN_REF
             (the levels read off another team's server plots), i.e. the same scale as theirs
plus offset-free measures: gap = (same-group - cross-group impostor mean) / (genuine - impostor mean),
and AUC(same-group impostor vs cross-group impostor) (0.5 = no demographic skew).

    python scripts/kvc_sir.py --runs runs/kvc_desktop_fewshot,runs/kvc_mobile_fewshot
"""

import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import torch

from fewshot_val import embed_with_quality
from keyembed.data.dataset import Corpus
from keyembed.eval.kvc import apply_logistic, kvc_age_group, kvc_trials, pair_features
from keyembed.eval.protocol import similarity
from keyembed.utils import dump_json, resolve
from kvc_compare import load

G, Q = 5, 10
LOGIT_RANGE = 50.0


def heat_sir(s, ga, gb, n):
    """Cell means over unordered (group a, group b) pairs, then mean(diag) / mean(off-diag) - 1."""
    M = np.full((n, n), np.nan)
    for a in range(n):
        for b in range(a, n):
            m = ((ga == a) & (gb == b)) | ((ga == b) & (gb == a))
            if m.any():
                M[a, b] = M[b, a] = s[m].mean()
    off = M[~np.eye(n, dtype=bool)]
    return float(np.nanmean(np.diag(M)) / np.nanmean(off) - 1), M


def auc(pos, neg):
    """P(pos > neg) + 0.5 P(tie), from average ranks (Mann-Whitney U)."""
    x = np.r_[pos, neg]
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    xs = x[order]
    _, start, cnt = np.unique(xs, return_index=True, return_counts=True)
    for s0, c in zip(start[cnt > 1], cnt[cnt > 1]):   # average ranks of ties
        r[order[s0:s0 + c]] = s0 + (c + 1) / 2
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def run_one(run, device, imp_ref, gen_ref):
    _, _, _, cfg = load(run, "cpu")
    corpus = Corpus(cfg["data"]["stores"], cfg["data"].get("split"), int(cfg["data"].get("min_train_sessions", 2)))
    trials = kvc_trials(corpus, "val", None, seed=0)
    emb, qual, _, metric, _ = embed_with_quality(run, corpus, trials, device)
    assert metric == "cosine"
    meta = [corpus.stores[si].user_meta[u] for si, u in trials.users]
    age = np.array([kvc_age_group(m) for m in meta])
    gen = np.array([{"male": 0, "female": 1}.get(str(m.get("GENDER", "")).lower(), -1) for m in meta])
    iu, iw = trials.imp_users, trials.imp_which % Q + G
    enr = emb[:, :G]
    si = similarity(emb[torch.as_tensor(iu, device=emb.device), torch.as_tensor(iw, device=emb.device)],
                    enr, metric).cpu().numpy()                                   # [U, 20, G]
    sg = similarity(emb[:, G:G + Q], enr, metric).cpu().numpy()                  # [U, Q, G]
    U = emb.shape[0]

    # submitted scale: pairwise G = 1 calibration, both directions averaged, as scripts/kvc_predict.py --qcal
    p = json.loads((run / "qcal_val.json").read_text(encoding="utf-8"))["G"]["1"]
    qe = np.broadcast_to(qual[:, None, :G, :], si.shape + (qual.shape[-1],))
    qp = np.broadcast_to(qual[iu, iw][:, :, None, :], si.shape + (qual.shape[-1],))
    lg = 0.5 * (apply_logistic(p, pair_features(si, qe, qp).reshape(-1, 2 * qual.shape[-1] * 2 + 1))
                + apply_logistic(p, pair_features(si, qp, qe).reshape(-1, 2 * qual.shape[-1] * 2 + 1)))
    sub = np.clip(0.5 + lg.reshape(si.shape) / (2 * LOGIT_RANGE), 0, 1)

    imp = si.reshape(-1)
    ga = np.repeat(np.arange(U), 20 * G)
    gb = np.repeat(iu.reshape(-1), G)
    same = np.repeat((np.arange(20) < 10)[None, :].repeat(U, 0).reshape(-1), G)
    lo, hi = min(imp.min(), sg.min()), max(imp.max(), sg.max())
    gmean, imean = float(sg.mean()), float(imp.mean())
    scales = {
        "submitted": sub.reshape(-1),
        "cos01": (imp + 1) / 2,
        "minmax": (imp - lo) / (hi - lo),
        "anchored": imp_ref + (imp - imean) * (gen_ref - imp_ref) / (gmean - imean),
    }
    res = {"run": run.name, "n_users": U, "pairs": int(imp.size),
           "genuine_mean_cos": gmean, "impostor_mean_cos": imean,
           "same_group_imp_mean_cos": float(imp[same].mean()), "cross_group_imp_mean_cos": float(imp[~same].mean()),
           "gap": float((imp[same].mean() - imp[~same].mean()) / (gmean - imean)),
           "auc_same_vs_cross": auc(imp[same], imp[~same]), "sir": {}}
    for name, s in scales.items():
        sa, Ma = heat_sir(s, age[ga], age[gb], 6)
        sgd, Mg = heat_sir(s, gen[ga], gen[gb], 2)
        res["sir"][name] = {"age": sa, "gender": sgd, "imp_mean": float(s.mean()),
                            "age_heat": np.round(100 * Ma, 2).tolist(), "gender_heat": np.round(100 * Mg, 2).tolist()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--imp-ref", type=float, default=0.23, help="impostor score mean of the reference team")
    ap.add_argument("--gen-ref", type=float, default=0.97, help="genuine score mean of the reference team")
    ap.add_argument("--out", default="runs/kvc_sir.json")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = []
    for r in a.runs.split(","):
        res = run_one(resolve(r), device, a.imp_ref, a.gen_ref)
        out.append(res)
        print(f"{res['run']}: gap {100 * res['gap']:.2f}%  AUC same-vs-cross {res['auc_same_vs_cross']:.4f}  "
              + "  ".join(f"{k} SIR_a {100 * v['age']:.2f}% SIR_g {100 * v['gender']:.2f}% (imp mean {v['imp_mean']:.3f})"
                          for k, v in res["sir"].items()), flush=True)
        torch.cuda.empty_cache()
    dump_json(out, resolve(a.out))


if __name__ == "__main__":
    main()
