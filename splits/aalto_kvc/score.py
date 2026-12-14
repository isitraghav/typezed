"""Reference scorer for the Aalto KVC-style split (numpy only; no typezed code needed).

    python score.py EMB.npy [--split test] [--metric cosine|euclidean]

EMB.npy: float array [U, 15, D], row u = the user on row u of trials_<split>.csv, sentence k = the
sentence in column s<k>. Prints global and mean per-subject EER (%) for G = 1, 2, 5, 7, 10 enrolment
sentences, as in typezed's runs/kvc_compare.md. Protocol: see README.md.
"""

import argparse
import csv
import os

import numpy as np

GS = (1, 2, 5, 7, 10)


def eer(gen, imp):
    """Equal error rate, interpolated where the FMR and FNMR curves cross (higher score = more genuine)."""
    gen, imp = np.asarray(gen, np.float64).ravel(), np.asarray(imp, np.float64).ravel()
    thr = np.unique(np.concatenate([gen, imp]))
    g, i = np.sort(gen), np.sort(imp)
    fnmr = np.searchsorted(g, thr, side="left") / g.size          # genuine below the threshold
    fmr = 1.0 - np.searchsorted(i, thr, side="left") / i.size      # impostors at or above it
    fmr, fnmr = np.r_[1.0, fmr, 0.0], np.r_[0.0, fnmr, 1.0]
    k = int(np.argmax(fmr <= fnmr))
    if k == 0:
        return float(fmr[0])
    d0, d1 = fnmr[k - 1] - fmr[k - 1], fnmr[k] - fmr[k]
    t = d0 / (d0 - d1) if d0 != d1 else 0.0
    return float(fmr[k - 1] + t * (fmr[k] - fmr[k - 1]))


def sim(a, b, metric):
    if metric == "cosine":
        return a @ np.swapaxes(b, -1, -2)
    d2 = (a * a).sum(-1)[..., :, None] + (b * b).sum(-1)[..., None, :] - 2.0 * a @ np.swapaxes(b, -1, -2)
    return -np.sqrt(np.maximum(d2, 0.0))


def load_trials(path):
    rows = list(csv.reader(open(path, encoding="utf-8")))[1:]
    row = {r[0]: k for k, r in enumerate(rows)}
    imp_users = np.array([[row[p] for p in r[16:36]] for r in rows])
    imp_which = np.array([[int(x) for x in r[36:56]] for r in rows])
    return imp_users, imp_which


def scores(emb, G, imp_users, imp_which, metric):
    """genuine [U, Q], impostor [U, 20]: similarity averaged over the G enrolment sentences."""
    Q = min(10, 15 - G)
    enr, prb = emb[:, :G], emb[:, G:G + Q]
    ip = emb[imp_users, imp_which % Q + G]
    return sim(prb, enr, metric).mean(-1), sim(ip, enr, metric).mean(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("emb")
    ap.add_argument("--split", default="test")
    ap.add_argument("--metric", default="cosine", choices=["cosine", "euclidean"])
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    imp_users, imp_which = load_trials(os.path.join(here, f"trials_{a.split}.csv"))
    emb = np.load(a.emb).astype(np.float32)
    if emb.shape[:2] != (len(imp_users), 15):
        raise SystemExit(f"embeddings {emb.shape}, expected ({len(imp_users)}, 15, D)")
    if a.metric == "cosine":
        emb /= np.linalg.norm(emb, axis=-1, keepdims=True)
    print("G   global EER %   per-subject EER %")
    for G in GS:
        g, i = scores(emb, G, imp_users, imp_which, a.metric)
        per = np.nanmean([eer(g[u], i[u]) for u in range(len(g))])
        print(f"{G:<3} {100 * eer(g, i):>12.2f}   {100 * per:>17.2f}")


if __name__ == "__main__":
    main()
