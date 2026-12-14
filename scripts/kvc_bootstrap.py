"""How much of a leaderboard gap is noise? Bootstrap over validation users, at the official test-set size.

The cross-fitted validation scores of each system are rebuilt exactly as `kvc_final.py fit` builds them
(same users, pairs, seeds; calibrator fitted on one half of the validation users, scored on the other).
Users are then resampled with replacement, n = the number of official test users (15,000 desktop,
5,000 mobile), to estimate the spread of the two server metrics:
    global EER      single pairs (G = 1) pooled over users (what the server's global EER tracks);
    per-person EER  mean over users of the EER of their scores averaged over 5 enrolment sessions (G = 5).
Paired differences between systems use the same resampled users for both, as on the real test set.

    python scripts/kvc_bootstrap.py --name desktop --test-users 15000 \
        --system final=runs/kvc_desktop_fewshot,runs/kvc_desktop_w256,runs/kvc_desktop_supcon:1:1:4:mlp \
        --system supcon=runs/kvc_desktop_supcon:1:mlp --out paper/ours/data/bootstrap_desktop.json
"""

import argparse

import _bootstrap  # noqa: F401
import numpy as np
import torch

from keyembed.eval.kvc import N_SENT, kvc_trials
from keyembed.eval.metrics import eer
from keyembed.utils import dump_json, resolve
from kvc_final import (all_pairs, apply_calibrator, corpus_of, fit_calibrator, fuse, pair_feats,
                       protocol_pairs, run_session_features, speed_of)
from keyembed.eval.protocol import embed_items


def parse_system(s):
    name, rest = s.split("=", 1)
    runs, *tail = rest.split(":")
    runs = runs.split(",")
    w = [float(x) for x in tail[:len(runs)]]
    calib = tail[len(runs)] if len(tail) > len(runs) else "mlp"
    return name, runs, list(np.asarray(w) / np.sum(w)), calib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", action="append", required=True, help="name=run1,run2:w1:w2:mlp|logistic")
    ap.add_argument("--test-users", type=int, required=True, help="official test users: 15000 desktop, 5000 mobile")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--name", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    systems = [parse_system(s) for s in a.system]

    first = systems[0][1][0]
    corpus, _ = corpus_of(first)
    trials = kvc_trials(corpus, "val", None, seed=0)
    U = trials.n_users
    sess = [corpus.stores[si].session(s[0]) for si, _, s in trials.items]
    log_keys = np.log([max(len(x[0]), 1) for x in sess])
    speed = np.array([speed_of(x[1]) for x in sess])
    feats = {}
    for r in dict.fromkeys(r for _, runs, _, _ in systems for r in runs):
        feats[r] = run_session_features(
            r, lambda m, p: embed_items(m, corpus, trials.items, p, 512, torch.device(a.device), 512), a.device)
        print(f"embedded {r}", flush=True)

    rng = np.random.default_rng(0)                      # same draws as kvc_final.fit
    halves = [np.arange(U)[np.arange(U) % 2 == k] for k in (0, 1)]
    train_pairs = [all_pairs(h, rng) for h in halves]
    prot = {G: protocol_pairs(trials, G) for G in (1, 5)}

    scores = {}                                         # name -> (L1 [U, 30], L5 [U, 30])
    for name, runs, w, kind in systems:
        emb, q = fuse([feats[r] for r in runs], w, log_keys, speed)
        logits = {G: np.zeros(len(prot[G][0])) for G in prot}
        for k in (0, 1):
            ia, ib, y = train_pairs[1 - k]
            c = fit_calibrator(kind, pair_feats(emb, q, ia, ib), y)
            for G, (E, P, Uu) in prot.items():
                te = (Uu % 2) == k
                logits[G][te] = apply_calibrator(c, pair_feats(emb, q, E[te], P[te]))
        scores[name] = tuple(logits[G].reshape(U, G, -1).mean(1) for G in (1, 5))
        print(f"scored {name}", flush=True)

    def metrics(L1, L5, idx):
        g, i = L1[idx, :10].ravel(), L1[idx, 10:].ravel()
        return 100 * eer(g, i), 100 * float(np.mean(pp[idx]))

    out = {"name": a.name, "val_users": U, "test_users": a.test_users, "reps": a.reps, "systems": {}, "paired": {}}
    boot = {}
    brng = np.random.default_rng(1)
    draws = [brng.integers(0, U, a.test_users) for _ in range(a.reps)]
    for name, (L1, L5) in scores.items():
        pp = np.array([eer(L5[u, :10], L5[u, 10:]) for u in range(U)])
        point = metrics(L1, L5, np.arange(U))
        bs = np.array([metrics(L1, L5, d) for d in draws])
        boot[name] = bs
        out["systems"][name] = {
            "global_eer": point[0], "global_sd": float(bs[:, 0].std()),
            "global_ci95": np.percentile(bs[:, 0], [2.5, 97.5]).tolist(),
            "per_person_eer": point[1], "per_person_sd": float(bs[:, 1].std()),
            "per_person_ci95": np.percentile(bs[:, 1], [2.5, 97.5]).tolist()}
        print(f"{name}: global {point[0]:.3f} +- {bs[:, 0].std():.3f} | per-person {point[1]:.3f} "
              f"+- {bs[:, 1].std():.3f}  (sd at {a.test_users} users)", flush=True)
    names = list(scores)
    for other in names[1:]:
        d = boot[other] - boot[names[0]]
        out["paired"][f"{other} - {names[0]}"] = {
            "global_diff": float(d[:, 0].mean()), "global_sd": float(d[:, 0].std()),
            "global_ci95": np.percentile(d[:, 0], [2.5, 97.5]).tolist(),
            "per_person_diff": float(d[:, 1].mean()), "per_person_sd": float(d[:, 1].std())}
        print(f"{other} - {names[0]}: global {d[:, 0].mean():+.3f} +- {d[:, 0].std():.3f}", flush=True)
    dump_json(out, resolve(a.out))


if __name__ == "__main__":
    main()
