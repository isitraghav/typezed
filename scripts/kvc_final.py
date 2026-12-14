"""Final KVC scoring: an ensemble of runs with a cohort-feature calibration, fitted on validation users only.

Every comparison is scored from its two sessions alone. Per session and per run: the L2-normalised
embedding, its norm, and the mean and std of its top-200 cosines to a fixed cohort of 10k of the run's
*training* users. Runs are fused with weights w (sum 1): fused cosine = sum_i w_i cos_i; the session's
norm / cohort mean / cohort std are the w-weighted means. Pair features (symmetric in the two sessions,
since the comparisons file does not say which is the enrolment one):
    s, qa + qb, |qa - qb|, s * (qa + qb), adaptive s-norm score
with q = (log keys, norm, log median press interval, cohort mean, cohort std), optionally plus the
Backspace/Delete rate (variant 'mlp+bs', as in BehavLabs' KVC calibration). A logistic model and a
small MLP (3 seeds, logits averaged) are trained on every pair of the validation users (all genuine pairs,
300k random impostor pairs). The output is the log-odds mapped to 0.5 + logit / 100, clipped to [0, 1],
as before (scripts/kvc_predict.py): the server averages pair scores over the enrolment sessions.

    # 1. choose weights and calibrator on validation users (cross-fitted over two halves), fit on all
    python scripts/kvc_final.py fit --runs runs/kvc_desktop_fewshot,runs/kvc_desktop_w256 --out runs/kvc_final_desktop
    # 2. score the official comparisons with what step 1 chose
    python scripts/kvc_final.py predict --dir runs/kvc_final_desktop \
        --sessions data/raw/kvc/desktop/desktop_test_sessions.npy \
        --comparisons data/raw/kvc/desktop/desktop_comparisons.txt --out <zipdir>/desktop_predictions.txt
"""

import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from keyembed.data.dataset import Corpus
from keyembed.data.keyboard import BACKSPACE_IDS
from keyembed.eval.kvc import N_SENT, _metrics, apply_logistic, cohort_items, cohort_stats, fit_logistic, kvc_trials
from keyembed.eval.protocol import embed_items
from keyembed.utils import dump_json, resolve

COHORT_USERS, TOPK, LOGIT_RANGE = 10000, 200, 50.0
MLP_SEEDS, HIDDEN, EPOCHS = 3, 32, 30


# ---------------------------------------------------------------- per-session features
def speed_of(press):
    d = np.diff(np.sort(np.asarray(press, dtype=np.float64)))
    d = d[d > 0]
    return np.log(np.median(d) + 1.0) if d.size else 5.0


def bs_rate(keys):
    """Share of Backspace/Delete keystrokes (normalised key ids, as stored and as kvc_predict.load_samples gives)."""
    return float(np.isin(keys, BACKSPACE_IDS).mean()) if len(keys) else 0.0


def corpus_of(run):
    cfg = torch.load(resolve(run) / "best.pt", map_location="cpu", weights_only=False)["config"]
    return Corpus(cfg["data"]["stores"], cfg["data"].get("split"), int(cfg["data"].get("min_train_sessions", 2))), cfg


def run_session_features(run, raw_fn, device):
    """(emb [N, D] normalised, norm [N], cohort mean [N], cohort std [N]) of one run; raw_fn(model, prior) -> raw [N, D]."""
    from kvc_compare import load
    model, prior, metric, _ = load(resolve(run), device)
    assert metric == "cosine", "kvc_final supports cosine models only"
    corpus, _ = corpus_of(run)
    raw = torch.as_tensor(raw_fn(model, prior)).float()
    coh = F.normalize(embed_items(model, corpus, cohort_items(corpus, COHORT_USERS, seed=0), prior, 512,
                                  torch.device(device), 512), dim=-1).to(device)
    emb = F.normalize(raw, dim=-1)
    mu, sd = cohort_stats(emb.to(device), coh, "cosine", TOPK)
    del model, coh
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return emb.numpy(), raw.norm(dim=-1).numpy(), mu.cpu().numpy(), sd.cpu().numpy()


def fuse(per_run, weights, log_keys, speed, extra=None):
    """Fused embedding (dot product = weighted cosine) and quality [N, 5] (+ extra columns)."""
    emb = np.concatenate([np.float32(np.sqrt(w)) * f[0] for f, w in zip(per_run, weights)], 1).astype(np.float32)
    q = [sum(w * f[k] for f, w in zip(per_run, weights)) for k in (1, 2, 3)]
    q = np.stack([log_keys, q[0], speed, q[1], q[2]], 1)
    return emb, (q if extra is None else np.concatenate([q, np.reshape(extra, (len(q), -1))], 1))


def pair_feats(emb, q, ia, ib):
    s = np.concatenate([np.einsum("nd,nd->n", emb[ia[i:i + 50_000]], emb[ib[i:i + 50_000]])
                        for i in range(0, len(ia), 50_000)]).astype(np.float64)
    qa, qb = q[ia], q[ib]
    asn = 0.5 * ((s - qa[:, 3]) / qa[:, 4] + (s - qb[:, 3]) / qb[:, 4])
    return np.concatenate([s[:, None], qa + qb, np.abs(qa - qb), s[:, None] * (qa + qb), asn[:, None]], 1)


# ---------------------------------------------------------------- calibrators
def fit_mlp(X, y, seed):
    torch.manual_seed(seed)
    Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    mu, sd = Xt.mean(0), Xt.std(0).clamp_min(1e-6)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], HIDDEN), torch.nn.GELU(),
                              torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.GELU(), torch.nn.Linear(HIDDEN, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=(yt == 0).sum() / (yt == 1).sum())
    Xn = (Xt - mu) / sd
    for _ in range(EPOCHS):
        perm = torch.randperm(len(yt))
        for i in range(0, len(yt), 4096):
            j = perm[i:i + 4096]
            opt.zero_grad()
            lossf(net(Xn[j]).squeeze(1), yt[j]).backward()
            opt.step()
    return {"mu": mu, "sd": sd, "state": {k: v.clone() for k, v in net.state_dict().items()}}


def apply_mlp(models, X):
    out = []
    for m in models:
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], HIDDEN), torch.nn.GELU(),
                                  torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.GELU(), torch.nn.Linear(HIDDEN, 1))
        net.load_state_dict(m["state"])
        net.eval()
        with torch.no_grad():
            out.append(net((torch.as_tensor(X, dtype=torch.float32) - m["mu"]) / m["sd"]).squeeze(1).numpy())
    return np.mean(out, 0)


def fit_calibrator(kind, X, y):
    if kind == "logistic":
        return {"kind": kind, "p": fit_logistic(X, y)}
    return {"kind": kind, "models": [fit_mlp(X, y, s) for s in range(MLP_SEEDS)]}


def apply_calibrator(c, X):
    return apply_logistic(c["p"], X) if c["kind"] == "logistic" else apply_mlp(c["models"], X)


# ---------------------------------------------------------------- validation pairs
def all_pairs(users, rng, n_imp=300_000):
    iu = np.triu_indices(N_SENT, 1)
    ga = (users[:, None] * N_SENT + iu[0][None]).ravel()
    gb = (users[:, None] * N_SENT + iu[1][None]).ravel()
    u1, u2 = rng.integers(0, len(users), n_imp), rng.integers(0, len(users), n_imp)
    k = u1 != u2
    ia = users[u1[k]] * N_SENT + rng.integers(0, N_SENT, k.sum())
    ib = users[u2[k]] * N_SENT + rng.integers(0, N_SENT, k.sum())
    return np.r_[ga, ia], np.r_[gb, ib], np.r_[np.ones(len(ga)), np.zeros(len(ia))]


def protocol_pairs(trials, G, Q=10):
    """KVC protocol pairs at G enrolment sessions, user-major, then enrolment session, then 10 genuine + 20 impostor probes."""
    E, P, Uu = [], [], []
    for u in range(trials.n_users):
        for e in range(G):
            for q in range(Q):
                E.append(u * N_SENT + e); P.append(u * N_SENT + G + q); Uu.append(u)
            for j in range(trials.imp_users.shape[1]):
                E.append(u * N_SENT + e)
                P.append(trials.imp_users[u, j] * N_SENT + trials.imp_which[u, j] % Q + G); Uu.append(u)
    return np.array(E), np.array(P), np.array(Uu)


def protocol_metrics(logit, U, G, Q=10, n_imp=20):
    L = logit.reshape(U, G, Q + n_imp).mean(1)            # the server averages over the G enrolment sessions
    return _metrics(L[:, :Q], L[:, Q:])


def fit(a):
    runs = [r.strip() for r in a.runs.split(",")]
    corpus, _ = corpus_of(runs[0])
    trials = kvc_trials(corpus, "val", a.max_users or None, seed=0)
    U = trials.n_users
    for r in runs[1:]:                                     # every run must hold out the same validation users
        c2, _ = corpus_of(r)
        assert sorted(map(tuple, c2.splits["val"])) == sorted(map(tuple, corpus.splits["val"])), f"{r}: other val users"
    sess = [corpus.stores[si].session(s[0]) for si, _, s in trials.items]
    log_keys = np.log([max(len(x[0]), 1) for x in sess])
    speed = np.array([speed_of(x[1]) for x in sess])
    bs = np.array([bs_rate(x[0]) for x in sess])
    per_run = []
    for r in runs:
        per_run.append(run_session_features(
            r, lambda m, p: embed_items(m, corpus, trials.items, p, 512, torch.device(a.device), 512), a.device))
        print(f"embedded {r}", flush=True)
    grids = [[1.0]] if len(runs) == 1 else [[float(x) for x in w.split(":")] for w in a.weights.split(",")]
    rng = np.random.default_rng(0)
    halves = [np.arange(U)[np.arange(U) % 2 == k] for k in (0, 1)]
    train_pairs = [all_pairs(h, rng) for h in halves]
    prot = {G: protocol_pairs(trials, G) for G in (1, 5)}
    results, best = [], None
    for w in grids:
        w = list(np.asarray(w) / np.sum(w))
        for variant in ("logistic", "mlp", "mlp+bs"):
            kind = variant.split("+")[0]
            emb, q = fuse(per_run, w, log_keys, speed, bs if variant.endswith("+bs") else None)
            logits = {G: np.zeros(len(prot[G][0])) for G in prot}
            for k in (0, 1):                               # fit on one half's pairs, score the other half's protocol
                ia, ib, y = train_pairs[1 - k]
                c = fit_calibrator(kind, pair_feats(emb, q, ia, ib), y)
                for G, (E, P, Uu) in prot.items():
                    te = (Uu % 2) == k
                    logits[G][te] = apply_calibrator(c, pair_feats(emb, q, E[te], P[te]))
            row = {"weights": w, "calibrator": kind, "variant": variant}
            for G in prot:
                m = protocol_metrics(logits[G], U, G)
                row[f"G{G}"] = {k: m[k] for k in ("global_eer", "per_subject_eer", "fnmr@fmr1%", "auc")}
            results.append(row)
            print(f"w={np.round(w, 2).tolist()} {variant:8s} G1 global {100 * row['G1']['global_eer']:.3f} "
                  f"per-subj {100 * row['G1']['per_subject_eer']:.3f} | G5 global {100 * row['G5']['global_eer']:.3f} "
                  f"per-subj {100 * row['G5']['per_subject_eer']:.3f}", flush=True)
            if best is None or row["G1"]["global_eer"] < best["G1"]["global_eer"]:
                best = row
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # refit the chosen calibrator on every validation user
    use_bs = best.get("variant", "").endswith("+bs")
    emb, q = fuse(per_run, best["weights"], log_keys, speed, bs if use_bs else None)
    ia, ib, y = all_pairs(np.arange(U), rng)
    calib = fit_calibrator(best["calibrator"], pair_feats(emb, q, ia, ib), y)
    torch.save({"runs": runs, "weights": best["weights"], "calibrator": calib, "bs": use_bs}, out / "final.pt")
    dump_json({"runs": runs, "n_val_users": U, "chosen": best, "all": results}, out / "final_val.json")
    print(f"chosen: weights {np.round(best['weights'], 3).tolist()} {best['variant']} -> {out}")


def predict(a):
    from kvc_predict import load_samples
    from keyembed.data.sources.kvc import read_comparisons
    from keyembed.infer import TypingEncoder

    spec = torch.load(resolve(a.dir) / "final.pt", map_location="cpu", weights_only=False)
    ids, samples = load_samples(a.sessions)
    log_keys = np.log([max(len(s[0][0]), 1) for s in samples])
    speed = np.array([speed_of(s[0][1]) for s in samples])
    per_run = []
    for r in spec["runs"]:
        enc = TypingEncoder.from_run(r, device=a.device)
        per_run.append(run_session_features(
            r, lambda m, p: enc.embed(samples, keycode_scheme="js", raw=True, amp=True), a.device))
        del enc
        print(f"embedded {r}", flush=True)
    bs = np.array([bs_rate(s[0][0]) for s in samples]) if spec.get("bs") else None
    emb, q = fuse(per_run, spec["weights"], log_keys, speed, bs)
    index = {sid: j for j, sid in enumerate(map(str, ids))}
    pairs = read_comparisons(resolve(a.comparisons))
    ia = np.array([index[x] for x, _ in pairs])
    ib = np.array([index[y] for _, y in pairs])
    logit = apply_calibrator(spec["calibrator"], pair_feats(emb, q, ia, ib))   # symmetric features: one direction
    clipped = np.abs(logit) > LOGIT_RANGE
    if clipped.any():
        print(f"{clipped.sum()} of {len(logit)} log-odds beyond +-{LOGIT_RANGE:g} clipped")
    scores = np.clip(0.5 + logit / (2 * LOGIT_RANGE), 0.0, 1.0)
    out = resolve(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(str([round(float(x), 6) for x in scores]), encoding="utf-8")
    print(f"wrote {len(scores)} scores to {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--runs", required=True)
    f.add_argument("--weights", default="1:0,0.7:0.3,0.5:0.5,0.3:0.7,0:1", help="weight grid for 2+ runs")
    f.add_argument("--out", required=True)
    f.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    f.add_argument("--max-users", type=int, default=0, help="for a quick test only")
    p = sub.add_parser("predict")
    p.add_argument("--dir", required=True)
    p.add_argument("--sessions", required=True)
    p.add_argument("--comparisons", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    fit(a) if a.cmd == "fit" else predict(a)


if __name__ == "__main__":
    main()
