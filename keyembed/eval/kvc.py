"""KVC-onGoing-style verification with G enrolment samples (the protocol of the KVC
desktop tables in Type2Branch and EERLoss), on any split of our users.

* Every user needs 15 one-sentence samples. The first G are enrolment, the next
  Q = min(10, 15 - G) are genuine probes.
* A probe's score is its similarity to each enrolment sample, averaged over the G samples.
* 20 impostor scores per user: 10 from users of the same gender and KVC age group
  (10-13, 14-17, 18-26, 27-35, 36-44, 45-79), 10 from users of a different gender AND a
  different age group; each impostor contributes one of its probe sentences.
* Reported per G: global EER (one threshold for everyone), mean per-subject EER (one
  threshold per subject over its genuine + 20 impostor scores), FNMR at 1% FMR, AUC and
  per-subject rank-1 (share of genuine probes scoring above all 20 impostors).

Users, sentences and impostors depend only on the split and the seed, so every model is
scored on the same trials. ``scripts/kvc_compare.py`` runs it on the 15k test users,
``scripts/fewshot_val.py`` on the validation users (model selection).

Optional score normalisation (``norm``) uses a cohort of single sentences from training
users: ``znorm`` standardises each score by the enrolment sample's top-k cohort scores,
``tnorm`` by the probe's, ``asnorm`` averages both (adaptive symmetric normalisation).
Each enrolment-sample score is normalised before the average over the G samples.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..data.dataset import Corpus
from .metrics import eer, verification_report
from .protocol import similarity

GS = (1, 2, 5, 7, 10)
N_SENT = 15
KVC_AGE = [(10, 13), (14, 17), (18, 26), (27, 35), (36, 44), (45, 79)]
NORMS = ("none", "znorm", "tnorm", "asnorm")


def kvc_age_group(meta) -> int:
    try:
        age = int(float(meta.get("AGE", "")))
    except ValueError:
        return -1
    for i, (lo, hi) in enumerate(KVC_AGE):
        if lo <= age <= hi:
            return i
    return -1


def kvc_impostors(gender, age, rng, n_sim=10, n_dis=10):
    """[U, 20] impostor user indices: 10 same gender+age group, 10 different gender AND age group."""
    U = len(gender)
    out = np.empty((U, n_sim + n_dis), dtype=np.int64)
    key = np.array([f"{g}|{a}" for g, a in zip(gender, age)])
    members = {k: np.nonzero(key == k)[0] for k in set(key)}
    stats = {"sim_fallback": 0, "dis_fallback": 0}
    for u in range(U):
        same = members[key[u]]
        same = same[same != u]
        if same.size >= n_sim:
            sim = rng.choice(same, n_sim, replace=False)
        else:   # tiny group: top up with random users
            stats["sim_fallback"] += 1
            pool = np.setdiff1d(np.arange(U), np.r_[same, u])
            sim = np.r_[same, rng.choice(pool, n_sim - same.size, replace=False)]
        dis_pool = np.nonzero((gender != gender[u]) & (age != age[u]))[0]
        if dis_pool.size >= n_dis:
            dis = rng.choice(dis_pool, n_dis, replace=False)
        else:
            stats["dis_fallback"] += 1
            dis = rng.choice(np.setdiff1d(np.arange(U), np.r_[sim, u]), n_dis, replace=False)
        out[u] = np.r_[sim, dis]
    return out, stats


@dataclass
class KVCTrials:
    split: str
    users: list            # [(store, user)]
    items: list            # (store, user, (session,)) for N_SENT sentences of every user, user-major
    imp_users: np.ndarray  # [U, 20] impostor user index
    imp_which: np.ndarray  # [U, 20] which of the impostor's probes (mod Q)
    fallbacks: dict = field(default_factory=dict)

    @property
    def n_users(self) -> int:
        return len(self.users)


def kvc_trials(corpus: Corpus, split: str = "test", max_users: int | None = None, seed: int = 0) -> KVCTrials:
    """Fixed users, sentences and impostors (the random draws are those of the original
    scripts/kvc_compare.py, so test numbers stay comparable with runs/kvc_compare.md)."""
    spu = [s.sessions_per_user() for s in corpus.stores]
    users = [(int(si), int(u)) for si, u in corpus.splits[split] if spu[si][u] >= N_SENT]
    rng = np.random.default_rng(seed)
    if max_users and len(users) > max_users:
        users = [users[i] for i in np.sort(rng.choice(len(users), max_users, replace=False))]
    meta = [corpus.stores[si].user_meta[u] for si, u in users]
    gender = np.array([str(m.get("GENDER", "?")).lower() for m in meta])
    age = np.array([kvc_age_group(m) for m in meta])
    imp_users, fb = kvc_impostors(gender, age, rng)
    imp_which = rng.integers(0, 10, size=imp_users.shape)
    items = [(si, u, (int(s),)) for si, u in users for s in corpus.user_sessions(si, u)[:N_SENT]]
    return KVCTrials(split, users, items, imp_users, imp_which, fb)


def cohort_items(corpus: Corpus, n_users: int = 10000, seed: int = 0) -> list:
    """One random sentence from each of n_users training users (score-normalisation cohort)."""
    tr = corpus.splits["train"]
    rng = np.random.default_rng(seed)
    out = []
    for j in rng.choice(len(tr), size=min(n_users, len(tr)), replace=False):
        si, u = (int(v) for v in tr[j])
        sess = corpus.user_sessions(si, u)
        out.append((si, u, (int(rng.choice(sess)),)))
    return out


@torch.no_grad()
def cohort_stats(x: torch.Tensor, cohort: torch.Tensor, metric: str, k: int, chunk: int = 2048):
    """Mean / std of the top-k cohort similarities of every vector in x [..., D]."""
    lead = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1])
    k = min(k, cohort.shape[0])
    mus, sds = [], []
    for a in range(0, flat.shape[0], chunk):
        top = similarity(flat[a:a + chunk], cohort, metric).topk(k, dim=-1).values
        mus.append(top.mean(-1))
        sds.append(top.std(-1).clamp_min(1e-4))
    return torch.cat(mus).view(lead), torch.cat(sds).view(lead)


def score_all(emb, G, imp_users, imp_which, metric, norm="none", stats=None):
    """emb [U, 15, D] -> genuine [U, Q], impostor [U, 20]; scores averaged over the G enrolment samples.
    ``stats`` = (mu, sd), each [U, 15], the cohort statistics of every sentence (for ``norm``)."""
    Q = min(10, N_SENT - G)
    iu = torch.as_tensor(imp_users, device=emb.device)
    iw = torch.as_tensor(imp_which % Q, device=emb.device) + G
    enr, prb = emb[:, :G], emb[:, G:G + Q]
    ip = emb[iu, iw]                                                  # [U, 20, D]
    gen = similarity(prb, enr, metric)                                # [U, Q, G]
    imp = similarity(ip, enr, metric)                                 # [U, 20, G]
    if norm != "none":
        mu, sd = stats
        z_e = lambda s: (s - mu[:, None, :G]) / sd[:, None, :G]       # noqa: E731
        if norm in ("tnorm", "asnorm"):
            t_g = (gen - mu[:, G:G + Q, None]) / sd[:, G:G + Q, None]
            t_i = (imp - mu[iu, iw][..., None]) / sd[iu, iw][..., None]
        if norm == "znorm":
            gen, imp = z_e(gen), z_e(imp)
        elif norm == "tnorm":
            gen, imp = t_g, t_i
        elif norm == "asnorm":
            gen, imp = 0.5 * (z_e(gen) + t_g), 0.5 * (z_e(imp) + t_i)
        else:
            raise ValueError(norm)
    return gen.mean(-1).cpu().numpy(), imp.mean(-1).cpu().numpy()


# ----------------------------------------------------------------------------
# quality-aware score calibration
# ----------------------------------------------------------------------------
# At G = 1-2 most global-EER errors come from genuine scores, not impostor scores: short
# sentences and some typists give low genuine similarity, while impostor scores stay near
# 0 whatever the sample (validation users, baseline: genuine mean 0.58 for 17-32 keys vs
# 0.68 for 66+; impostor mean 0.01 for both). One global threshold then rejects them.
# A per-G logistic calibration of the score with per-sample quality measures (as the
# "quality measure functions" of speaker-verification challenges) lets the threshold
# move with sample quality. Quality measures of a sentence: log keystroke count, norm of
# the embedding before L2 normalisation, log median press-to-press interval (speed), and
# hubness (mean of its top-k cosine similarities to a cohort of training users).
# Trial features: score, enrolment quality (mean over the G samples), probe quality, and
# score x each quality measure. Fitted on users disjoint from the evaluated ones.

QUALITY = ("log_keys", "emb_norm", "log_speed", "hubness")


def quality_measures(sessions, raw_emb: torch.Tensor, cohort: torch.Tensor, topk: int = 200) -> np.ndarray:
    """Quality measures [N, 4] of one-sentence samples: ``sessions`` = list of (key_ids, press_ms)
    arrays, raw_emb [N, D] their un-normalised embeddings, cohort [C, D] L2-normalised."""
    keys, speed = [], []
    for k, pr in sessions:
        keys.append(max(np.asarray(k).shape[0], 1))
        d = np.diff(np.sort(np.asarray(pr, dtype=np.float64)))
        d = d[d > 0]
        speed.append(np.log(np.median(d) + 1.0) if d.size else 5.0)
    raw_emb = torch.as_tensor(raw_emb).float()
    x = torch.nn.functional.normalize(raw_emb, dim=-1).to(cohort.device)
    hub, _ = cohort_stats(x, cohort, "cosine", topk)
    return np.stack([np.log(keys), raw_emb.norm(dim=-1).cpu().numpy(), np.asarray(speed),
                     hub.cpu().numpy()], 1)


def sentence_quality(corpus: Corpus, items, raw_emb: torch.Tensor, cohort: torch.Tensor, topk: int = 200) -> np.ndarray:
    """quality_measures of one-sentence corpus items (store, user, (session,))."""
    sessions = [corpus.stores[si].session(sess[0])[:2] for si, _, sess in items]
    return quality_measures(sessions, raw_emb, cohort, topk)


def trial_features(emb, qual, G, imp_users, imp_which, metric="cosine"):
    """(genuine [U, Q, F], impostor [U, 20, F]) trial features for G enrolment samples.
    emb [U, 15, D]; qual [U, 15, M] quality measures of every sentence."""
    gen, imp = score_all(emb, G, imp_users, imp_which, metric)
    U = emb.shape[0]
    Q = min(10, N_SENT - G)
    iw = imp_which % Q + G
    q_enr = qual[:, :G].mean(1)                                       # [U, M]

    def build(s, q_probe):
        n = s.shape[1]
        qe = np.repeat(q_enr[:, None, :], n, 1)
        q = np.concatenate([qe, q_probe], -1)                         # [U, n, 2M]
        return np.concatenate([s[..., None], q, s[..., None] * q], -1)

    return build(gen, qual[:, G:G + Q]), build(imp, qual[imp_users, iw])


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> dict:
    """Class-balanced L2 logistic regression on standardised features (LBFGS, float64)."""
    Xt, yt = torch.tensor(X, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    mu, sd = Xt.mean(0), Xt.std(0).clamp_min(1e-9)
    Xn = (Xt - mu) / sd
    w = torch.zeros(X.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=500, line_search_fn="strong_wolfe")
    pos_w = (yt == 0).sum() / (yt == 1).sum().clamp_min(1)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xn @ w[1:] + w[0], yt, pos_weight=pos_w)
        loss = loss + l2 * (w[1:] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.detach().tolist()}


def apply_logistic(p: dict, X: np.ndarray) -> np.ndarray:
    mu, sd, w = np.asarray(p["mu"]), np.asarray(p["sd"]), np.asarray(p["w"])
    return ((X - mu) / sd) @ w[1:] + w[0]


def fit_calibration(emb, qual, trials: KVCTrials, gs=GS, users=None, metric="cosine") -> dict:
    """One logistic calibration per G, fitted on the trials of ``users`` (indices; all by default)."""
    out = {"features": list(QUALITY), "G": {}}
    for G in gs:
        fg, fi = trial_features(emb, qual, G, trials.imp_users, trials.imp_which, metric)
        sel = np.arange(fg.shape[0]) if users is None else np.asarray(users)
        X = np.concatenate([fg[sel].reshape(-1, fg.shape[-1]), fi[sel].reshape(-1, fi.shape[-1])])
        y = np.r_[np.ones(fg[sel].shape[0] * fg.shape[1]), np.zeros(fi[sel].shape[0] * fi.shape[1])]
        out["G"][int(G)] = fit_logistic(X, y)
    return out


def calibrated_scores(calib: dict, emb, qual, G, imp_users, imp_which, metric="cosine"):
    fg, fi = trial_features(emb, qual, G, imp_users, imp_which, metric)
    p = calib["G"][int(G)] if int(G) in calib["G"] else calib["G"][str(G)]
    return (apply_logistic(p, fg.reshape(-1, fg.shape[-1])).reshape(fg.shape[:2]),
            apply_logistic(p, fi.reshape(-1, fi.shape[-1])).reshape(fi.shape[:2]))


def pair_features(s: np.ndarray, q_enr: np.ndarray, q_probe: np.ndarray) -> np.ndarray:
    """Features of single comparisons (the G = 1 layout of trial_features): score s [...],
    quality of the enrolment sample q_enr [..., M] and of the probe q_probe [..., M]."""
    q = np.concatenate([q_enr, q_probe], -1)
    return np.concatenate([s[..., None], q, s[..., None] * q], -1)


def pair_calibrated_scores(calib: dict, emb, qual, G, imp_users, imp_which, metric="cosine"):
    """What a pairwise submission gives (KVC-onGoing scores one (session, session) pair per line and
    aggregates over enrolment sessions itself): every probe-vs-enrolment-sample pair is calibrated
    with the G = 1 model, then the calibrated scores are averaged over the G samples."""
    p = calib["G"][1] if 1 in calib["G"] else calib["G"]["1"]
    Q = min(10, N_SENT - G)
    iu = torch.as_tensor(imp_users, device=emb.device)
    iw_np = imp_which % Q + G
    iw = torch.as_tensor(iw_np, device=emb.device)
    enr = emb[:, :G]
    sg = similarity(emb[:, G:G + Q], enr, metric).cpu().numpy()      # [U, Q, G]
    si = similarity(emb[iu, iw], enr, metric).cpu().numpy()          # [U, 20, G]
    qe = qual[:, None, :G, :]                                         # [U, 1, G, M]

    def calib_mean(s, qp):                                            # qp [U, n, M]
        X = pair_features(s, np.broadcast_to(qe, s.shape + (qual.shape[-1],)),
                          np.broadcast_to(qp[:, :, None, :], s.shape + (qual.shape[-1],)))
        return apply_logistic(p, X.reshape(-1, X.shape[-1])).reshape(s.shape).mean(-1)

    return calib_mean(sg, qual[:, G:G + Q]), calib_mean(si, qual[imp_users, iw_np])


def crossfit_scores(emb, qual, trials: KVCTrials, G, folds: int = 2, metric="cosine", pairwise: bool = False):
    """Out-of-fold calibrated scores: users split by index mod ``folds``; each fold is scored by a
    calibration fitted on the other folds (for model selection on one set of users). ``pairwise``:
    the G = 1 calibration applied to every pair, then averaged (see pair_calibrated_scores)."""
    U = emb.shape[0]
    fold = np.arange(U) % folds
    g = i = None
    for k in range(folds):
        fit_g = 1 if pairwise else G
        cal = fit_calibration(emb, qual, trials, (fit_g,), users=np.nonzero(fold != k)[0], metric=metric)
        score = pair_calibrated_scores if pairwise else calibrated_scores
        gk, ik = score(cal, emb, qual, G, trials.imp_users, trials.imp_which, metric)
        if g is None:
            g, i = np.zeros_like(gk), np.zeros_like(ik)
        g[fold == k], i[fold == k] = gk[fold == k], ik[fold == k]
    return g, i


def _metrics(g: np.ndarray, i: np.ndarray) -> dict:
    U = g.shape[0]
    rep = verification_report(g.ravel(), i.ravel())
    return {
        "global_eer": rep["eer"], "fnmr@fmr1%": rep.get("fnmr@fmr1%"), "auc": rep.get("auc"),
        "per_subject_eer": float(np.nanmean([eer(g[u], i[u]) for u in range(U)])),
        "rank1_per_subject": float(np.mean((g > i.max(1, keepdims=True)).mean(1))),
        "n_genuine": int(g.size), "n_impostor": int(i.size),
    }


def kvc_report_calibrated(emb, qual, trials: KVCTrials, gs=GS, calib: dict | None = None, folds: int = 2,
                          metric="cosine", pairwise: bool = False) -> dict:
    """Metrics per G with quality-aware calibration: ``calib`` fitted elsewhere (e.g. on validation
    users, applied to test users), or, if None, cross-fitted over ``folds`` folds of these users.
    ``pairwise``: G = 1 calibration per pair, averaged over the G enrolment samples."""
    out = {}
    for G in gs:
        if calib is None:
            g, i = crossfit_scores(emb, qual, trials, G, folds, metric, pairwise)
        elif pairwise:
            g, i = pair_calibrated_scores(calib, emb, qual, G, trials.imp_users, trials.imp_which, metric)
        else:
            g, i = calibrated_scores(calib, emb, qual, G, trials.imp_users, trials.imp_which, metric)
        out[G] = _metrics(g, i)
    return out


def kvc_report(emb: torch.Tensor, trials: KVCTrials, metric: str = "cosine", gs=GS, norm: str = "none",
               stats=None) -> dict:
    """Metrics per G for embeddings emb [U, 15, D] (L2-normalised for cosine)."""
    out = {}
    for G in gs:
        g, i = score_all(emb, G, trials.imp_users, trials.imp_which, metric, norm, stats)
        out[G] = _metrics(g, i)
    return out
