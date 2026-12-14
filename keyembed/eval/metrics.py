"""Biometric verification metrics (higher score = more likely the same person)."""

from __future__ import annotations

import numpy as np


def det_curve(genuine: np.ndarray, impostor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FMR (false match rate) and FNMR (false non-match rate) at every threshold.

    Points are ordered by decreasing threshold, starting at (FMR=0, FNMR=1).
    """
    genuine = np.asarray(genuine, dtype=np.float64).ravel()
    impostor = np.asarray(impostor, dtype=np.float64).ravel()
    scores = np.concatenate([genuine, impostor])
    labels = np.concatenate([np.ones(genuine.size), np.zeros(impostor.size)])
    order = np.argsort(-scores, kind="mergesort")
    scores, labels = scores[order], labels[order]
    tp = np.cumsum(labels)
    fp = np.cumsum(1.0 - labels)
    last_of_value = np.r_[np.nonzero(np.diff(scores))[0], scores.size - 1]
    tp, fp = tp[last_of_value], fp[last_of_value]
    fmr = np.r_[0.0, fp / max(impostor.size, 1)]
    fnmr = np.r_[1.0, 1.0 - tp / max(genuine.size, 1)]
    return fmr, fnmr


def eer(genuine, impostor) -> float:
    if len(genuine) == 0 or len(impostor) == 0:
        return float("nan")
    fmr, fnmr = det_curve(genuine, impostor)
    i = int(np.argmax(fmr >= fnmr))  # first point where the curves cross
    if i == 0:
        return float(fmr[0])
    d0 = fnmr[i - 1] - fmr[i - 1]
    d1 = fnmr[i] - fmr[i]
    t = d0 / (d0 - d1) if d0 != d1 else 0.0
    return float(fmr[i - 1] + t * (fmr[i] - fmr[i - 1]))


def fnmr_at_fmr(genuine, impostor, targets=(0.001, 0.01, 0.1)) -> dict[float, float]:
    fmr, fnmr = det_curve(genuine, impostor)
    return {t: float(fnmr[fmr <= t].min()) for t in targets}


def auc(genuine, impostor) -> float:
    """P(genuine > impostor) + 0.5 P(tie), via average ranks (Mann-Whitney U)."""
    g = np.asarray(genuine, dtype=np.float64).ravel()
    im = np.asarray(impostor, dtype=np.float64).ravel()
    if g.size == 0 or im.size == 0:
        return float("nan")
    scores = np.concatenate([g, im])
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    avg_rank = ends - (counts - 1) / 2.0  # 1-based average rank of each unique value
    ranks = avg_rank[inv]
    u = ranks[: g.size].sum() - g.size * (g.size + 1) / 2.0
    return float(u / (g.size * im.size))


def threshold_at_fmr(impostor, target: float) -> float:
    """Score threshold whose false match rate is ~target (accept if score >= threshold)."""
    imp = np.sort(np.asarray(impostor, dtype=np.float64).ravel())[::-1]
    if imp.size == 0:
        return float("nan")
    k = int(np.floor(target * imp.size))
    return float(imp[min(k, imp.size - 1)] + 1e-9)


def threshold_at_eer(genuine, impostor) -> float:
    g = np.asarray(genuine, dtype=np.float64).ravel()
    im = np.asarray(impostor, dtype=np.float64).ravel()
    if g.size == 0 or im.size == 0:
        return float("nan")
    lo, hi = float(min(g.min(), im.min())), float(max(g.max(), im.max()))
    for _ in range(60):  # FNMR(t) increases and FMR(t) decreases with t: bisection on the crossing
        t = 0.5 * (lo + hi)
        if (g < t).mean() < (im >= t).mean():
            lo = t
        else:
            hi = t
    return 0.5 * (lo + hi)


def verification_report(genuine, impostor) -> dict[str, float]:
    f = fnmr_at_fmr(genuine, impostor)
    return {
        "eer": eer(genuine, impostor),
        "threshold@eer": threshold_at_eer(genuine, impostor),
        "threshold@fmr1%": threshold_at_fmr(impostor, 0.01),
        "fnmr@fmr0.1%": f[0.001],
        "fnmr@fmr1%": f[0.01],
        "fnmr@fmr10%": f[0.1],
        "auc": auc(genuine, impostor),
        "n_genuine": int(np.size(genuine)),
        "n_impostor": int(np.size(impostor)),
    }
