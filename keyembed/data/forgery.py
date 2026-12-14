"""Synthetic keystroke forgeries for training (hard negatives / liveness).

Same idea as the attack families in Gonzalez et al. (2022), implemented here from
their description and generated from *training* users only, so the public liveness
dataset stays an unseen-attack test set:

  the attacker knows the victim's text (the key sequence) and a timing profile
  built from some of the victim's other typing, and synthesises each keystroke's
  hold time and press-to-press latency from that profile.

Synthesisers (all in log-ms):
  uniform         uniform between the min and max of the matching profile values
  average         the mean of the matching values (no randomness)
  gaussian        a normal fitted to the matching values
  histogram       resample one of the matching values (empirical distribution)
  drift_histogram histogram plus a slow random tempo drift (AR(1)), our stand-in
                  for a non-stationary model

"Matching" backs off: exact digraph (prev, key) -> same second key -> all values;
holds: same key -> all holds. Attacker knowledge: a population profile (another
user), or the first K keystrokes of the victim's other sentences.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SYNTHS = ("uniform", "average", "gaussian", "histogram", "drift_histogram")
_V = 257


@dataclass
class ForgeryConfig:
    enabled: bool = False
    frac: float = 0.5                     # share of batch users that get one forged sample
    synths: tuple = SYNTHS
    # attacker knowledge: "between" = another user's profile, int = K victim keystrokes, "all"
    knowledge: dict = field(default_factory=lambda: {"between": 0.2, 100: 0.2, 500: 0.3, "all": 0.3})

    @classmethod
    def from_dict(cls, d: dict | None) -> "ForgeryConfig":
        d = dict(d or {})
        if "knowledge" in d:
            d["knowledge"] = {(int(k) if str(k).isdigit() else k): float(v) for k, v in d["knowledge"].items()}
        if "synths" in d:
            d["synths"] = tuple(d["synths"])
        return cls(**d)


class _Table:
    """Values grouped by an integer code, for vectorised lookups."""

    def __init__(self, codes: np.ndarray, vals: np.ndarray):
        o = np.lexsort((vals, codes))
        self.codes, self.vals = codes[o], vals[o]
        self.cs = np.r_[0.0, np.cumsum(self.vals)]
        self.cs2 = np.r_[0.0, np.cumsum(self.vals ** 2)]

    def ranges(self, q: np.ndarray):
        lo = np.searchsorted(self.codes, q, "left")
        hi = np.searchsorted(self.codes, q, "right")
        return lo, hi


class TimingProfile:
    def __init__(self, sessions):
        hk, hv, dk, d2, dv = [], [], [], [], []
        for keys, press, release in sessions:
            if keys.size == 0:
                continue
            h = np.maximum(release - press, 1.0)
            hk.append(keys)
            hv.append(np.log(h))
            if keys.size > 1:
                dd = np.diff(press)
                ok = (dd > 0) & (dd < 5000)
                dk.append((keys[:-1] * _V + keys[1:])[ok])
                d2.append(keys[1:][ok])
                dv.append(np.log(dd[ok]))
        cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)  # noqa: E731
        hk, hv, dk, d2, dv = cat(hk, np.int64), cat(hv, np.float64), cat(dk, np.int64), cat(d2, np.int64), cat(dv, np.float64)
        if hv.size == 0:   # empty profile: fall back to typical values
            hk, hv = np.zeros(1, np.int64), np.log(np.array([100.0]))
        if dv.size == 0:
            dk, d2, dv = np.zeros(1, np.int64), np.zeros(1, np.int64), np.log(np.array([180.0]))
        self.hold = [_Table(hk, hv), _Table(np.zeros_like(hk), hv)]
        self.dd = [_Table(dk, dv), _Table(d2, dv), _Table(np.zeros_like(d2), dv)]

    @staticmethod
    def truncate(sessions, k: int, rng: np.random.Generator):
        """The first k keystrokes of the sessions in random order (attacker with partial knowledge)."""
        out, n = [], 0
        for i in rng.permutation(len(sessions)):
            keys, p, r = sessions[i]
            take = min(keys.size, k - n)
            if take <= 0:
                break
            out.append((keys[:take], p[:take], r[:take]))
            n += take
        return out


def _draw(levels: list[_Table], queries: list[np.ndarray], synth: str, rng: np.random.Generator) -> np.ndarray:
    """Per query, use the finest level with at least one value, then synthesise one log value."""
    n = queries[0].size
    out = np.empty(n)
    todo = np.ones(n, dtype=bool)
    for tab, q in zip(levels, queries):
        if not todo.any():
            break
        idx = np.flatnonzero(todo)
        lo, hi = tab.ranges(q[idx])
        has = hi > lo
        if not has.any():
            continue
        idx, lo, hi = idx[has], lo[has], hi[has]
        cnt = (hi - lo).astype(np.float64)
        if synth in ("histogram", "drift_histogram"):
            v = tab.vals[lo + np.floor(rng.random(idx.size) * cnt).astype(np.int64)]
        elif synth == "uniform":
            v = rng.uniform(tab.vals[lo], tab.vals[hi - 1])
        else:
            mean = (tab.cs[hi] - tab.cs[lo]) / cnt
            if synth == "average":
                v = mean
            else:  # gaussian
                var = np.maximum((tab.cs2[hi] - tab.cs2[lo]) / cnt - mean ** 2, 0.0)
                v = rng.normal(mean, np.maximum(np.sqrt(var), 0.05))
        out[idx] = v
        todo[idx] = False
    return out


def forge(keys: np.ndarray, profile: TimingProfile, synth: str, rng: np.random.Generator):
    """Synthetic (press_ms, release_ms) for the key sequence ``keys``."""
    n = keys.size
    keys = keys.astype(np.int64)
    lh = _draw(profile.hold, [keys, np.zeros(n, np.int64)], synth, rng)
    if n > 1:
        prev, cur = keys[:-1], keys[1:]
        ld = _draw(profile.dd, [prev * _V + cur, cur, np.zeros(n - 1, np.int64)], synth, rng)
    else:
        ld = np.zeros(0)
    if synth == "drift_histogram":   # slow multiplicative tempo drift
        z = np.zeros(n)
        eps = rng.normal(0.0, 0.04, n)
        for i in range(1, n):
            z[i] = 0.97 * z[i - 1] + eps[i]
        lh = lh + z
        ld = ld + z[1:]
    press = np.r_[0.0, np.cumsum(np.exp(ld))]
    release = press + np.exp(lh)
    return press, release
