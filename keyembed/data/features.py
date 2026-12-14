"""Per-keystroke features.

For a sample made of one or more segments (typed sentences) we compute, per
keystroke i (sorted by press time):

  ht  hold time            release_i - press_i
  pp  press -> press       press_i   - press_{i-1}
  rp  release -> press     press_i   - release_{i-1}   (negative = key rollover)
  rr  release -> release   release_i - release_{i-1}

Times are compressed with a signed log, ``slog(x) = sign(x) * log1p(|x| / 10ms)``.

Residual timings (r_ht, r_pp, r_rp) subtract what an average typist does for
the same key context, estimated by a smoothed bigram ``TimingPrior`` fit on
training users. This removes much of the "what was typed" signal and keeps
"how it was typed" (cf. the synthetic timing features of Type2Branch).

Flags: seg_start (first key of a segment/crop - its latencies are zeroed),
rollover, mod_down (a modifier is held), is_back (Backspace/Delete).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from .keyboard import BACKSPACE_IDS, MODIFIER_IDS, PAD_ID, VOCAB_SIZE

CONT_COLS = ("ht", "pp", "rp", "rr", "r_ht", "r_pp", "r_rp", "seg_start", "rollover", "mod_down", "is_back")
N_CONT = len(CONT_COLS)
TIMING_COLS = (0, 1, 2, 3)            # slog timings (MTM pre-training targets)
HOLD_COLS = (0, 4)                    # depend only on keystroke i
LATENCY_COLS = (1, 2, 3, 5, 6, 8)     # depend on keystroke i-1 too (incl. rollover flag)
FLAG_COLS = (7, 8, 9, 10)

MAX_HOLD_MS = 2000.0
MAX_LAT_MS = 5000.0
SLOG_SCALE_MS = 10.0
FEATURE_SCALE = 0.5  # keeps slog values roughly in [-3, 3]


def slog(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x) / SLOG_SCALE_MS)


def raw_intervals(press: np.ndarray, release: np.ndarray, seg_start: np.ndarray):
    """ht, pp, rp, rr in ms (latencies are 0 where seg_start)."""
    n = press.shape[0]
    ht = np.clip(release - press, 0.0, MAX_HOLD_MS)
    pp = np.zeros(n)
    rp = np.zeros(n)
    rr = np.zeros(n)
    if n > 1:
        pp[1:] = press[1:] - press[:-1]
        rp[1:] = press[1:] - release[:-1]
        rr[1:] = release[1:] - release[:-1]
    pp[seg_start] = 0.0
    rp[seg_start] = 0.0
    rr[seg_start] = 0.0
    pp = np.clip(pp, 0.0, MAX_LAT_MS)
    rp = np.clip(rp, -MAX_LAT_MS, MAX_LAT_MS)
    rr = np.clip(rr, -MAX_LAT_MS, MAX_LAT_MS)
    return ht, pp, rp, rr


def segment_starts(seg_id: np.ndarray) -> np.ndarray:
    start = np.ones(seg_id.shape[0], dtype=bool)
    if seg_id.shape[0] > 1:
        start[1:] = seg_id[1:] != seg_id[:-1]
    return start


def previous_keys(keys: np.ndarray, seg_start: np.ndarray) -> np.ndarray:
    prev = np.empty_like(keys)
    if keys.shape[0]:
        prev[0] = PAD_ID
        prev[1:] = keys[:-1]
    prev[seg_start] = PAD_ID
    return prev


class TimingPrior:
    """Smoothed bigram model of population typing times (in slog space).

    ``E[prev, cur]`` = expected slog time of key ``cur`` after ``prev``.
    Backoff: bigram -> unigram(cur) -> global mean, with ``k`` pseudo-counts.
    Row ``prev = PAD`` holds the unigram estimate (used at segment starts).
    """

    NAMES = ("ht", "pp", "rp")

    def __init__(self, tables: dict[str, np.ndarray]):
        self.tables = {k: np.asarray(v, dtype=np.float32) for k, v in tables.items()}

    @classmethod
    def fit(cls, sessions: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]], k: float = 20.0) -> "TimingPrior":
        V = VOCAB_SIZE
        sums = {n: np.zeros((V, V)) for n in cls.NAMES}
        cnts = {n: np.zeros((V, V)) for n in cls.NAMES}
        for keys, press, release in sessions:
            if keys.shape[0] == 0:
                continue
            start = np.zeros(keys.shape[0], dtype=bool)
            start[0] = True
            ht, pp, rp, _ = raw_intervals(press, release, start)
            prev = previous_keys(keys, start)
            vals = {"ht": slog(ht), "pp": slog(pp), "rp": slog(rp)}
            for n in cls.NAMES:
                sel = slice(None) if n == "ht" else ~start  # latencies undefined at the start
                np.add.at(sums[n], (prev[sel], keys[sel]), vals[n][sel])
                np.add.at(cnts[n], (prev[sel], keys[sel]), 1.0)
        tables = {}
        for n in cls.NAMES:
            s_uni, c_uni = sums[n].sum(0), cnts[n].sum(0)
            g = s_uni.sum() / max(c_uni.sum(), 1.0)
            uni = (s_uni + k * g) / (c_uni + k)
            bi = (sums[n] + k * uni[None, :]) / (cnts[n] + k)
            bi[PAD_ID, :] = uni
            tables[n] = bi.astype(np.float32)
        return cls(tables)

    def expected(self, prev: np.ndarray, keys: np.ndarray) -> dict[str, np.ndarray]:
        return {n: self.tables[n][prev, keys] for n in self.NAMES}

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, **self.tables)

    @classmethod
    def load(cls, path: str | Path) -> "TimingPrior":
        with np.load(path) as z:
            return cls({n: z[n] for n in cls.NAMES})


def modifier_down(keys: np.ndarray, press: np.ndarray, release: np.ndarray, seg_id: np.ndarray) -> np.ndarray:
    is_mod = np.isin(keys, MODIFIER_IDS)
    if not is_mod.any():
        return np.zeros(keys.shape[0], dtype=bool)
    mp, mr, ms = press[is_mod], release[is_mod], seg_id[is_mod]
    held = (mp[None, :] < press[:, None]) & (press[:, None] < mr[None, :]) & (ms[None, :] == seg_id[:, None])
    return held.any(axis=1) & ~is_mod


def featurize(
    keys: np.ndarray,
    press: np.ndarray,
    release: np.ndarray,
    seg_id: np.ndarray,
    prior: TimingPrior | None,
) -> np.ndarray:
    """Return cont features [L, N_CONT] float32 for one (already cropped) sample."""
    n = keys.shape[0]
    start = segment_starts(seg_id)
    ht, pp, rp, rr = raw_intervals(press, release, start)
    s_ht, s_pp, s_rp, s_rr = slog(ht), slog(pp), slog(rp), slog(rr)
    out = np.zeros((n, N_CONT), dtype=np.float32)
    out[:, 0] = s_ht
    out[:, 1] = s_pp
    out[:, 2] = s_rp
    out[:, 3] = s_rr
    if prior is not None:
        e = prior.expected(previous_keys(keys, start), keys)
        out[:, 4] = s_ht - e["ht"]
        out[:, 5] = np.where(start, 0.0, s_pp - e["pp"])
        out[:, 6] = np.where(start, 0.0, s_rp - e["rp"])
    out[:, :7] *= FEATURE_SCALE
    out[:, 7] = start
    out[:, 8] = (rp < 0) & ~start
    out[:, 9] = modifier_down(keys, press, release, seg_id)
    out[:, 10] = np.isin(keys, BACKSPACE_IDS)
    return out


def concat_segments(segments: list[tuple[np.ndarray, np.ndarray, np.ndarray]]):
    """Concatenate segments; times stay relative to each segment's start."""
    keys = np.concatenate([s[0] for s in segments])
    press = np.concatenate([s[1] for s in segments])
    release = np.concatenate([s[2] for s in segments])
    seg_id = np.concatenate([np.full(s[0].shape[0], i, dtype=np.int64) for i, s in enumerate(segments)])
    return keys, press, release, seg_id
