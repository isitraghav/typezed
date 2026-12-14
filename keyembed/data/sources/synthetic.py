"""Synthetic typists, for smoke tests and pipeline checks without real data.

Each typist has a personal speed, hold-time profile, per-key approach speed,
a low-rank digraph signature, rollover habits, Shift timing and typo rate,
plus session-to-session drift. It is *not* a realistic benchmark - real
results must come from real datasets.
"""

from __future__ import annotations

import numpy as np

from ..keyboard import SHIFT, VOCAB_SIZE, layout_table

WORDS = (
    "the of and to in is you that it he was for on are as with his they at be this have from or one had by "
    "word but not what all were we when your can said there use an each which she do how their if will up "
    "other about out many then them these so some her would make like him into time has look two more write "
    "go see number no way could people my than first water been call who oil its now find long down day did "
    "get come made may part over new sound take only little work know place year live me back give most very "
    "after thing our just name good sentence man think say great where help through much before line right"
).split()

_CHAR_KEY = {" ": 32, ".": 190, ",": 188}


def make_sentence(rng: np.random.Generator) -> str:
    words = [WORDS[i] for i in rng.integers(0, len(WORDS), size=int(rng.integers(6, 11)))]
    s = " ".join(words)
    if rng.random() < 0.3:
        k = int(rng.integers(1, len(words) - 1))
        words[k] += ","
        s = " ".join(words)
    return s[0].upper() + s[1:] + "."


def char_key(ch: str) -> tuple[int, bool]:
    if ch.isalpha():
        return ord(ch.upper()), ch.isupper()
    return _CHAR_KEY.get(ch, 32), False


class SyntheticTypist:
    def __init__(self, rng: np.random.Generator, domain_shift: float = 0.0):
        self.layout = layout_table()
        self.speed = float(np.exp(rng.normal(0.0, 0.3)))             # flight-time multiplier
        self.hold = 95.0 * float(np.exp(rng.normal(0.0, 0.2))) * (1.0 + domain_shift)
        self.key_hold = np.exp(rng.normal(0.0, 0.15, VOCAB_SIZE))
        self.approach = np.exp(rng.normal(0.0, 0.18, VOCAB_SIZE))
        self.u = rng.normal(0.0, 0.15, (VOCAB_SIZE, 2))
        self.v = rng.normal(0.0, 0.15, (VOCAB_SIZE, 2))
        self.noise = float(rng.uniform(0.15, 0.35))
        self.alt_bonus = float(rng.uniform(0.7, 0.95))              # hand alternation speed-up
        self.typo_rate = float(rng.uniform(0.0, 0.04))
        self.shift_lead = float(rng.uniform(50.0, 160.0))
        self.shift_lag = float(rng.uniform(10.0, 90.0))
        self.space_pause = float(np.exp(rng.normal(0.0, 0.25)))

    def _flight(self, prev: int, cur: int, rng, session_speed: float) -> float:
        lp, lc = self.layout[prev], self.layout[cur]
        dist = float(np.hypot((lp[0] - lc[0]) * 22.0, (lp[1] - lc[1]) * 4.5))
        same_hand = lp[2] != 0 and lp[2] == lc[2]
        f = 140.0 * (1.0 + 0.08 * dist) * (1.0 if same_hand else self.alt_bonus)
        if cur == 32 or prev == 32:
            f *= self.space_pause
        f *= self.speed * session_speed * self.approach[cur] * np.exp(self.u[prev] @ self.v[cur])
        return float(f * np.exp(rng.normal(0.0, self.noise)))

    def type_text(self, text: str, rng: np.random.Generator):
        session_speed = float(np.exp(rng.normal(0.0, 0.08)))
        keys, press, release = [], [], []
        t, prev = 0.0, 32
        for ch in text:
            code, shifted = char_key(ch)
            if rng.random() < self.typo_rate and ch.isalpha():
                wrong = int(rng.integers(65, 91))
                t += self._flight(prev, wrong, rng, session_speed)
                h = self.hold * self.key_hold[wrong] * np.exp(rng.normal(0, self.noise * 0.6))
                keys.append(wrong); press.append(t); release.append(t + h)
                t += self._flight(wrong, 8, rng, session_speed) * 1.6
                h = self.hold * self.key_hold[8] * np.exp(rng.normal(0, self.noise * 0.6))
                keys.append(8); press.append(t); release.append(t + h)
                prev = 8
            t += self._flight(prev, code, rng, session_speed)
            h = self.hold * self.key_hold[code] * np.exp(rng.normal(0, self.noise * 0.6))
            if shifted:
                keys.append(SHIFT); press.append(t - self.shift_lead); release.append(t + h + self.shift_lag)
            keys.append(code); press.append(t); release.append(t + h)
            prev = code
        keys, press, release = np.array(keys), np.array(press), np.array(release)
        order = np.argsort(press, kind="stable")
        keys, press, release = keys[order], press[order], release[order]
        t0 = press.min()
        return keys, press - t0, release - t0


def generate(n_users: int, sessions_per_user: int, seed: int = 0, domain_shift: float = 0.0):
    """Yield (user_id, sessions) with sessions = [(keys, press_ms, release_ms), ...]."""
    rng = np.random.default_rng(seed)
    for u in range(n_users):
        typist = SyntheticTypist(rng, domain_shift)
        sessions = [typist.type_text(make_sentence(rng), rng) for _ in range(sessions_per_user)]
        yield f"syn{seed}_{u:05d}", sessions
