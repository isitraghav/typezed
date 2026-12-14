"""Raw-timing augmentations aimed at cross-device / cross-browser generalisation.

Applied per segment, before featurisation:
  * event drop   - lost key events in logging
  * tempo        - global speed change (fatigue, keyboard, day-to-day drift)
  * jitter       - Gaussian timestamp noise (event-loop / polling noise)
  * quantise     - coarse timers (browsers expose 1 ms, 8.33 ms, 16.67 ms ... resolution)
Key dropout (replacing key ids by MASK) happens after featurisation in the dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class AugmentConfig:
    enabled: bool = True
    event_drop: float = 0.02
    p_tempo: float = 0.8
    tempo: tuple[float, float] = (0.85, 1.18)
    p_jitter: float = 0.8
    jitter_ms: float = 4.0
    p_quantize: float = 0.3
    quantize_ms: tuple[float, ...] = field(default_factory=lambda: (1.0, 2.0, 8.33, 16.67))
    key_dropout: float = 0.1

    @classmethod
    def from_dict(cls, d: dict | None) -> "AugmentConfig":
        d = dict(d or {})
        for k in ("tempo", "quantize_ms"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


def augment_segment(keys, press, release, rng: np.random.Generator, cfg: AugmentConfig):
    if not cfg.enabled:
        return keys, press, release
    n = keys.shape[0]
    if cfg.event_drop > 0 and n > 8:
        keep = rng.random(n) >= cfg.event_drop
        if keep.sum() >= 4:
            keys, press, release = keys[keep], press[keep], release[keep]
    if press.size:  # re-anchor at the first remaining press (scaling is about this origin)
        origin = press.min()
        press, release = press - origin, release - origin
    if rng.random() < cfg.p_tempo:
        lo, hi = np.log(cfg.tempo[0]), np.log(cfg.tempo[1])
        s = float(np.exp(rng.uniform(lo, hi)))
        press, release = press * s, release * s
    if rng.random() < cfg.p_jitter and cfg.jitter_ms > 0:
        sigma = rng.uniform(0.0, cfg.jitter_ms)
        press = press + rng.normal(0.0, sigma, press.shape)
        release = release + rng.normal(0.0, sigma, release.shape)
    if rng.random() < cfg.p_quantize and cfg.quantize_ms:
        q = float(rng.choice(cfg.quantize_ms))
        off = rng.uniform(0.0, q)
        press = np.floor((press + off) / q) * q
        release = np.floor((release + off) / q) * q
    release = np.maximum(release, press)
    order = np.argsort(press, kind="stable")
    return keys[order], press[order], release[order]
