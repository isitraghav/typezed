"""Generic CSV/TSV keystroke logs -> store. Use it to bring in Buffalo, Clarkson II,
GREYC, BB-MAS or your own collection after converting them to one row per keystroke:

    user,session,keycode,press_ms,release_ms
    alice,0,72,1000.0,1080.5
    ...

``session`` should be one typed sentence / short text (sessions are ordered by
their first press time). Column names are configurable.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..keyboard import detect_scheme, normalize_keycodes


def read_csv_users(path: str | Path, cols: dict[str, str] | None = None, delimiter: str = ",",
                   keycode_scheme: str = "auto", min_events: int = 5):
    cols = {"user": "user", "session": "session", "keycode": "keycode", "press": "press_ms",
            "release": "release_ms", **(cols or {})}
    data: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter=delimiter):
            try:
                data[row[cols["user"]]][row[cols["session"]]].append(
                    (int(float(row[cols["keycode"]])), float(row[cols["press"]]), float(row[cols["release"]])))
            except (ValueError, KeyError):
                continue
    if keycode_scheme == "auto":
        sample = [c for sess in list(data.values())[:200] for ev in sess.values() for c, _, _ in ev]
        keycode_scheme = detect_scheme(np.asarray(sample)) if sample else "js"
    for user, sessions in data.items():
        conv = []
        # integer session ids (tools/collect.html) give the true order; clocks such as
        # performance.now() restart on page reload, so press time is not reliable then
        numeric = all(_is_int(s) for s in sessions)
        for sid, ev in sessions.items():
            a = np.asarray(ev, dtype=np.float64)
            ok = a[:, 2] >= a[:, 1]
            a = a[ok]
            if a.shape[0] < min_events:
                continue
            order = np.argsort(a[:, 1], kind="stable")
            a = a[order]
            key = int(float(sid)) if numeric else a[0, 1]
            conv.append((key, normalize_keycodes(a[:, 0].astype(np.int64), keycode_scheme), a[:, 1], a[:, 2]))
        conv.sort(key=lambda x: x[0])
        yield user, [(k, p, r) for _, k, p, r in conv], keycode_scheme


def _is_int(s: str) -> bool:
    try:
        return float(s) == int(float(s))
    except ValueError:
        return False
