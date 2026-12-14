"""KVC (Keystroke Verification Challenge) data.

Format (from the official kick-start code, github.com/gstrag/Keystroke-Verification-Challenge):
  *_dev_set.npy        pickled dict  {user_id: {session_id: array[n, >=3]}}
  *_test_sessions.npy  pickled dict  {anonymised_session_id: array[n, >=3]}
  *_comparisons.txt    one line, a Python list of (session_a, session_b) pairs
  columns              0 = press time, 1 = release time, 2 = key code (site: "ASCII code")
Predictions: one line, a Python list of scores (higher = same subject), in
comparison order, named desktop_predictions.txt / mobile_predictions.txt.

Time units and key-code scheme are auto-detected (and reported) because the
public docs do not pin them down.
"""

from __future__ import annotations

import ast
import pickle
from pathlib import Path

import numpy as np

from ..keyboard import detect_scheme, normalize_keycodes


_SAFE_GLOBALS = {
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
}


class _ArrayOnlyUnpickler(pickle.Unpickler):
    """Unpickles numpy arrays, scalars, dicts, lists, tuples and strings only. A pickle can run
    arbitrary code when loaded; this refuses every other global, so a tampered file fails
    instead of executing."""

    def find_class(self, module, name):
        if (module, name) in _SAFE_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a KVC file")


def load_pickled_dict(path: str | Path) -> dict:
    """The official files are .npy object arrays holding a pickled dict; read them with the
    restricted unpickler above instead of np.load(allow_pickle=True)."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        _, _, dtype = read_header(f)
        if not dtype.hasobject:
            raise ValueError(f"{path}: expected a pickled object array, got dtype {dtype}")
        arr = _ArrayOnlyUnpickler(f).load()
    return arr.item() if isinstance(arr, np.ndarray) else arr


def time_scale_to_ms(sample_arrays: list[np.ndarray]) -> float:
    holds = np.concatenate([a[:, 1].astype(np.float64) - a[:, 0].astype(np.float64) for a in sample_arrays if len(a)])
    med = float(np.median(holds[holds > 0])) if np.any(holds > 0) else 100.0
    if med < 5.0:          # seconds
        return 1000.0
    if med > 5000.0:       # microseconds
        return 1e-3
    return 1.0             # milliseconds


def detect(dev: dict, n_users: int = 500) -> tuple[str, float]:
    arrays, codes = [], []
    for u in list(dev)[:n_users]:
        for a in dev[u].values():
            a = np.asarray(a)
            if a.ndim == 2 and a.shape[1] >= 3:
                arrays.append(a)
                codes.append(a[:, 2])
    return detect_scheme(np.concatenate(codes)), time_scale_to_ms(arrays)


def convert_session(a: np.ndarray, scheme: str, scale: float):
    a = np.asarray(a, dtype=np.float64)
    press, release = a[:, 0] * scale, a[:, 1] * scale
    keys = normalize_keycodes(a[:, 2].astype(np.int64), scheme)
    ok = np.isfinite(press) & np.isfinite(release) & (release >= press)
    keys, press, release = keys[ok], press[ok], release[ok]
    order = np.argsort(press, kind="stable")
    return keys[order], press[order], release[order]


def iter_dev_users(dev: dict, scheme: str, scale: float, min_events: int = 5):
    for user, sessions in dev.items():
        conv = []
        for sid in sorted(sessions, key=lambda s: str(s)):
            k, p, r = convert_session(sessions[sid], scheme, scale)
            if k.size >= min_events:
                conv.append((float(p.min()), k, p, r))
        conv.sort(key=lambda x: x[0])  # chronological when timestamps are absolute
        yield str(user), [(k, p, r) for _, k, p, r in conv]


def read_comparisons(path: str | Path) -> list[tuple[str, str]]:
    text = Path(path).read_text(encoding="utf-8").strip()
    pairs = ast.literal_eval(text)  # safe literal parsing (the official script uses eval)
    return [(str(a), str(b)) for a, b in pairs]
