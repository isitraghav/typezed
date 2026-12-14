"""Readers for public keystroke datasets used as zero-shot (never trained on) test sets.

Every reader yields ``(user_id, recordings, meta)``. ``recordings`` is a time-ordered
list of dicts, one per recording session / visit::

    {"name": str, "pieces": [(key_ids, press_ms, release_ms), ...], **info}

A *piece* is one uninterrupted stretch of typing (a screen, a text box). Its times
are only meaningful within the piece. ``window_recordings`` cuts pieces into
sentence-sized windows, which become the store's "sessions".

Datasets (all freely downloadable; see docs/DATASETS.md):
  cmu_laser    Killourhy & Maxion, LASER 2012: 20 typists x 4 sessions over 2 days,
               free composition and transcription, hold + key-down-key-down times.
  neuroqwerty  Giancardo et al., Sci. Rep. 2016 (PhysioNet): 85 Spanish typists
               (with/without Parkinson's), free typing on a Linux laptop; 31 of them
               on two visits.
  keyrecs      Dias et al., Data in Brief 2023 (Zenodo): 99 typists from 20
               countries, two transcription exercises, digraph table.
  banerjee_*   Banerjee et al. 2014 (via the Mendeley liveness dataset): crowd workers
               writing 4 essays/reviews each; review (488), gay (399), gun (399).
  lsia         Gonzalez & Calot 2015 (same archive): 136 people x 100 free-text samples.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..keyboard import UNK_ID, _ASCII_TO_JS

# lower-cased key names (X11 keysyms and browser KeyboardEvent.key values) -> JS keyCode
_NAMES: dict[str, int] = {
    "space": 32, " ": 32, "return": 13, "enter": 13, "kp_enter": 13, "p_enter": 13, "tab": 9,
    "iso_left_tab": 9, "backspace": 8, "delete": 46, "remove": 46, "escape": 27, "esc": 27,
    "shift": 16, "shift_l": 16, "shift_r": 16, "control": 17, "control_l": 17, "control_r": 17,
    "ctrl": 17, "alt": 18, "alt_l": 18, "alt_r": 18, "altgraph": 18, "iso_level3_shift": 18,
    "mode_switch": 18, "meta": 91, "meta_l": 91, "super_l": 91, "super_r": 92, "os": 91,
    "win": 91, "command": 91, "menu": 93, "contextmenu": 93, "caps_lock": 20, "capslock": 20,
    "num_lock": 144, "numlock": 144, "insert": 45, "home": 36, "end": 35, "prior": 33,
    "page_up": 33, "pageup": 33, "next": 34, "page_down": 34, "pagedown": 34,
    "left": 37, "up": 38, "right": 39, "down": 40,
    "arrowleft": 37, "arrowup": 38, "arrowright": 39, "arrowdown": 40,
    "zero": 48, "one": 49, "two": 50, "three": 51, "four": 52, "five": 53, "six": 54,
    "seven": 55, "eight": 56, "nine": 57,
    "period": 190, "comma": 188, "apostrophe": 222, "quoteright": 222, "minus": 189,
    "slash": 191, "semicolon": 186, "bracketleft": 219, "bracketright": 221, "backslash": 220,
    "grave": 192, "quoteleft": 192, "equal": 187, "colon": 186, "question": 191, "exclam": 49,
    "quotedbl": 222, "parenleft": 57, "parenright": 48, "underscore": 189, "plus": 187,
    "at": 50, "numbersign": 51, "dollar": 52, "percent": 53, "ampersand": 55, "asterisk": 56,
    # Spanish / Portuguese ISO layouts: map to the US key in the same position
    "ntilde": 186, "ñ": 186, "ccedilla": 191, "ç": 191, "dead_acute": 222, "dead_grave": 219,
    "dead_diaeresis": 222, "dead": 222, "exclamdown": 187, "questiondown": 187,
    "masculine": 192, "ordfeminine": 192, "guillemotleft": 187, "«": 187, "»": 187,
    "less": 226, "greater": 226,
}
for _i in range(1, 25):
    _NAMES[f"f{_i}"] = 111 + _i
for _i in range(10):
    _NAMES[f"kp_{_i}"] = 96 + _i
# X11 keysym numbers some loggers print as "[65105]"
_KEYSYMS = {65105: 222, 65104: 219, 65111: 222, 65027: 18, 65288: 8, 65293: 13, 65289: 9}


def keyname_to_js(name: str, delete_is_backspace: bool = False) -> int:
    """Key name -> JS keyCode (or UNK_ID). Modifier prefixes such as 'Shift.t' keep the base key."""
    n = name.strip().strip('"')
    if "." in n and len(n) > 1:          # CMU style "Shift.t", "Caps_Lock.space"
        n = n.split(".")[-1] or "."
    m = re.fullmatch(r"\[(\d+)\]", n)
    if m:
        return _KEYSYMS.get(int(m.group(1)), UNK_ID)
    if len(n) == 1:
        o = ord(n)
        if o < 128:
            return _ASCII_TO_JS.get(o, UNK_ID)
        return _NAMES.get(n.lower(), UNK_ID)
    low = n.lower()
    if low == "delete" and delete_is_backspace:
        return 8
    return _NAMES.get(low, UNK_ID)


def _codes(names, **kw) -> np.ndarray:
    cache: dict[str, int] = {}
    return np.asarray([cache.setdefault(x, keyname_to_js(x, **kw)) for x in names], dtype=np.int64)


# --------------------------------------------------------------------------- CMU LASER-2012

def read_cmu_laser(root: str | Path):
    """``root`` = extracted DSL-Free-vs-Transcribed directory (contains data/)."""
    root = Path(root)
    d = root / "data" if (root / "data").exists() else root
    holds = _fixed_width(d / "TimingFeatures-Hold.txt")   # subject sessionIndex screenIndex index key time
    dds = _fixed_width(d / "TimingFeatures-DD.txt")       # subject sessionIndex screenIndex index key1 key2 time
    task, date = {}, {}
    for path in sorted(d.glob("*.txt")):
        if "session" not in path.name.lower():
            continue
        for row in _fixed_width(path, quoted=True):
            if len(row) >= 4 and row[-2].endswith("session.id"):
                task[(row[0], int(row[-3]))] = row[-1]
                if len(row) >= 5 and re.match(r"\d{4}\.\d\d\.\d\d_", row[1]):
                    date[(row[0], int(row[-3]))] = row[1].split("_")[0]
    hold_by = defaultdict(list)
    for s, si, sc, i, k, t in holds:
        hold_by[(s, int(si), int(sc))].append((int(i), k, float(t)))
    dd_by = {}
    for s, si, sc, i, k1, k2, t in dds:
        dd_by[(s, int(si), int(sc), int(i))] = (k1, k2, float(t))
    users = defaultdict(lambda: defaultdict(list))
    for (s, si, sc), rows in hold_by.items():
        rows.sort()
        names, press, rel = [], [], []
        t = 0.0
        for j, (i, k, h) in enumerate(rows):
            if j:
                dd = dd_by.get((s, si, sc, rows[j - 1][0]))
                if dd is None or dd[1] != k:   # gap in the digraph chain -> new piece
                    _flush(users[s][si], names, press, rel, sc=sc)
                    names, press, rel, t = [], [], [], 0.0
                else:
                    t += dd[2] * 1000.0
            names.append(k)
            press.append(t)
            rel.append(t + h * 1000.0)
        _flush(users[s][si], names, press, rel, sc=sc)
    for s in sorted(users):
        recs = []
        days = sorted({date[(s, si)] for si in users[s] if (s, si) in date})
        for si in sorted(users[s]):
            name = task.get((s, si), f"session {si}")
            pieces = [(_codes(n, delete_is_backspace=True), p, r) for _, n, p, r in sorted(users[s][si], key=lambda x: x[0])]
            day = days.index(date[(s, si)]) if (s, si) in date else (0 if si <= 2 else 1)
            recs.append({"name": name, "pieces": pieces, "day": day,
                         "task": "free" if name.rsplit("-", 1)[-1].strip() == "Free" else "transcribe"})
        yield s, recs, {}


def _flush(dst, names, press, rel, sc=0):
    if names:
        dst.append((sc, names, np.asarray(press), np.asarray(rel)))


def _fixed_width(path: Path, quoted: bool = False):
    with open(path, encoding="utf-8", errors="replace") as f:
        next(f)
        for line in f:
            if quoted:
                m = re.match(r'^(.*?)"(.*)"\s*$', line)
                if m:
                    yield m.group(1).split() + [m.group(2)]
                    continue
            parts = line.split()
            if parts:
                yield parts


# --------------------------------------------------------------------------- neuroQWERTY

def read_neuroqwerty(root: str | Path):
    """``root`` = extracted neuroqwerty-mit-csxpd-dataset-1.0.0 directory."""
    root = Path(root)
    for sub in ("MIT-CS1PD", "MIT-CS2PD"):
        gt = root / sub / f"GT_DataPD_{sub}.csv"
        with open(gt, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            files = [row[k] for k in ("file_1", "file_2") if row.get(k)]
            recs = []
            for vi, fn in enumerate(files):
                piece = _nq_file(root / sub / f"data_{sub}" / fn)
                if piece is not None:
                    recs.append({"name": f"visit {vi + 1}", "pieces": [piece], "day": vi})
            meta = {"cohort": sub, "parkinsons": row.get("gt") == "True",
                    "updrs": _f(row.get("updrs108")), "typing_speed": _f(row.get("typingSpeed"))}
            if recs:
                yield f"{sub}_{row['pID']}", recs, meta


def _nq_file(path: Path):
    names, hold, rel, press = [], [], [], []
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.reader(f):
            if len(r) < 4:
                continue
            try:
                h, re_, pr = float(r[1]), float(r[2]), float(r[3])
            except ValueError:
                continue
            names.append(r[0]); hold.append(h); rel.append(re_); press.append(pr)
    if not names:
        return None
    names = np.asarray(names, dtype=object)
    hold, rel, press = (np.asarray(x) for x in (hold, rel, press))
    # same sanity filter as the dataset's nqDataLoader: positive times, 0 <= hold < 5 s,
    # no mouse events, non-decreasing press times
    ok = (press > 0) & (rel > 0) & (hold >= 0) & (hold < 5) & ~np.char.startswith(names.astype(str), "mouse")
    names, rel, press = names[ok], rel[ok], press[ok]
    keep = np.ones(len(press), dtype=bool)
    last = -np.inf
    for i, p in enumerate(press):
        if p < last:
            keep[i] = False
        else:
            last = p
    names, rel, press = names[keep], rel[keep], press[keep]
    if len(names) < 20:
        return None
    return _codes(names), press * 1000.0, rel * 1000.0


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- KeyRecs

def read_keyrecs(root: str | Path):
    """``root`` = folder with free-text.csv (and demographics.csv)."""
    root = Path(root)
    demo = {}
    if (root / "demographics.csv").exists():
        with open(root / "demographics.csv", encoding="utf-8") as f:
            demo = {r["participant"]: r for r in csv.DictReader(f)}
    data = defaultdict(lambda: defaultdict(list))
    with open(root / "free-text.csv", encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            if len(r) < 9:
                continue
            try:
                data[r[0]][int(r[1])].append((r[2], r[3], float(r[4]), float(r[5]), float(r[6])))
            except ValueError:
                continue
    for pid in sorted(data):
        recs = []
        for sess in sorted(data[pid]):
            pieces = []
            names, press, rel = [], [], []
            for k1, k2, hold1, dd, du12 in data[pid][sess]:
                if names and names[-1] != k1:          # chain broken -> new piece
                    pieces.append((names, press, rel))
                    names, press, rel = [], [], []
                if not names:
                    names, press, rel = [k1], [0.0], [hold1 * 1000.0]
                t1 = press[-1]
                names.append(k2)
                press.append(t1 + dd * 1000.0)
                rel.append(t1 + du12 * 1000.0)
            if names:
                pieces.append((names, press, rel))
            out = []
            for n, p, r in pieces:
                p, r = np.asarray(p), np.asarray(r)
                o = np.argsort(p, kind="stable")
                n = [n[i] for i in o]
                p, r = p[o], r[o]
                ok = (r >= p) & (r - p < 5000)
                if ok.sum() >= 20:
                    out.append((_codes([x for x, k in zip(n, ok) if k]), p[ok], r[ok]))
            if out:
                recs.append({"name": f"exercise {sess}", "pieces": out, "day": None})
        d = demo.get(pid, {})
        meta = {k: d.get(k) for k in ("handedness", "age", "gender", "nationality") if d.get(k)}
        if recs:
            yield pid, recs, meta


# --------------------------------------------------------------------------- liveness (Mendeley mzm86rcxxd)
# DATASET.zip/<SUBSET>/<user>/<SUBSET>-<user>-<n>-<KIND>.csv with columns VK,HT,FT:
# Windows virtual-key code, hold ms, press-to-press ms from the previous key (-1 first).
# KIND is HUMAN or <profile>-<synthesizer> (a forgery with the same key sequence).
# Subsets: GAY / GUN / REVIEW (Banerjee et al. 2014, AMT workers, 3 topics),
# LSIA (Gonzalez & Calot 2015), KM (= CMU LASER-2012, already covered above).

LIVENESS_PROFILES = ("BetweenSubject", "WithinSubject100", "WithinSubject500", "WithinSubject2500", "WithinSubjectAll")
LIVENESS_SYNTHS = ("UniformSynthesizer", "AverageSynthesizer", "GaussianSynthesizer", "HistogramSynthesizer",
                   "NonStationaryHistogramSynthesizer")
_VK_LR = {160: 16, 161: 16, 162: 17, 163: 17, 164: 18, 165: 18}


def vk_to_js(vk: np.ndarray) -> np.ndarray:
    """Windows virtual-key codes -> JS keyCodes (identical except left/right modifier codes)."""
    from ..keyboard import normalize_keycodes
    vk = np.asarray(vk, dtype=np.int64).copy()
    for a, b in _VK_LR.items():
        vk[vk == a] = b
    return normalize_keycodes(vk, "js")


def parse_vk_ht_ft(text: str, min_keys: int = 2):
    """VK,HT,FT csv text -> list of pieces (key_ids, press_ms, release_ms).

    FT == -1 marks a missing gap (every negative FT in the archive is exactly -1), so
    the sample is split there. Keys with HT <= 0 (6% of LSIA) carry no hold time and
    are dropped; later press times stay correct because they accumulate FT."""
    rows = [r.split(",") for r in text.strip().splitlines()[1:]]
    a = np.asarray([[float(x) for x in r[:3]] for r in rows if len(r) >= 3], dtype=np.float64)
    if a.size == 0:
        return []
    starts = np.flatnonzero(a[:, 2] < 0)
    if starts.size == 0 or starts[0] != 0:
        starts = np.r_[0, starts]
    pieces = []
    for s, e in zip(starts, list(starts[1:]) + [len(a)]):
        b = a[s:e]
        dd = b[:, 2].copy()
        dd[0] = 0.0
        press = np.cumsum(dd)
        rel = press + b[:, 1]
        ok = b[:, 1] > 0
        if ok.sum() < min_keys:
            continue
        pieces.append((vk_to_js(b[ok, 0]), press[ok], rel[ok]))
    return pieces


class LivenessZip:
    def __init__(self, path: str | Path):
        import zipfile
        self.zip = zipfile.ZipFile(path)
        self.names = set(self.zip.namelist())

    def sample(self, subset: str, user: str, n: int, kind: str = "HUMAN"):
        """-> list of pieces, or None if the file does not exist."""
        name = f"{subset}/{user}/{subset}-{user}-{n}-{kind}.csv"
        if name not in self.names:
            return None
        return parse_vk_ht_ft(self.zip.read(name).decode("utf-8", "replace"))

    def human_index(self, subsets) -> dict[str, list[tuple[str, int]]]:
        """user -> [(subset, sample number), ...] for every HUMAN file."""
        out = defaultdict(list)
        for name in self.names:
            p = name.split("/")
            if len(p) == 3 and p[0] in subsets and p[2].endswith("-HUMAN.csv"):
                n = int(p[2][len(p[0]) + len(p[1]) + 2:].split("-")[0])
                out[p[1]].append((p[0], n))
        return {u: sorted(v, key=lambda x: (subsets.index(x[0]), x[1])) for u, v in out.items()}


def read_liveness(path: str | Path, subset: str):
    """Human samples of one subset (forgeries are read by scripts/forgery_test.py).
    One recording per sample, in sample order.

    One subset at a time: the same worker ID in GAY / GUN / REVIEW does not behave like
    the same typist (cross-topic matching is at chance for both keyembed and the digraph
    baseline, while within-topic matching works), so the topics are separate test sets."""
    lz = LivenessZip(path)
    for user, samples in sorted(lz.human_index((subset,)).items()):
        recs = []
        for _, n in sorted(samples, key=lambda x: x[1]):
            pieces = [p for p in (lz.sample(subset, user, n) or []) if len(p[0]) >= 20]
            if pieces:
                recs.append({"name": f"{subset} {n}", "pieces": pieces, "day": None, "sample": n})
        if recs:
            yield user, recs, {}


# --------------------------------------------------------------------------- windows

def window_recordings(recordings: list[dict], window: int = 50, min_frac: float = 0.5):
    """Cut every piece into consecutive windows of ``window`` keystrokes.

    A trailing remainder shorter than ``min_frac * window`` is merged into the previous
    window. Returns (sessions, rec_index_per_session)."""
    sessions, rec_of = [], []
    for ri, rec in enumerate(recordings):
        for keys, press, rel in rec["pieces"]:
            n = len(keys)
            if n < window * min_frac:
                continue
            cuts = list(range(0, n, window))
            if len(cuts) > 1 and n - cuts[-1] < window * min_frac:
                cuts.pop()
            bounds = cuts[1:] + [n]
            for a, b in zip(cuts, bounds):
                sessions.append((keys[a:b], press[a:b], rel[a:b]))
                rec_of.append(ri)
    return sessions, rec_of


READERS = {
    "cmu_laser": read_cmu_laser,
    "neuroqwerty": read_neuroqwerty,
    "keyrecs": read_keyrecs,
    # root = the liveness DATASET.zip
    "banerjee_review": lambda root: read_liveness(root, "REVIEW"),
    "banerjee_gay": lambda root: read_liveness(root, "GAY"),
    "banerjee_gun": lambda root: read_liveness(root, "GUN"),
    "lsia": lambda root: read_liveness(root, "LSIA"),
}
