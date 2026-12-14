"""Aalto 136M Keystrokes (Dhakal et al., CHI 2018) - desktop, ~168k participants.

Read directly from Keystrokes.zip (no extraction needed). Each participant file
``<ID>_keystrokes.txt`` is tab-separated with a header; one row per keystroke:

  PARTICIPANT_ID TEST_SECTION_ID SENTENCE USER_INPUT KEYSTROKE_ID PRESS_TIME RELEASE_TIME LETTER KEYCODE

Times are epoch milliseconds, KEYCODE is a JavaScript keyCode. One
TEST_SECTION_ID = one transcribed sentence = one session. Free for research and
non-commercial use with attribution (see readme.txt inside the archive).
"""

from __future__ import annotations

import io
import re
import zipfile

import numpy as np

from ..keyboard import normalize_keycodes

_TAIL = re.compile(r"\t(-?\d+)\t(-?\d+)\t(-?\d+)\t(.*?)\t(-?\d+)\s*$")
MAX_HOLD_MS = 5000.0


def parse_participant(text: str, min_events: int = 10, min_valid_frac: float = 0.8, with_ids: bool = False):
    """Return sessions [(key_ids, press_ms, release_ms)] in chronological order; with_ids: each tuple
    also ends with its TEST_SECTION_ID (scripts/export_split.py maps the store back to Aalto ids)."""
    lines = text.splitlines()
    if not lines:
        return []
    header = lines[0].rstrip("\r\n").split("\t")
    try:
        i_ts, i_ks, i_p, i_r, i_k = (header.index(c) for c in
                                     ("TEST_SECTION_ID", "KEYSTROKE_ID", "PRESS_TIME", "RELEASE_TIME", "KEYCODE"))
    except ValueError:
        return []
    ncol = len(header)
    rows: dict[str, list] = {}
    for line in lines[1:]:
        parts = line.rstrip("\r\n").split("\t")
        try:
            if len(parts) == ncol:
                ts, ks, p, r, k = parts[i_ts], int(parts[i_ks]), float(parts[i_p]), float(parts[i_r]), int(parts[i_k])
            else:  # a tab inside SENTENCE / USER_INPUT / LETTER: parse from the right
                m = _TAIL.search(line)
                if m is None:
                    continue
                ts = line.split("\t", 2)[1]
                ks, p, r, k = int(m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(5))
        except (ValueError, IndexError):
            continue
        rows.setdefault(ts, []).append((ks, p, r, k))
    sessions = []
    for ts, ev in rows.items():
        a = np.asarray(ev, dtype=np.float64)
        a = a[np.argsort(a[:, 0], kind="stable")]           # keystroke order
        hold = a[:, 2] - a[:, 1]
        ok = (a[:, 1] > 0) & (hold >= 0) & (hold <= MAX_HOLD_MS)
        if ok.sum() < min_events or ok.mean() < min_valid_frac:
            continue
        a = a[ok]
        a = a[np.argsort(a[:, 1], kind="stable")]           # press order
        keys = normalize_keycodes(a[:, 3].astype(np.int64), "js")
        sessions.append((a[0, 1], keys, a[:, 1], a[:, 2], ts))
    sessions.sort(key=lambda s: s[0])
    return [(k, p, r, ts) if with_ids else (k, p, r) for _, k, p, r, ts in sessions]


def list_members(zip_path) -> tuple[list[str], str | None]:
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
    files = sorted(n for n in names if n.endswith("_keystrokes.txt"))
    meta = next((n for n in names if "metadata_participants" in n), None)
    return files, meta


def participant_id(member: str) -> str:
    return member.rsplit("/", 1)[-1].replace("_keystrokes.txt", "")


def read_member(z: zipfile.ZipFile, name: str) -> str:
    raw = z.read(name)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def parse_chunk(args):
    """Worker: parse a list of participant files from the zip."""
    zip_path, members, min_events = args
    out = []
    with zipfile.ZipFile(zip_path) as z:
        for m in members:
            try:
                sessions = parse_participant(read_member(z, m), min_events=min_events)
            except Exception:  # a single corrupt file must not kill the conversion
                sessions = []
            out.append((participant_id(m), sessions))
    return out


def read_metadata(zip_path, member: str | None) -> dict[str, dict]:
    if member is None:
        return {}
    with zipfile.ZipFile(zip_path) as z:
        text = read_member(z, member)
    reader = io.StringIO(text)
    header = reader.readline().rstrip("\r\n").split("\t")
    meta = {}
    for line in reader:
        parts = line.rstrip("\r\n").split("\t")
        if len(parts) != len(header):
            continue
        row = dict(zip(header, parts))
        pid = row.get("PARTICIPANT_ID")
        if pid:
            meta[pid] = row
    return meta
