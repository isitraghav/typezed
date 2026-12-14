"""Convert a public keystroke dataset into a store of sentence-sized windows.

Each long recording is cut into consecutive windows of --window keystrokes
(default 50, about one Aalto sentence). Per-user metadata keeps which recording
(session / visit / exercise) every window came from, so the evaluation can enrol
on one recording and probe on another.

    python scripts/prepare_public.py --dataset cmu_laser   --root data/raw/cmu_laser
    python scripts/prepare_public.py --dataset neuroqwerty --root data/raw/neuroqwerty/neuroqwerty-mit-csxpd-dataset-1.0.0
    python scripts/prepare_public.py --dataset keyrecs     --root data/raw/keyrecs
"""

import argparse
import collections

import _bootstrap  # noqa: F401
import numpy as np

from keyembed.data.keyboard import UNK_ID
from keyembed.data.sources.public import READERS, window_recordings
from keyembed.data.store import StoreWriter
from keyembed.utils import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(READERS))
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None, help="default: data/processed/<dataset>")
    ap.add_argument("--window", type=int, default=50)
    a = ap.parse_args()
    out = resolve(a.out or f"data/processed/{a.dataset}")
    w = StoreWriter(out, name=a.dataset, device="desktop",
                    extra_meta={"source": a.root, "window": a.window})
    n_users = n_keys = n_unk = 0
    recs_per_user = collections.Counter()
    for uid, recs, meta in READERS[a.dataset](resolve(a.root)):
        sessions, rec_of = window_recordings(recs, a.window)
        if not sessions:
            continue
        info = [{k: v for k, v in r.items() if k != "pieces"} | {"keys": int(sum(len(p[0]) for p in r["pieces"]))}
                for r in recs]
        w.add_user(uid, sessions, {**meta, "rec": rec_of, "recordings": info})
        n_users += 1
        recs_per_user[len({*rec_of})] += 1
        for k, _, _ in sessions:
            n_keys += len(k)
            n_unk += int(np.count_nonzero(k == UNK_ID))
    print(w.close())
    print(f"{n_users} users, {n_keys} keystrokes in windows, unknown keys {100 * n_unk / max(n_keys, 1):.2f}%, "
          f"recordings per user {dict(sorted(recs_per_user.items()))}")


if __name__ == "__main__":
    main()
