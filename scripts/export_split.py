"""Export our Aalto split and KVC-style trials in Aalto's own identifiers, so anyone with the public
Aalto 136M Keystrokes data can train and score on exactly the users, sentences and impostors behind
runs/kvc_compare.md and runs/fewshot_val.md.

    python scripts/export_split.py            # -> splits/aalto_kvc/

Writes
* train_users.txt, val_users.txt, test_users.txt: PARTICIPANT_IDs, one per line (users with fewer than
  5 valid sentences, which the store drops, are in none of them);
* trials_val.csv, trials_test.csv: one row per evaluation user: PARTICIPANT_ID, the TEST_SECTION_IDs
  of the 15 sentences s0..s14 in our order (chronological), then 20 impostor PARTICIPANT_IDs i0..i19
  and the index j0..j19 that picks each impostor's probe (see README.md in the output folder);
* README.md: the protocol, and checks that the scorer reproduces.

The sentence ids are recovered by re-parsing each evaluation user's file from Keystrokes.zip with the
same parser as scripts/prepare_aalto.py; every user is checked against the store (same number of
sentences, same keystroke count and press times in every sentence).
"""

import argparse
import csv
import os
import zipfile
from multiprocessing import Pool

import _bootstrap  # noqa: F401
import numpy as np

from keyembed.data.dataset import Corpus
from keyembed.data.sources.aalto import list_members, participant_id, parse_participant, read_member
from keyembed.eval.kvc import N_SENT, kvc_trials
from keyembed.utils import resolve

STORES = [{"path": "data/processed/aalto_desktop", "domain": 0}]
SPLIT = {"test_users": 15000, "val_users": 2000, "seed": 1234}
MIN_SESSIONS = 5


def section_ids(args):
    zip_path, members, min_events = args
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        for m in members:
            s = parse_participant(read_member(z, m), min_events=min_events, with_ids=True)
            out[participant_id(m)] = [(ts, np.asarray(p - p[0], dtype=np.float32)) for _, p, _, ts in s]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="data/raw/aalto/Keystrokes.zip")
    ap.add_argument("--out", default="splits/aalto_kvc")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    a = ap.parse_args()
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=True)

    corpus = Corpus(STORES, SPLIT, MIN_SESSIONS)
    store = corpus.stores[0]
    pid = lambda u: str(store.users[u])  # noqa: E731
    for name in ("train", "val", "test"):
        ids = [pid(int(u)) for _, u in corpus.splits[name]]
        (out / f"{name}_users.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        print(f"{name}: {len(ids)} users")

    trials = {s: kvc_trials(corpus, s) for s in ("val", "test")}
    need = {pid(u) for t in trials.values() for _, u in t.users}
    zip_path = str(resolve(a.zip))
    files, _ = list_members(zip_path)
    files = [f for f in files if participant_id(f) in need]
    min_events = int(store.meta.get("min_events", 10))
    chunks = [(zip_path, files[i:i + 100], min_events) for i in range(0, len(files), 100)]
    sid = {}
    with Pool(a.workers) as pool:
        for part in pool.imap_unordered(section_ids, chunks):
            sid.update(part)
    print(f"re-parsed {len(sid)} of {len(need)} evaluation users")

    bad = 0
    for split, t in trials.items():
        rows = []
        for i, (si, u) in enumerate(t.users):
            p = pid(u)
            parsed = sid.get(p, [])
            sess = corpus.user_sessions(si, u)
            stored = [store.session(int(s))[1] for s in sess]
            if len(parsed) != len(sess) or any(len(x[1]) != len(q) or np.abs(x[1] - q).max() > 0.01
                                               for x, q in zip(parsed, stored)):
                bad += 1
                continue
            pos = {int(s): k for k, s in enumerate(sess)}
            sent = [parsed[pos[int(it[2][0])]][0] for it in t.items[i * N_SENT:(i + 1) * N_SENT]]
            rows.append([p, *sent, *(pid(t.users[j][1]) for j in t.imp_users[i]), *map(int, t.imp_which[i])])
        with open(out / f"trials_{split}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["PARTICIPANT_ID", *(f"s{k}" for k in range(N_SENT)), *(f"i{k}" for k in range(20)),
                        *(f"j{k}" for k in range(20))])
            w.writerows(rows)
        print(f"trials_{split}.csv: {len(rows)} users")
    if bad:
        raise SystemExit(f"{bad} users did not match the store: not exported")
    print("all evaluation users match the store")


if __name__ == "__main__":
    main()
