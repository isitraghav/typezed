"""Compare typing recordings (CSV from tools/collect.html) with a trained model.

    python scripts/compare.py --run runs/aalto_conformer_24k_ft --csv alice.csv --csv bob.csv
Each file is split into samples of --sentences sentences; prints the mean
similarity between every pair of files (same file = within-person consistency)
and the run's decision threshold if it was evaluated.
"""

import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np

from keyembed.data.sources.csv_source import read_csv_users
from keyembed.infer import TypingEncoder
from keyembed.utils import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--csv", action="append", required=True)
    ap.add_argument("--sentences", type=int, default=3)
    a = ap.parse_args()
    enc = TypingEncoder.from_run(a.run)
    names, embs = [], []
    for path in a.csv:
        for user, sessions, _ in read_csv_users(resolve(path), keycode_scheme="js"):
            # times relative to each sentence start
            sessions = [(k, p - p.min(), r - p.min()) for k, p, r in sessions]
            samples = [sessions[i:i + a.sentences] for i in range(0, len(sessions) - a.sentences + 1, a.sentences)]
            if not samples:
                print(f"{path}:{user}: needs at least {a.sentences} sentences")
                continue
            names.append(f"{resolve(path).stem}:{user} ({len(samples)} samples)")
            embs.append(enc.embed(samples, keycode_scheme="js"))
    thr = None
    res = resolve(a.run) / "results.json"
    if res.exists():
        for r in json.loads(res.read_text()).get("test", []):
            if r.get("protocol") == "three_sentence" and "threshold@eer" in r:
                thr = r["threshold@eer"]
    print("mean cosine similarity between recordings:")
    for i, ei in enumerate(embs):
        for j, ej in enumerate(embs):
            if j < i:
                continue
            s = enc.similarity(ei, ej)
            v = float(s[np.triu_indices_from(s, k=1)].mean()) if i == j and len(ei) > 1 else float(s.mean())
            tag = "" if thr is None else ("  -> same typist" if v >= thr else "  -> different typists")
            print(f"  {names[i]}  vs  {names[j]}: {v:.3f}{tag}")
    if thr is not None:
        print(f"(threshold at EER from the run's three_sentence test: {thr:.3f})")


if __name__ == "__main__":
    main()
