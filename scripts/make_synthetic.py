"""Generate a synthetic keystroke store (pipeline smoke tests; not a benchmark).

    python scripts/make_synthetic.py --users 600 --out data/processed/synthetic
    python scripts/make_synthetic.py --users 200 --seed 7 --domain-shift 0.25 --out data/processed/synthetic_shift
"""

import argparse

import _bootstrap  # noqa: F401

from keyembed.data.sources.synthetic import generate
from keyembed.data.store import StoreWriter
from keyembed.utils import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=600)
    ap.add_argument("--sessions", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--domain-shift", type=float, default=0.0, help="global hold-time change (a 'different keyboard')")
    ap.add_argument("--out", default="data/processed/synthetic")
    a = ap.parse_args()
    w = StoreWriter(resolve(a.out), name=f"synthetic_s{a.seed}", device="desktop",
                    extra_meta={"source": "synthetic", "seed": a.seed, "domain_shift": a.domain_shift})
    for uid, sessions in generate(a.users, a.sessions, a.seed, a.domain_shift):
        w.add_user(uid, sessions)
    print(w.close())


if __name__ == "__main__":
    main()
