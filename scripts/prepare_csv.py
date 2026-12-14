"""Convert a one-row-per-keystroke CSV into a store (Buffalo, Clarkson II, your own data ...).

    python scripts/prepare_csv.py --csv data/raw/mydata/keys.csv --name mydata --out data/processed/mydata
    # custom column names / TSV:
    python scripts/prepare_csv.py --csv x.tsv --delimiter tab --col user=subject --col press=t_down ...
"""

import argparse

import _bootstrap  # noqa: F401

from keyembed.data.sources.csv_source import read_csv_users
from keyembed.data.store import StoreWriter
from keyembed.utils import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="desktop")
    ap.add_argument("--delimiter", default=",", help="',' or 'tab'")
    ap.add_argument("--keycode-scheme", choices=["auto", "js", "ascii"], default="auto")
    ap.add_argument("--col", action="append", default=[], help="logical=actual column name, e.g. user=subject")
    ap.add_argument("--min-sessions", type=int, default=2)
    a = ap.parse_args()
    cols = dict(c.split("=", 1) for c in a.col)
    delim = "\t" if a.delimiter == "tab" else a.delimiter
    w = None
    for uid, sessions, scheme in read_csv_users(resolve(a.csv), cols, delim, a.keycode_scheme):
        if w is None:
            w = StoreWriter(resolve(a.out), name=a.name, device=a.device,
                            extra_meta={"source": str(a.csv), "keycode_scheme": scheme})
        if len(sessions) >= a.min_sessions:
            w.add_user(uid, sessions)
    if w is None:
        raise SystemExit("no usable rows found")
    print(w.close())


if __name__ == "__main__":
    main()
