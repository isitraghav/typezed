"""Collect results of all runs into one markdown table.

    python scripts/summarize.py                 # prints the table
    python scripts/summarize.py --write-readme  # also replaces the table in README.md
"""

import argparse
import json

import _bootstrap  # noqa: F401

from keyembed.utils import ROOT

COLS = [("eer", "EER"), ("fnmr@fmr1%", "FNMR@1%FMR"), ("fnmr@fmr0.1%", "FNMR@0.1%FMR"),
        ("eer_per_subject", "per-subject EER"), ("rank1@1000", "rank-1 (1k)"), ("rank1@all", "rank-1 (all)")]


def pct(v):
    return f"{100 * v:.2f}%" if isinstance(v, (int, float)) else "-"


def rows():
    out = []
    for run in sorted((ROOT / "runs").glob("*")):
        files = [run / "results.json"] + sorted(run.glob("eval_*.json"))
        for f in files:
            if not f.exists():
                continue
            data = json.loads(f.read_text(encoding="utf-8"))
            results = data.get("test") or data.get("results") or []
            src = "train" if f.name == "results.json" else f.stem.replace("eval_", "")
            for r in results:
                if "eer" not in r:
                    continue
                extra = " +AS-norm" if r.get("as_norm_cohort") else ""
                store = f" [{r['store_name']}]" if r.get("store_name") else ""
                out.append([run.name, src + store, r["protocol"] + extra, str(r.get("n_users", ""))]
                           + [pct(r.get(k)) for k, _ in COLS])
    return out


def table() -> str:
    head = ["run", "eval", "protocol", "users"] + [h for _, h in COLS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in rows()]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-readme", action="store_true")
    a = ap.parse_args()
    t = table()
    print(t)
    if a.write_readme:
        readme = ROOT / "README.md"
        text = readme.read_text(encoding="utf-8")
        start, end = "<!-- RESULTS -->", "<!-- /RESULTS -->"
        block = f"{start}\n{t}\n{end}"
        if end in text:
            text = text[: text.index(start)] + block + text[text.index(end) + len(end):]
        else:
            text = text.replace(start, block)
        readme.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
