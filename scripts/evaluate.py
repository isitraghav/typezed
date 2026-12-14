"""Evaluate a trained run, optionally on a different (held-out) dataset.

    # re-run the test protocols of the run's own corpus
    python scripts/evaluate.py --run runs/aalto_conformer
    # zero-shot on another store (all its users are unseen)
    python scripts/evaluate.py --run runs/aalto_conformer --heldout data/processed/kvc_mobile
    # extra knobs
    python scripts/evaluate.py --run runs/x --protocol three_sentence --set as_norm=true --set max_users=5000
"""

import argparse
import json

import _bootstrap  # noqa: F401
import torch
import yaml

from keyembed.data.dataset import Corpus
from keyembed.data.features import TimingPrior
from keyembed.eval.protocol import run_protocol
from keyembed.models import build_model
from keyembed.utils import dump_json, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--heldout", action="append", default=[], help="store path(s) to evaluate zero-shot")
    ap.add_argument("--protocol", action="append", default=[], help="kvc_like | three_sentence | one_vs_three")
    ap.add_argument("--set", action="append", default=[], help="protocol override, e.g. as_norm=true")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None, help="results json (default: <run>/eval_<tag>.json)")
    a = ap.parse_args()

    run = resolve(a.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run / a.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(ckpt["model"])
    prior = TimingPrior.load(run / "prior.npz") if (run / "prior.npz").exists() else None
    lt = cfg.get("loss", {})
    metric = "euclidean" if lt.get("type") == "set_margin" or lt.get("distance") in ("euclidean", "sqeuclidean") else "cosine"

    if a.heldout:
        stores = [{"path": p, "role": "heldout"} for p in a.heldout]
        corpus = Corpus(stores, {}, 1)
        tag = "heldout_" + "_".join(resolve(p).name for p in a.heldout)
    else:
        corpus = Corpus(cfg["data"]["stores"], cfg["data"].get("split"), int(cfg["data"].get("min_train_sessions", 2)))
        tag = a.split
    overrides = {}
    for item in a.set:
        k, v = item.split("=", 1)
        overrides[k] = yaml.safe_load(v)
    protocols = a.protocol or ["kvc_like", "three_sentence"]
    results = []
    for name in protocols:
        r = run_protocol(model, corpus, a.split, prior, {"name": name, **overrides}, device, metric=metric)
        results.append(r)
        print(json.dumps(r, indent=2))
    dump_json({"run": str(run), "checkpoint": a.checkpoint, "corpus": corpus.summary(), "results": results},
              resolve(a.out) if a.out else run / f"eval_{tag}.json")


if __name__ == "__main__":
    main()
