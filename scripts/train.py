"""Train a model from a YAML config.

    python scripts/train.py --config configs/aalto_conformer.yaml
    python scripts/train.py --config configs/aalto_conformer.yaml --set optim.total_steps=2000 --set name=quick
"""

import argparse
import json

import _bootstrap  # noqa: F401

from keyembed.config import load_config
from keyembed.train import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="override, e.g. optim.lr=1e-3")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    res = train(cfg)
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
