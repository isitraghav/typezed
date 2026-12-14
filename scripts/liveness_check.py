"""How often does the liveness gate reject real people? (bona fide rejection, BPCER)

The gate's threshold is fixed once (by default: the value forgery_test.py chose on
Banerjee reviews at BPCER 5%), then applied unchanged to genuine typing from every
other dataset, including Aalto's unseen test users. A gate that only learned
"looks like the dataset it was tuned on" would reject many real people elsewhere.

    python scripts/liveness_check.py --run runs/aalto_forgery_hn_ft \
        --store data/processed/cmu_laser --store data/processed/neuroqwerty ...
"""

import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import torch

from keyembed.data.dataset import Corpus
from keyembed.data.features import TimingPrior
from keyembed.eval.protocol import embed_items
from keyembed.models import build_model
from keyembed.models.common import LivenessHead
from keyembed.utils import dump_json, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--store", action="append", default=[])
    ap.add_argument("--aalto-users", type=int, default=2000, help="unseen Aalto test users to include (0 = none)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="liveness logit threshold; default: from <run>/forgery_REVIEW.json (P=3 windows)")
    ap.add_argument("--max-chunks", type=int, default=10, help="150-key chunks per user")
    ap.add_argument("--group-by", default=None, help="user metadata key for per-group rows, e.g. parkinsons")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    run = resolve(a.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(run / a.checkpoint, map_location=device, weights_only=False)
    model = build_model(ck["config"]["model"]).to(device).eval()
    model.load_state_dict(ck["model"])
    head = LivenessHead(model.emb_dim).to(device).eval()
    head.load_state_dict({k[len("liveness."):]: v for k, v in ck["heads"].items() if k.startswith("liveness.")})
    prior = TimingPrior.load(run / "prior.npz")
    thr = a.threshold
    if thr is None:
        tag = "" if a.checkpoint == "best.pt" else "_" + a.checkpoint.replace(".pt", "")
        res = json.load(open(run / f"forgery_REVIEW{tag}.json", encoding="utf-8"))["results"]
        thr = next(r["liveness_threshold"] for r in res if r["probe_windows"] == 3)
    print(f"liveness threshold {thr:.3f} (logit; below = rejected as synthetic)")

    sets = [(p, {"path": p, "role": "heldout"}) for p in a.store]
    if a.aalto_users:
        aalto = ck["config"]["data"]
        sets.append(("aalto test users", None))
    out = {"run": str(run), "checkpoint": a.checkpoint, "threshold": thr, "results": []}
    for name, sc in sets:
        if sc is None:   # Aalto: the run's own unseen test split, 3 sentences per chunk
            corpus = Corpus(aalto["stores"], aalto.get("split"), int(aalto.get("min_train_sessions", 2)))
            users = corpus.splits["test"][: a.aalto_users]
        else:
            corpus = Corpus([sc], {}, 1)
            users = corpus.splits["test"]
        items, groups = [], []
        for si, u in users:
            s = corpus.user_sessions(int(si), int(u))
            g = str(corpus.stores[int(si)].user_meta[int(u)].get(a.group_by)) if a.group_by else None
            for i in range(0, min(len(s) - 2, 3 * a.max_chunks), 3):
                items.append((int(si), int(u), tuple(int(x) for x in s[i:i + 3])))
                groups.append(g)
        with torch.no_grad():
            e = embed_items(model, corpus, items, prior, 512, device, batch_size=512, num_workers=0)
            logit = head(e.to(device)).float().cpu().numpy()
        rej = float((logit < thr).mean())
        label = corpus.stores[0].name if sc is not None else name
        r = {"dataset": label, "chunks": len(items), "users": len(users), "bpcer": rej,
             "logit_p5": float(np.quantile(logit, 0.05)), "logit_median": float(np.median(logit))}
        out["results"].append(r)
        print(f"  {label:<18} {len(items):6d} chunks of ~150 keys  rejected {100 * rej:5.1f}%  "
              f"(logit 5th pct {r['logit_p5']:+.2f}, median {r['logit_median']:+.2f})", flush=True)
        if a.group_by:
            garr = np.asarray(groups)
            for g in sorted(set(groups)):
                gr = float((logit[garr == g] < thr).mean())
                out["results"].append({"dataset": label, "group_by": a.group_by, "group": g, "bpcer": gr,
                                       "chunks": int((garr == g).sum())})
                print(f"      {a.group_by}={g:<8} rejected {100 * gr:5.1f}% of {(garr == g).sum()} chunks", flush=True)
    dump_json(out, resolve(a.out) if a.out else
              run / f"liveness_check{'' if a.checkpoint == 'best.pt' else '_' + a.checkpoint[:-3]}.json")


if __name__ == "__main__":
    main()
