"""typezed under KAformer's protocol (Wang et al., Complex & Intelligent Systems 2026):

* 100 Aalto desktop users; samples are 50-keystroke windows. Here a window is one sentence
  truncated to 50 keys (Aalto sentences average about 55 keystrokes, so this is close
  to cutting the stream into 50-key windows).
* Chronological 70/30 split: the first 10 of a user's 15 sentences are their reference
  data, the last 5 are test positives.
* Negatives: as many as positives (5), drawn from other users' test windows.
* EER per user, averaged over users; AUC likewise. Repeated over 5 random draws.

KAformer trains one classifier per user on that user's data. typezed trains nothing on
these users: it enrols the 10 reference windows (score = mean cosine similarity) and was
trained on different people. Users are drawn from our unseen test split.

    python scripts/kaformer_protocol.py
"""

import argparse

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F


from kvc_compare import LABEL, load
from keyembed.data.dataset import Corpus
from keyembed.eval.metrics import auc, eer
from keyembed.eval.protocol import embed_items, similarity
from keyembed.utils import dump_json, resolve

RUNS = ["runs/aalto_conformer_24k", "runs/aalto_conformer_24k_s1", "runs/aalto_typenet"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=",".join(RUNS))
    ap.add_argument("--users", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--L", type=int, default=50)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, _, cfg0 = load(resolve(RUNS[0]), "cpu")
    corpus = Corpus(cfg0["data"]["stores"], cfg0["data"].get("split"), int(cfg0["data"].get("min_train_sessions", 2)))
    test = [(int(si), int(u)) for si, u in corpus.splits["test"]]
    rng = np.random.default_rng(0)
    draws = [[test[i] for i in rng.choice(len(test), a.users, replace=False)] for _ in range(a.repeats)]
    out = {}
    for r in a.runs.split(","):
        model, prior, metric, _ = load(resolve(r), device)
        eers, aucs = [], []
        rng = np.random.default_rng(1)   # same negatives for every model
        for users in draws:
            items = [(si, u, (int(s),)) for si, u in users for s in corpus.user_sessions(si, u)[:15]]
            e = embed_items(model, corpus, items, prior, max_len=a.L, device=device, batch_size=512)
            if metric == "cosine":
                e = F.normalize(e, dim=-1)
            e = e.view(a.users, 15, -1).to(device)
            ref, tst = e[:, :10], e[:, 10:]
            U = a.users
            for u in range(U):
                pos = similarity(tst[u], ref[u], metric).mean(-1).cpu().numpy()            # 5
                others = rng.choice(np.setdiff1d(np.arange(U), [u]), 5, replace=False)
                negs = tst[torch.as_tensor(others, device=device), torch.as_tensor(rng.integers(0, 5, 5), device=device)]
                neg = similarity(negs, ref[u], metric).mean(-1).cpu().numpy()             # 5
                eers.append(eer(pos, neg))
                aucs.append(auc(pos, neg))
        name = resolve(r).name
        out[name] = {"label": LABEL.get(name, name), "eer": float(np.mean(eers)), "auc": float(np.mean(aucs)),
                     "eer_sd_over_draws": float(np.std(np.array(eers).reshape(a.repeats, -1).mean(1)))}
        print(f"{out[name]['label']:<40} EER {100 * out[name]['eer']:.2f}%  AUC {100 * out[name]['auc']:.2f}%")
    print("KAformer, published (own protocol, per-user classifiers): EER 0.56%  AUC 99.2%")
    dump_json(out, resolve("runs/kaformer_protocol.json"))


if __name__ == "__main__":
    main()
