"""How little typing is enough? Enrolment-size x probe-size sweep on unseen users.

For every test user (15 sentences each in Aalto):
  enrolment = their first E sentences  (E in --enroll)
  probe     = sentences [Emax, Emax+P)  (P in --probe; the same probe sentences for every E)
Long inputs are split into chunks of <= 3 sentences (the training length),
embedded, and averaged into one template / probe vector.
A second curve truncates the probe to its first N keystrokes (--keys).

Reports EER, FNMR @ 1% FMR, and rank-1 identification at several gallery sizes,
plus the median typing time the amounts correspond to.

    python scripts/min_reference.py --run runs/aalto_conformer_24k
"""

import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from keyembed.data.dataset import Corpus
from keyembed.data.features import TimingPrior
from keyembed.eval.metrics import eer, fnmr_at_fmr
from keyembed.eval.protocol import embed_items
from keyembed.eval.templates import embed_groups as _embed_groups
from keyembed.models import build_model
from keyembed.utils import dump_json, resolve


def embed_groups(model, corpus, prior, users, ranges, device, max_len=512, workers=6):
    """ranges[u] -> list of sessions; one normalised vector per user (mean of <=3-sentence chunk embeddings)."""
    return _embed_groups(model, corpus, prior, [(si, u, s) for (si, u), s in zip(users, ranges)], device,
                         max_len=max_len, workers=workers)


def score(T: torch.Tensor, Q: torch.Tensor, galleries, seed=0, n_imp=20):
    U = T.shape[0]
    gen = (T * Q).sum(-1).numpy()
    rng = np.random.default_rng(seed)
    o = rng.integers(0, U - 1, size=(U, n_imp))
    o += o >= np.arange(U)[:, None]
    imp = (T[:, None, :] * Q[torch.as_tensor(o)]).sum(-1).numpy().ravel()
    f = fnmr_at_fmr(gen, imp)
    res = {"eer": eer(gen, imp), "fnmr@fmr1%": f[0.01], "fnmr@fmr0.1%": f[0.001]}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Tg, Qg = T.to(dev), Q.to(dev)
    for G in galleries:
        g = min(G, U)
        idx = torch.as_tensor(np.sort(np.random.default_rng(seed + G).choice(U, size=g, replace=False)), device=dev)
        S = Qg[idx] @ Tg[idx].t()
        res[f"rank1@{g}"] = float((S.argmax(1) == torch.arange(g, device=dev)).float().mean())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--enroll", default="1,2,3,5,8")
    ap.add_argument("--probe", default="1,2,3,5,7")
    ap.add_argument("--keys", default="10,20,30,50,75,100,150,200")
    ap.add_argument("--keys-enroll", default="1,3,5", help="enrolment sizes for the keystroke curve")
    ap.add_argument("--galleries", default="100,1000,15000")
    ap.add_argument("--max-users", type=int, default=0)
    a = ap.parse_args()
    Es = [int(x) for x in a.enroll.split(",")]
    Ps = [int(x) for x in a.probe.split(",")]
    Ks = [int(x) for x in a.keys.split(",")]
    KEs = [int(x) for x in a.keys_enroll.split(",")]
    Gs = [int(x) for x in a.galleries.split(",")]

    run = resolve(a.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run / "best.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model"]).to(device).eval()
    model.load_state_dict(ckpt["model"])
    prior = TimingPrior.load(run / "prior.npz")
    corpus = Corpus(cfg["data"]["stores"], cfg["data"].get("split"), int(cfg["data"].get("min_train_sessions", 2)))
    Emax, Pmax = max(Es + KEs), max(Ps)
    users = [(int(si), int(u)) for si, u in corpus.splits["test"]
             if corpus.stores[si].sessions_per_user()[u] >= Emax + Pmax]
    if a.max_users:
        users = users[: a.max_users]
    U = len(users)
    sess = [corpus.user_sessions(si, u) for si, u in users]
    store = corpus.stores[0]
    # typing time per sentence (first press -> last release), for the "seconds of typing" column
    durs, keys_per = [], []
    for s in sess[:2000]:
        for x in s[:Emax + Pmax]:
            k, p, r = store.session(int(x))
            durs.append((r.max() - p.min()) / 1000.0)
            keys_per.append(k.size)
    sec, kps = float(np.median(durs)), float(np.median(keys_per))
    print(f"{U} unseen users; median sentence = {kps:.0f} keystrokes, {sec:.1f} s of typing")

    out = {"run": str(run), "users": U, "median_sentence_keys": kps, "median_sentence_seconds": sec,
           "grid": [], "keys_curve": []}
    templates = {E: embed_groups(model, corpus, prior, users, [s[:E] for s in sess], device) for E in sorted(set(Es + KEs))}
    probes = {P: embed_groups(model, corpus, prior, users, [s[Emax:Emax + P] for s in sess], device) for P in Ps}

    print("\nsentence grid (rows: enrolment sentences, cols: probe sentences) - EER / rank-1 among all users")
    print("E\\P " + "".join(f"{P:>18}" for P in Ps))
    for E in Es:
        line = f"{E:<4}"
        for P in Ps:
            r = score(templates[E], probes[P], Gs)
            r.update({"enroll_sentences": E, "probe_sentences": P,
                      "enroll_seconds": E * sec, "probe_seconds": P * sec})
            out["grid"].append(r)
            line += f"   {100 * r['eer']:5.2f}% / {100 * r[f'rank1@{min(Gs[-1], U)}']:5.1f}%"
        print(line, flush=True)

    print("\nkeystroke curve (probe truncated to its first N keys)")
    for N in Ks:
        # one chunk of up to 5 probe sentences, truncated to N keystrokes
        items = [(si, u, tuple(int(x) for x in s[Emax:Emax + 5])) for (si, u), s in zip(users, sess)]
        Q = F.normalize(embed_items(model, corpus, items, prior, N, device, batch_size=512, num_workers=6), dim=-1)
        for E in KEs:
            r = score(templates[E], Q, Gs)
            r.update({"enroll_sentences": E, "probe_keys": N, "probe_seconds": N / kps * sec})
            out["keys_curve"].append(r)
            print(f"  probe {N:>3} keys (~{N / kps * sec:4.1f}s), enrol {E} sent.: EER {100 * r['eer']:5.2f}%  "
                  f"FNMR@1% {100 * r['fnmr@fmr1%']:5.2f}%  rank-1@1000 {100 * r.get('rank1@1000', float('nan')):5.1f}%", flush=True)
    dump_json(out, run / "min_reference.json")
    print(f"\nsaved {run / 'min_reference.json'}")


if __name__ == "__main__":
    main()
