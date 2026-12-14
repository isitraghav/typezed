"""How does 1:N identification hold up as the gallery grows from 100 to 100k+ people?

Unseen people: the 2,000 validation users (never trained on). Each is enrolled with their first E
sentences (template = mean of the single-sentence embeddings, so template . probe = the mean cosine over
the enrolment sentences, as KVC scores it); probes are their remaining sentences, one sentence (P = 1)
or the mean of P sentences.

Two kinds of gallery:
  val    the first N validation users (all unseen); N <= 2,000.
  train  the probe's own template + N - 1 *training* users as distractors (enrolled the same way);
         N up to ~113k. Training users were seen in training, so this is checked against `val` at the
         sizes both reach: if the curves agree there, the training-user curve is a fair estimate beyond.

Reports per N: closed-set rank-1 / rank-10 accuracy, and open-set FNIR at FPIR = 1 % and 0.1 %
(the threshold is set on non-mated searches: the probe against the distractors alone).

    python scripts/id_scaling.py --run runs/kvc_desktop_supcon --out paper/ours/data/id_scaling_desktop.json
"""

import argparse
import json
import time

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from keyembed.data.dataset import Corpus, EvalDataset, collate
from keyembed.utils import dump_json, resolve


TOKENS_PER_BATCH = 96_000   # keys per batch after padding: ~1 GB of activations at width 256, safe on 6 GB


def embed_sentences(model, corpus, prior, users, n, device, cache=None):
    """Normalised single-sentence embeddings [len(users), n, D] of each user's first n sessions.
    Fast path: sentences sorted by length and packed to a token budget (almost no padding), 8 data
    workers, bf16 inference. ``cache``: a .pt path to save to / load from."""
    if cache is not None and cache.exists():
        e = torch.load(cache)
        print(f"  loaded {cache.name}", flush=True)
        return e
    items = [(si, u, (int(s),)) for si, u in users for s in corpus.user_sessions(si, u)[:n]]
    lens = np.array([min(int(corpus.stores[si].offsets[s[0] + 1] - corpus.stores[si].offsets[s[0]]), 512)
                     for si, _, s in items])
    order = np.argsort(-lens, kind="stable")                      # longest first: any OOM shows at once
    batches, i = [], 0
    while i < len(order):
        b = max(1, TOKENS_PER_BATCH // max(int(lens[order[i]]), 1))
        batches.append(order[i:i + b].tolist())
        i += b
    ds = EvalDataset(corpus, items, prior, 512)
    loader = DataLoader(ds, batch_sampler=batches, collate_fn=collate, num_workers=4, pin_memory=True,
                        prefetch_factor=4)
    out = torch.empty(len(items), model.emb_dim)
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    t0, done = time.time(), 0
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp, enabled=device.type == "cuda"):
        for bi, b in enumerate(loader):
            e = model(b["keys"].to(device, non_blocking=True), b["cont"].to(device, non_blocking=True),
                      b["mask"].to(device, non_blocking=True))["emb"]
            out[batches[bi]] = e.float().cpu()
            done += len(batches[bi])
            if bi % 50 == 0 or done == len(items):
                r = done / max(time.time() - t0, 1e-6)
                print(f"  embedded {done:,} / {len(items):,}  ({r:,.0f}/s, ~{(len(items) - done) / r / 60:.1f} min left)",
                      flush=True)
    e = F.normalize(out, dim=-1).view(len(users), n, -1)
    if cache is not None:
        torch.save(e, cache)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--enroll", type=int, default=5)
    ap.add_argument("--probe", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--sizes", default="100,1000,2000,5000,10000,20000,50000,100000,all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--decoys", default="train", help="split the decoys come from: train | heldout_train")
    ap.add_argument("--exclude-train", type=int, default=None,
                    help="data.split.exclude_train for this test (e.g. 40000, to match configs/ft_id)")
    a = ap.parse_args()

    from kvc_compare import load
    # exact fp32 scores: with TF32 a person's own template could beat its own genuine score by rounding
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = resolve(a.run)
    model, prior, metric, cfg = load(run, device)
    assert metric == "cosine"
    model.eval()
    split = dict(cfg["data"].get("split") or {})
    if a.exclude_train is not None:
        split["exclude_train"] = a.exclude_train
    corpus = Corpus(cfg["data"]["stores"], split, int(cfg["data"].get("min_train_sessions", 2)))
    E, Pmax = a.enroll, max(a.probe)
    spu = {si: s.sessions_per_user() for si, s in enumerate(corpus.stores)}
    val = [(int(si), int(u)) for si, u in corpus.splits["val"] if spu[int(si)][int(u)] >= E + Pmax]
    tr = [(int(si), int(u)) for si, u in corpus.splits[a.decoys] if spu[int(si)][int(u)] >= E]
    rng = np.random.default_rng(0)
    val = [val[i] for i in rng.permutation(len(val))]
    tr = [tr[i] for i in rng.permutation(len(tr))]
    print(f"unseen people {len(val)}, training-user distractors {len(tr)}", flush=True)

    ve = embed_sentences(model, corpus, prior, val, E + Pmax, device, run / f"id_cache_val_{E + Pmax}.pt")
    print("unseen people embedded", flush=True)
    te = embed_sentences(model, corpus, prior, tr, E, device, run / f"id_cache_{a.decoys}{a.exclude_train or ''}_{E}.pt")
    print("distractors embedded", flush=True)
    T_val = ve[:, :E].mean(1).to(device)                                           # templates [V, D]
    T_tr = te.mean(1).to(device)                                                   # [T, D]
    del te
    V = len(val)
    sizes = [s for s in a.sizes.split(",")]
    res = {"run": str(a.run), "enroll": E, "unseen_people": V, "distractors": len(tr), "results": []}

    for P in a.probe:
        n_probe = Pmax // P                                                        # disjoint probes per user
        probes = torch.stack([ve[:, E + j * P:E + (j + 1) * P].mean(1) for j in range(n_probe)], 1)  # [V, n, D]
        owner = torch.arange(V).repeat_interleave(n_probe)
        pr = probes.reshape(-1, probes.shape[-1]).to(device)
        gen = (pr * T_val[owner.to(device)]).sum(-1)                               # genuine score per probe

        # --- val gallery: first N unseen people, probes of those people only
        for s in sizes:
            N = V if s == "all" else int(s)
            if N > V or (s == "all" and str(V) in sizes):
                continue
            sel = owner < N
            S = pr[sel.to(device)] @ T_val[:N].t()
            g = gen[sel.to(device)]
            own = owner[sel].to(device)
            S_nm = S.clone()
            S_nm[torch.arange(len(own), device=device), own] = -9.0               # non-mated: own template removed
            rank = (S_nm > g[:, None]).sum(1) + 1                                 # strangers above the genuine score
            mx = S_nm.max(1).values
            row = {"gallery": "val", "probe_sentences": P, "N": N, "probes": int(len(g))}
            row.update(_open_closed(rank, g, mx))
            res["results"].append(row)
            print(json.dumps(row), flush=True)

        # --- training-user distractors: own template + N - 1 distractors
        for s in sizes:
            N = len(tr) + 1 if s == "all" else int(s)
            if N - 1 > len(tr):
                continue
            ranks, mxs = [], []
            for i in range(0, len(pr), 2048):
                S = pr[i:i + 2048] @ T_tr[:N - 1].t()
                ranks.append((S > gen[i:i + 2048, None]).sum(1) + 1)
                mxs.append(S.max(1).values)
            row = {"gallery": "train", "probe_sentences": P, "N": N, "probes": int(len(pr))}
            row.update(_open_closed(torch.cat(ranks), gen, torch.cat(mxs)))
            res["results"].append(row)
            print(json.dumps(row), flush=True)
    dump_json(res, resolve(a.out))


def _open_closed(rank, gen, nonmated_max):
    out = {"rank1": float((rank == 1).float().mean()), "rank10": float((rank <= 10).float().mean())}
    for fpir in (0.01, 0.001):
        t = torch.quantile(nonmated_max.float(), 1 - fpir)
        out[f"fnir@fpir{fpir:g}"] = float(1 - ((gen >= t) & (rank == 1)).float().mean())
        out[f"thr@fpir{fpir:g}"] = float(t)
    return out


if __name__ == "__main__":
    main()
