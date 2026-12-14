"""Identification with the ensemble of trained desktop models, and sequential (stop-when-sure) probes.
GPU if available (else CPU), from the embedding caches written by scripts/id_scaling.py (runs/<run>/id_cache_*.pt).

Fusion: score = sum_i w_i * cosine_i (as scripts/kvc_final.py fuses scores), done by concatenating
sqrt(w_i)-scaled normalised embeddings. The primary weights are 1:1:4 (fewshot : w256 : supcon), chosen
on verification before this test; the other weights are exploratory.

Sequential: each unseen person's probe grows one sentence at a time (k = 1..5, probe = mean of the
first k). After each sentence, search the full gallery; stop when top-1 minus top-2 >= tau, or at k = 5.
Reports rank-1 accuracy and the mean number of sentences typed, per tau.

    python scripts/id_ensemble.py
    # with arm B, against the 40k held-out decoys (caches from id_scaling.py --decoys heldout_train --exclude-train 40000)
    python scripts/id_ensemble.py --runs kvc_desktop_fewshot,kvc_desktop_w256,kvc_desktop_supcon,ft_id_B_supcon_aam \
        --decoys heldout_train40000 --weights "B alone=0:0:0:1,supcon alone=0:0:1:0,1:1:4:0=1:1:4:0,1:1:0:4=1:1:0:4" \
        --out runs/ft_id/id_ensemble_B.json
"""

import argparse

import _bootstrap  # noqa: F401
import torch

from keyembed.utils import dump_json, resolve

torch.set_num_threads(16)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = False      # exact scores (see id_scaling.py)
RUNS = ["kvc_desktop_fewshot", "kvc_desktop_w256", "kvc_desktop_supcon"]
E = 5


def load(run, decoys="train"):
    r = resolve("runs") / run
    return torch.load(r / "id_cache_val_10.pt"), torch.load(r / f"id_cache_{decoys}_5.pt")


def fuse(parts, w):
    return torch.cat([p * (wi ** 0.5) for p, wi in zip(parts, w) if wi > 0], -1)


def search(prb, owner, T_own, T_dec, N):
    """rank-1, rank-10, and per-probe (correct, gap) against own template + N - 1 decoys."""
    g = (prb * T_own[owner]).sum(-1)
    correct, gap, r10 = [], [], []
    for i in range(0, len(prb), 1024):
        S = torch.cat([g[i:i + 1024, None], prb[i:i + 1024] @ T_dec[:N - 1].t()], 1)
        top = S.topk(10, dim=1)
        correct.append(top.indices[:, 0] == 0)
        r10.append((top.indices == 0).any(1))
        gap.append(top.values[:, 0] - top.values[:, 1])
    return torch.cat(correct), torch.cat(r10), torch.cat(gap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=",".join(RUNS))
    ap.add_argument("--decoys", default="train", help="cache name: train | heldout_train40000")
    ap.add_argument("--weights", default="", help='"name=w1:w2:...,name2=..." (default: the original set)')
    ap.add_argument("--seq", default="supcon alone,ensemble 1:1:4 (primary)", help="weight names to run sequentially")
    ap.add_argument("--out", default="paper/ours/data/id_ensemble_desktop.json")
    a = ap.parse_args()
    caches = [load(r, a.decoys) for r in a.runs.split(",")]
    V = caches[0][0].shape[0]
    assert all(c[0].shape[:2] == caches[0][0].shape[:2] and c[1].shape[:2] == caches[0][1].shape[:2] for c in caches)
    res = {"runs": a.runs.split(","), "decoys": a.decoys, "fixed": {}, "sequential": {}}
    weights = {"supcon alone": (0, 0, 1), "ensemble 1:1:4 (primary)": (1, 1, 4), "1:1:1": (1, 1, 1),
               "w256+supcon 1:4": (0, 1, 4), "fewshot alone": (1, 0, 0), "w256 alone": (0, 1, 0)}
    if a.weights:
        weights = {kv.split("=")[0]: tuple(float(x) for x in kv.split("=")[1].split(":")) for kv in a.weights.split(",")}
    NALL = caches[0][1].shape[0] + 1
    for name, w in weights.items():
        tot = sum(w)
        w = [x / tot for x in w]
        ve = fuse([c[0] for c in caches], w)
        te = fuse([c[1] for c in caches], w)
        T_own, T_dec = ve[:, :E].mean(1).to(DEV), te.mean(1).to(DEV)
        ve = ve.to(DEV)
        del te
        row = {}
        for P in (1, 5):
            n = 5 // P
            prb = torch.stack([ve[:, E + j * P:E + (j + 1) * P].mean(1) for j in range(n)], 1).reshape(-1, ve.shape[-1])
            owner = torch.arange(V, device=DEV).repeat_interleave(n)
            for N in (10_000, NALL):
                c, r10, _ = search(prb, owner, T_own, T_dec, N)
                row[f"P{P} N{N}"] = {"rank1": float(c.float().mean()), "rank10": float(r10.float().mean())}
        res["fixed"][name] = row
        print(name.ljust(26), "  ".join(f"{k}: r1 {v['rank1']*100:5.1f} r10 {v['rank10']*100:5.1f}" for k, v in row.items()),
              flush=True)

        if name in a.seq.split(","):
            owner = torch.arange(V, device=DEV)
            per_k = [tuple(t.cpu() for t in search(ve[:, E:E + k].mean(1), owner, T_own, T_dec, NALL))
                     for k in range(1, 6)]
            seq = {}
            for tau in (0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 1.0):
                done = torch.zeros(V, dtype=torch.bool)
                used = torch.full((V,), 5)
                ok = torch.zeros(V, dtype=torch.bool)
                for k, (c, _, gap) in enumerate(per_k, start=1):
                    stop = ~done & ((gap >= tau) | (k == 5))
                    ok[stop], used[stop] = c[stop], k
                    done |= stop
                seq[tau] = {"rank1": float(ok.float().mean()), "mean_sentences": float(used.float().mean())}
                print(f"   sequential tau {tau:<5}: rank-1 {seq[tau]['rank1']*100:5.1f}  mean sentences "
                      f"{seq[tau]['mean_sentences']:.2f}", flush=True)
            res["sequential"][name] = seq
    dump_json(res, resolve(a.out))


if __name__ == "__main__":
    main()
