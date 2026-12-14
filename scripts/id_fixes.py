"""No-training fixes for large-gallery identification, on the cached embeddings of scripts/id_scaling.py.
CPU only (a few seconds per variant).

Training people are split in two halves: transforms are fitted on one half (FIT) and the other half are the
decoys (DEC), so no transform has seen the decoys. Probes and their own templates are the 2,000 unseen people.

Variants (applied to probes and all templates alike):
  cosine     as trained
  centre     subtract the mean FIT template, re-normalise
  zca        centre + whiten with the FIT templates' covariance (shrinkage 0.1), re-normalise
  wccn       centre + whiten with the within-person covariance of FIT people's single sentences, re-normalise
  +csls      subtract each template's hubness (mean of its top-10 cosines to a cohort of 20k FIT templates);
             for open-set the probe's own hubness is subtracted too (it does not change rank)

    python scripts/id_fixes.py --run runs/kvc_desktop_supcon
"""

import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from keyembed.utils import dump_json, resolve

torch.set_num_threads(16)


def inv_sqrt(C, shrink):
    C = (1 - shrink) * C + shrink * torch.eye(C.shape[0]) * C.diagonal().mean()
    w, V = torch.linalg.eigh(C)
    return V @ torch.diag(w.clamp_min(1e-8).rsqrt()) @ V.t()


def topk_mean(X, cohort, k=10, chunk=4096):
    return torch.cat([(X[i:i + chunk] @ cohort.t()).topk(k, dim=1).values.mean(1) for i in range(0, len(X), chunk)])


def evaluate(probes, owner, T_own, T_dec, sizes, h_own=None, h_dec=None, h_prb=None):
    gen = (probes * T_own[owner]).sum(-1)
    if h_own is not None:
        gen = gen - h_own[owner] - h_prb
    out = {}
    for N in sizes:
        greater = torch.zeros(len(probes), dtype=torch.long)
        mx = torch.full((len(probes),), -1e9)
        for i in range(0, len(probes), 1024):
            S = probes[i:i + 1024] @ T_dec[:N - 1].t()
            if h_dec is not None:
                S = S - h_dec[None, :N - 1] - h_prb[i:i + 1024, None]
            greater[i:i + 1024] = (S > gen[i:i + 1024, None]).sum(1)
            mx[i:i + 1024] = S.max(1).values
        rank = greater + 1
        t = torch.quantile(mx, 0.99)
        out[N] = {"rank1": float((rank == 1).float().mean()), "rank10": float((rank <= 10).float().mean()),
                  "fnir@fpir1%": float(1 - ((gen >= t) & (rank == 1)).float().mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--enroll", type=int, default=5)
    a = ap.parse_args()
    run = resolve(a.run)
    E = a.enroll
    ve = torch.load(run / "id_cache_val_10.pt")                  # [V, 10, D] normalised sentences, unseen people
    te = torch.load(run / f"id_cache_train_{E}.pt")              # [T, E, D] training people
    half = te.shape[0] // 2
    dec, fit = te[:half], te[half:]
    T_dec, T_fit = dec.mean(1), fit.mean(1)                      # templates (mean of normalised sentences)
    sizes = [10_000, 50_000, half + 1]

    mu = T_fit.mean(0)
    C_tot = torch.cov((T_fit - mu).t())
    Xw = (fit - fit.mean(1, keepdim=True)).reshape(-1, fit.shape[-1])
    C_wit = Xw.t() @ Xw / Xw.shape[0]
    W_zca, W_wccn = inv_sqrt(C_tot, 0.1), inv_sqrt(C_wit, 0.1)
    transforms = {
        "cosine": lambda x: x,
        "centre": lambda x: F.normalize(x - mu, dim=-1),
        "zca": lambda x: F.normalize((x - mu) @ W_zca, dim=-1),
        "wccn": lambda x: F.normalize((x - mu) @ W_wccn, dim=-1),
    }
    res = {}
    for P in (1, 5):
        n = 5 // P
        prb_raw = torch.stack([ve[:, E + j * P:E + (j + 1) * P].mean(1) for j in range(n)], 1).reshape(-1, ve.shape[-1])
        owner = torch.arange(ve.shape[0]).repeat_interleave(n)
        for name, tf in transforms.items():
            # sentences are transformed first, then averaged into templates / multi-sentence probes
            T_own = tf(ve[:, :E].reshape(-1, ve.shape[-1])).view(ve.shape[0], E, -1).mean(1)
            Td = tf(dec.reshape(-1, dec.shape[-1])).view(dec.shape[0], E, -1).mean(1)
            prb = tf(torch.stack([ve[:, E + j * P:E + (j + 1) * P] for j in range(n)], 1)
                     .reshape(-1, ve.shape[-1])).view(-1, P, ve.shape[-1]).mean(1)
            for csls in (False, True):
                key = f"P{P} {name}{' +csls' if csls else ''}"
                if csls:
                    coh = tf(fit[:20_000].reshape(-1, fit.shape[-1])).view(-1, E, fit.shape[-1]).mean(1)
                    coh = F.normalize(coh, dim=-1)
                    hk = lambda X: topk_mean(F.normalize(X, dim=-1), coh)          # noqa: E731
                    r = evaluate(prb, owner, T_own, Td, sizes, hk(T_own), hk(Td), hk(prb))
                else:
                    r = evaluate(prb, owner, T_own, Td, sizes)
                res[key] = r
                print(key.ljust(24), "  ".join(f"N={N:>6,}: r1 {v['rank1']*100:5.1f} r10 {v['rank10']*100:5.1f} "
                                             f"FNIR {v['fnir@fpir1%']*100:5.1f}" for N, v in r.items()), flush=True)
    dump_json(res, run / "id_fixes.json")


if __name__ == "__main__":
    main()
