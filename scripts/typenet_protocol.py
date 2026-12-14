"""Scores under the TypeNet evaluation protocol (Acien et al., TBIOM 2021), which
Momeni & BabaAli (Soft Computing 2025) and other Aalto-desktop papers also use. It lets
typezed be compared with their published tables:

* k test users (default 1,000), unseen in training; each has 15 sentences.
* Every sentence is truncated to its first M keystrokes (M = 50 or 100).
* Gallery: the first G of the first 10 sentences (G = 1, 2, 5, 7, 10). Queries: the last 5.
* Score: similarity to each gallery sample, averaged over the G samples.
* Genuine: 5 scores per user. Impostors: one query sample from each of the other k-1 users.
* EER per user, averaged over users (what TypeNet reports; Momeni & BabaAli call it
  "adaptive EER"), plus global EER (a single threshold for everyone).

The user subset is drawn --repeats times; mean and standard deviation are reported.

    python scripts/typenet_protocol.py
"""

import argparse

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from kvc_compare import DEFAULT_RUNS, LABEL, load
from keyembed.data.dataset import Corpus
from keyembed.eval.metrics import eer
from keyembed.eval.protocol import embed_items, similarity
from keyembed.utils import dump_json, resolve

GS = [1, 2, 5, 7, 10]
MS = [50, 100]
# Published, TypeNet protocol, Aalto desktop, k=1000, per-user ("adaptive") EER %
PUBLISHED = {
    "TypeNet (Acien et al. 2021)": {50: [5.4, 3.6, 2.2, 1.8, 1.6], 100: [4.2, 2.7, 1.6, 1.4, 1.2]},
    "Transformer (Momeni & BabaAli 2025)": {50: [0.0756, 0.0389, 0.0214, 0.0191, 0.0163],
                                             100: [0.0633, 0.0344, 0.0183, 0.0165, 0.0152]},
}
PUBLISHED_GLOBAL = {"Transformer (Momeni & BabaAli 2025)": {50: {1: 0.4634, 5: 0.1754, 10: 0.1342}}}


def fast_eer_per_user(gen, imp):
    """gen [k, 5], imp [k, k-1] -> mean per-user EER."""
    return float(np.nanmean([eer(gen[u], imp[u]) for u in range(gen.shape[0])]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=",".join(r for r in DEFAULT_RUNS if "type2branch" not in r))
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="runs/typenet_protocol")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)

    _, _, _, cfg0 = load(resolve(DEFAULT_RUNS[0]), "cpu")
    corpus = Corpus(cfg0["data"]["stores"], cfg0["data"].get("split"), int(cfg0["data"].get("min_train_sessions", 2)))
    spu = [s.sessions_per_user() for s in corpus.stores]
    users_all = [(int(si), int(u)) for si, u in corpus.splits["test"] if spu[si][u] >= 15]
    rng = np.random.default_rng(0)
    subsets = [np.sort(rng.choice(len(users_all), a.k, replace=False)) for _ in range(a.repeats)]
    need = sorted(set(np.concatenate(subsets).tolist()))
    pos = {u: i for i, u in enumerate(need)}
    users = [users_all[i] for i in need]
    items = [(si, u, (int(s),)) for si, u in users for s in corpus.user_sessions(si, u)[:15]]
    imp_pick = [rng.integers(0, 5, size=a.k) for _ in range(a.repeats)]   # which query of each impostor user
    print(f"{len(users)} distinct users across {a.repeats} subsets of k={a.k}")

    res = {"k": a.k, "repeats": a.repeats, "models": {}}
    for r in a.runs.split(","):
        run = resolve(r)
        model, prior, metric, _ = load(run, device)
        out = {}
        for M in MS:
            emb = embed_items(model, corpus, items, prior, max_len=M, device=device, batch_size=512)
            if metric == "cosine":
                emb = F.normalize(emb, dim=-1)
            emb = emb.view(len(users), 15, -1).to(device)
            for G in GS:
                pu, gl = [], []
                for sub, pick in zip(subsets, imp_pick):
                    e = emb[torch.as_tensor([pos[i] for i in sub], device=device)]   # [k, 15, D]
                    gal, qry = e[:, :G], e[:, 10:15]
                    gen = similarity(qry, gal, metric).mean(-1)                      # [k, 5]
                    q1 = qry[torch.arange(a.k, device=device), torch.as_tensor(pick, device=device)]  # [k, D]
                    # impostor score of user j's query against user u's gallery, all pairs: [k(u), k(j)]
                    s = similarity(q1[None].expand(a.k, -1, -1), gal, metric).mean(-1)
                    s.fill_diagonal_(float("nan"))
                    g_np, s_np = gen.cpu().numpy(), s.cpu().numpy()
                    imp = s_np[~np.eye(a.k, dtype=bool)].reshape(a.k, a.k - 1)
                    pu.append(fast_eer_per_user(g_np, imp))
                    gl.append(eer(g_np.ravel(), imp.ravel()))
                out[f"M{M}_G{G}"] = {"per_user_eer": float(np.mean(pu)), "per_user_sd": float(np.std(pu)),
                                     "global_eer": float(np.mean(gl)), "global_sd": float(np.std(gl))}
            print(run.name, M, {G: f"{100 * out[f'M{M}_G{G}']['per_user_eer']:.3f}/{100 * out[f'M{M}_G{G}']['global_eer']:.3f}"
                                for G in GS})
        res["models"][run.name] = {"label": LABEL.get(run.name, run.name), "G": out}
        del model
        torch.cuda.empty_cache()

    L = ["# TypeNet protocol (Aalto desktop, k = %d test users, %d random draws)" % (a.k, a.repeats), "",
         "Per-user EER %% (TypeNet's metric; Momeni & BabaAli's \"adaptive EER\"). Our rows: our unseen "
         "test users. Published rows: their own test users under the same protocol.", ""]
    for M in MS:
        L += [f"## M = {M} keystrokes", "", "| Model | " + " | ".join(f"G={G}" for G in GS) + " |",
              "|---|" + "---|" * len(GS)]
        for name, m in res["models"].items():
            L.append(f"| {m['label']} | " + " | ".join(f"{100 * m['G'][f'M{M}_G{G}']['per_user_eer']:.3f}" for G in GS) + " |")
        for label, v in PUBLISHED.items():
            L.append(f"| *{label}, published* | " + " | ".join(f"{x:g}" for x in v[M]) + " |")
        L.append("")
    L += ["## Global EER % (one threshold), M = 50", "", "| Model | " + " | ".join(f"G={G}" for G in GS) + " |",
          "|---|" + "---|" * len(GS)]
    for name, m in res["models"].items():
        L.append(f"| {m['label']} | " + " | ".join(f"{100 * m['G'][f'M50_G{G}']['global_eer']:.3f}" for G in GS) + " |")
    for label, v in PUBLISHED_GLOBAL.items():
        L.append(f"| *{label}, published* | " + " | ".join(f"{v[50][G]:g}" if G in v[50] else "-" for G in GS) + " |")
    text = "\n".join(L) + "\n"
    print(text)
    out = resolve(a.out)
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    dump_json(res, out.with_suffix(".json"))


if __name__ == "__main__":
    main()
