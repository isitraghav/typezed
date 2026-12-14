"""Is a model recognising the person or the device? KVC-style scores with impostors matched on device.

The timestamps carry a device fingerprint: many users' key-press and release times sit on a
grid (8 ms for 125 Hz USB keyboard polling, also 4, 2 and ~16 ms), others have none. The
training augmentations (+-4 ms jitter, timer quantisation, tempo) hide such cues; a model
trained without them could tell users apart by their keyboard. So each user gets a device
class from the data and the metadata:

* timer grid: the largest period P in {16.667, 16, 15.625, 10, 8, 5, 4, 2} ms on which the
  user's intervals line up (Rayleigh statistic |mean exp(2 pi i d / P)| > 0.5 over all press-press
  and hold intervals of their 15 sentences); "1" if none;
* KEYBOARD_TYPE (full / laptop / on-screen / small) and LAYOUT (qwerty, azerty, ...).

and the KVC protocol (validation users, G = 1, 2, 5, 10 one-sentence enrolment samples, 10
genuine probes, one probe sentence from each of 20 impostors) is scored with impostors drawn

* ``random``: from all other users;
* ``same_device``: from users with the same grid, keyboard type and layout;
* ``same_grid`` / ``other_grid``: same / different timer grid only;
* ``kvc``: the KVC demographic impostors (as in runs/fewshot_val.md).

If a model's accuracy rests on device cues, its EER rises much more from ``random`` to
``same_device`` than a model that cannot see them. Comparing a model trained with and without
augmentation under ``same_device`` impostors measures the gain that does not come from the device.

    python scripts/device_check.py --runs runs/fs_final60k_s0,runs/fs_final60k_noaug_s0
    -> runs/device_check.{json,md}
"""

import argparse

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from keyembed.data.dataset import Corpus
from keyembed.eval.kvc import _metrics, kvc_trials, score_all
from keyembed.eval.protocol import embed_items
from keyembed.utils import dump_json, resolve
from kvc_compare import load

PERIODS = (16.667, 16.0, 15.625, 10.0, 8.0, 5.0, 4.0, 2.0)   # largest first
GS = (1, 2, 5, 10)
N_IMP = 20


def timer_grid(store, sessions) -> str:
    d = []
    for s in sessions:
        _, press, release = store.session(s)
        d.append(np.diff(press))
        d.append(release - press)
    d = np.concatenate(d).astype(np.float64)
    d = d[(d > 0) & (d < 2000)]
    for p in PERIODS:
        if abs(np.mean(np.exp(2j * np.pi * d / p))) > 0.5:
            return f"{p:g}"
    return "1"


def draw(pools, rng, n=N_IMP, fallbacks=()):
    """pools: candidate indices per user (user excluded) -> [U, n] impostors and the number of users whose
    pool had fewer than n candidates. Such users fall back to the first of `fallbacks` (lists of pools
    like `pools`, coarser matching) with at least n candidates, else draw with replacement."""
    out, short = np.zeros((len(pools), n), dtype=np.int64), 0
    for u, pool in enumerate(pools):
        if len(pool) < n:
            short += 1
            pool = next((fb[u] for fb in fallbacks if len(fb[u]) >= n), pool if len(pool) else fallbacks[-1][u])
        out[u] = rng.choice(pool, n, replace=len(pool) < n)
    return out, short


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--label", action="append", default=[])
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="runs/device_check")
    a = ap.parse_args()
    runs = [resolve(r) for r in a.runs.split(",")]
    labels = a.label + [r.name for r in runs[len(a.label):]]
    dev = torch.device(a.device)

    cfg = torch.load(runs[0] / "best.pt", map_location="cpu", weights_only=False)["config"]
    corpus = Corpus(cfg["data"]["stores"], cfg["data"]["split"], int(cfg["data"]["min_train_sessions"]))
    t = kvc_trials(corpus, a.split)
    U = t.n_users
    sess = {u: [it[2][0] for it in t.items[u * 15:(u + 1) * 15]] for u in range(U)}
    grid = np.array([timer_grid(corpus.stores[si], sess[i]) for i, (si, u) in enumerate(t.users)])
    meta = [corpus.stores[si].user_meta[u] for si, u in t.users]
    kb = np.array([str(m.get("KEYBOARD_TYPE", "?")) for m in meta])
    lay = np.array([str(m.get("LAYOUT", "?")) for m in meta])
    devc = np.array([f"{g}|{k}|{l}" for g, k, l in zip(grid, kb, lay)])
    every = np.arange(U)
    gk = np.array([f"{g}|{k}" for g, k in zip(grid, kb)])
    pools = {
        "random": [every[every != u] for u in range(U)],
        "same_device": [np.nonzero((devc == devc[u]) & (every != u))[0] for u in range(U)],
        "same_grid": [np.nonzero((grid == grid[u]) & (every != u))[0] for u in range(U)],
        "other_grid": [np.nonzero(grid != grid[u])[0] for u in range(U)],
    }
    rng = np.random.default_rng(0)
    imps = {"kvc": (t.imp_users, 0)}
    coarser = [[np.nonzero((gk == gk[u]) & (every != u))[0] for u in range(U)], pools["same_grid"], pools["random"]]
    for name, pl in pools.items():
        imps[name] = draw(pl, rng, fallbacks=coarser if name == "same_device" else (pools["random"],))
    vals, counts = np.unique(grid, return_counts=True)
    res = {"split": a.split, "n_users": U, "timer_grid_users": dict(zip(vals.tolist(), counts.tolist())),
           "keyboard_users": dict(zip(*[x.tolist() for x in np.unique(kb, return_counts=True)])),
           "short_pools": {k: int(v[1]) for k, v in imps.items()}, "models": {}}
    print(res["timer_grid_users"], res["short_pools"])

    for run, label in zip(runs, labels):
        model, prior, metric, _ = load(run, dev)
        raw = embed_items(model, corpus, t.items, prior, max_len=512, device=dev, batch_size=256)
        emb = (F.normalize(raw, dim=-1) if metric == "cosine" else raw).view(U, 15, -1).to(dev)
        del model
        r = {}
        for cond, (iu, _) in imps.items():
            r[cond] = {}
            for G in GS:
                g, i = score_all(emb, G, iu, t.imp_which, metric)
                m = _metrics(g.cpu().numpy() if torch.is_tensor(g) else g, i.cpu().numpy() if torch.is_tensor(i) else i)
                r[cond][G] = {"global_eer": m["global_eer"], "per_subject_eer": m["per_subject_eer"]}
        res["models"][label] = {"run": run.name, "scores": r}
        print(label, {c: f"{100 * v[1]['global_eer']:.2f}" for c, v in r.items()})
        del emb, raw
        torch.cuda.empty_cache() if dev.type == "cuda" else None

    dump_json(res, resolve(a.out + ".json"))
    conds = list(imps)
    L = ["# Person or device? Impostors matched on device (validation users)", "",
         "Global / per-subject EER %, KVC rules (one-sentence samples, scores averaged over G "
         "enrolment samples, 10 genuine probes, one probe from each of 20 impostors per user). "
         "Impostors drawn from: `random` all other users; `same_device` same timer grid, keyboard "
         "type and layout; `same_grid` / `other_grid` same / different timer grid; `kvc` the KVC "
         "demographic impostors. Made by `scripts/device_check.py`.", "",
         f"Timer grid of the {U} users (ms; 1 = none found): "
         + ", ".join(f"{k}: {v}" for k, v in res["timer_grid_users"].items())
         + f". Users with fewer than {N_IMP} same-device candidates (they fall back to the same grid and "
         f"keyboard type, then the same grid): {res['short_pools']['same_device']}.", ""]
    for G in GS:
        L += [f"## G = {G}", "", "| model | " + " | ".join(conds) + " | same_device / random |",
              "|---|" + "---|" * (len(conds) + 1)]
        for label, m in res["models"].items():
            s = m["scores"]
            ratio = s["same_device"][G]["global_eer"] / max(s["random"][G]["global_eer"], 1e-9)
            L.append(f"| {label} | " + " | ".join(
                f"{100 * s[c][G]['global_eer']:.2f} / {100 * s[c][G]['per_subject_eer']:.2f}" for c in conds)
                + f" | {ratio:.2f} |")
        L.append("")
    open(resolve(a.out + ".md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
