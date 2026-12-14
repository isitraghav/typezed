"""Why is the Momeni & BabaAli Transformer 29x better in its paper than in our re-implementation?
(RESULTS.md, section 2.) The TypeNet protocol exactly as scripts/typenet_protocol.py
(k = 1000, 3 draws, M = 50), with alternative EER formulas, the paper's enrolment draw, a scorer
that sees only WHEN each sentence was typed, and the model scored on its own training users.

    python scripts/momeni_gap.py                 # unseen test users, all variants
    python scripts/momeni_gap.py --split train   # the same users-protocol on training users (closed set)

The session time is Aalto's TEST_SECTION_ID (from splits/aalto_kvc/trials_test.csv), which is a
database counter: --time-check measures its rank correlation with the sentence's start time in
the raw Keystrokes.zip (0.997 on 400 test users).
"""
import argparse
import csv
import json
import sys
import zipfile

sys.path.insert(0, "scripts")
import _bootstrap  # noqa: F401,E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kvc_compare import DEFAULT_RUNS, load  # noqa: E402
from keyembed.data.dataset import Corpus  # noqa: E402
from keyembed.eval.metrics import eer  # noqa: E402
from keyembed.eval.protocol import embed_items, similarity  # noqa: E402
from keyembed.utils import resolve  # noqa: E402

K, REPEATS, M = 1000, 3, 50
GS = [1, 5, 10]


def eer_nearest(g, i):
    """sklearn-style: threshold where |FPR - FNR| is smallest, EER = their mean (no interpolation)."""
    thr = np.unique(np.concatenate([g, i]))
    fnr = np.searchsorted(np.sort(g), thr, side="left") / g.size
    fpr = 1 - np.searchsorted(np.sort(i), thr, side="left") / i.size
    k = np.argmin(np.abs(fpr - fnr))
    return (fpr[k] + fnr[k]) / 2


def min_hter(g, i):
    thr = np.unique(np.concatenate([g, i]))
    fnr = np.searchsorted(np.sort(g), thr, side="left") / g.size
    fpr = 1 - np.searchsorted(np.sort(i), thr, side="left") / i.size
    return float(np.min((fpr + fnr) / 2))


def time_check(n=400):
    from keyembed.data.sources.aalto import list_members, parse_participant, participant_id, read_member
    zp = "data/raw/aalto/Keystrokes.zip"
    test = open("splits/aalto_kvc/test_users.txt").read().split()
    pick = np.random.default_rng(0).choice(test, n, replace=False)
    files, _ = list_members(zp)
    mem = {participant_id(m): m for m in files}
    ids, t0, span = [], [], []
    with zipfile.ZipFile(zp) as z:
        for p in pick:
            s = parse_participant(read_member(z, mem[p]), with_ids=True)[:15]
            if len(s) == 15:
                st = [x[1][0] for x in s]
                ids += [int(x[3]) for x in s]
                t0 += st
                span.append((max(st) - min(st)) / 60000)
    rk = lambda x: np.argsort(np.argsort(x))  # noqa: E731
    print(f"{len(ids)} sessions: rank correlation(TEST_SECTION_ID, start time) = "
          f"{np.corrcoef(rk(ids), rk(t0))[0, 1]:.4f}; a user's 15 sentences span {np.median(span):.1f} min (median)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--time-check", action="store_true")
    a = ap.parse_args()
    if a.time_check:
        time_check()
    test = a.split == "test"
    dev = torch.device("cuda")
    _, _, _, cfg0 = load(resolve(DEFAULT_RUNS[0]), "cpu")
    corpus = Corpus(cfg0["data"]["stores"], cfg0["data"].get("split"), int(cfg0["data"].get("min_train_sessions", 2)))
    spu = [s.sessions_per_user() for s in corpus.stores]
    users_all = [(int(si), int(u)) for si, u in corpus.splits[a.split] if spu[si][u] >= 15]
    rng = np.random.default_rng(0)                      # the same draws as typenet_protocol.py
    subsets = [np.sort(rng.choice(len(users_all), K, replace=False)) for _ in range(REPEATS)]
    need = sorted(set(np.concatenate(subsets).tolist()))
    pos = {u: i for i, u in enumerate(need)}
    users = [users_all[i] for i in need]
    items = [(si, u, (int(s),)) for si, u in users for s in corpus.user_sessions(si, u)[:15]]
    imp_pick = [rng.integers(0, 5, size=K) for _ in range(REPEATS)]
    gal_rng = np.random.default_rng(1)
    gal_rand = [[np.sort(gal_rng.choice(10, G, replace=False)) for _ in range(K)] for G in GS]  # paper: random of first 10

    # session time proxy: TEST_SECTION_ID (rank correlation with start time 0.997), csv row = users_all index
    if test:
        rows = list(csv.reader(open("splits/aalto_kvc/trials_test.csv", encoding="utf-8")))[1:]
        assert len(rows) == len(users_all)
        sec = np.array([[float(x) for x in rows[i][1:16]] for i in need])        # [n, 15]

    scorers = {}
    for name in ("aalto_momeni", "fs_final60k_noaug_s0"):
        model, prior, metric, _ = load(resolve(f"runs/{name}"), dev)
        e = embed_items(model, corpus, items, prior, max_len=M, device=dev, batch_size=512)
        e = F.normalize(e, dim=-1).view(len(users), 15, -1).to(dev)
        scorers[name] = ("emb", e)
        del model
        torch.cuda.empty_cache()
    if test:
        scorers["time_only"] = ("time", torch.as_tensor(sec, device=dev))

    def pair_scores(kind, x, a, b):
        """a [.., D or ()] queries vs b [.., G, D or ()] gallery -> mean over G."""
        if kind == "emb":
            return similarity(a, b, "cosine").mean(-1)
        return -(a[..., None] - b).abs().mean(-1)

    def run(kind, x, G, gi, eer_fn=eer, fuse=None):
        pu, gl = [], []
        for r, (sub, pick) in enumerate(zip(subsets, imp_pick)):
            idx = torch.as_tensor([pos[i] for i in sub], device=dev)
            e = x[idx]
            if gi is None:
                gal = e[:, :G]
            else:
                gsel = torch.as_tensor(np.stack(gal_rand[GS.index(G)]), device=dev)       # [K, G]
                gal = torch.gather(e, 1, gsel[..., None].expand(-1, -1, e.shape[-1]) if e.dim() == 3 else gsel)
            qry = e[:, 10:15]
            if kind == "emb":
                gen = similarity(qry, gal, "cosine").mean(-1)
                q1 = qry[torch.arange(K, device=dev), torch.as_tensor(pick, device=dev)]
                s = similarity(q1[None].expand(K, -1, -1), gal, "cosine").mean(-1)
            else:
                gen = -(qry[:, :, None] - gal[:, None, :]).abs().mean(-1)
                q1 = qry[torch.arange(K, device=dev), torch.as_tensor(pick, device=dev)]
                s = -(q1[None, :, None] - gal[:, None, :]).abs().mean(-1)
            if fuse is not None:                                 # add beta * time score (log-compressed)
                beta, t = fuse
                te = t[idx]
                tg = te[:, :G]
                tq = te[:, 10:15]
                gen = gen - beta * torch.log1p((tq[:, :, None] - tg[:, None, :]).abs().mean(-1))
                tq1 = tq[torch.arange(K, device=dev), torch.as_tensor(pick, device=dev)]
                s = s - beta * torch.log1p((tq1[None, :, None] - tg[:, None, :]).abs().mean(-1))
            s = s.clone()
            s.fill_diagonal_(float("nan"))
            g_np, s_np = gen.double().cpu().numpy(), s.double().cpu().numpy()
            imp = s_np[~np.eye(K, dtype=bool)].reshape(K, K - 1)
            pu.append(np.nanmean([eer_fn(g_np[u], imp[u]) for u in range(K)]))
            gl.append(eer(g_np.ravel(), imp.ravel()))
        return 100 * float(np.mean(pu)), 100 * float(np.mean(gl))

    res = {}
    def show(label, f):
        out = {G: f(G) for G in GS}
        res[label] = out
        print(f"{label:62s}" + "  ".join(f"G={G}: {pu:.4f} / {gl:.3f}" for G, (pu, gl) in out.items()), flush=True)

    print(f"{a.split} users: per-user / global EER %, TypeNet protocol, k=1000, M=50, 3 draws")
    show("Momeni re-impl., as reported", lambda G: run("emb", scorers["aalto_momeni"][1], G, None))
    show("typezed seed 0, as reported", lambda G: run("emb", scorers["fs_final60k_noaug_s0"][1], G, None))
    if not test:
        json.dump(res, open("tmp/momeni_gap/gap_train.json", "w"), indent=1)
        return
    show("Momeni re-impl., gallery random from first 10 (paper)", lambda G: run("emb", scorers["aalto_momeni"][1], G, 1))
    show("Momeni re-impl., EER = nearest point, no interpolation", lambda G: run("emb", scorers["aalto_momeni"][1], G, None, eer_nearest))
    show("Momeni re-impl., min HTER instead of EER", lambda G: run("emb", scorers["aalto_momeni"][1], G, None, min_hter))
    show("TIME ONLY: -|section-id gap| (no keystrokes at all)", lambda G: run("time", scorers["time_only"][1], G, None))
    for beta in (0.01, 0.03, 0.1):
        show(f"Momeni re-impl. + {beta} x log time gap", lambda G: run("emb", scorers["aalto_momeni"][1], G, None,
                                                                       fuse=(beta, scorers["time_only"][1])))
    json.dump(res, open("tmp/momeni_gap/gap.json", "w"), indent=1)


if __name__ == "__main__":
    main()
