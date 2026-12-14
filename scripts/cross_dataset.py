"""Zero-shot test on public datasets the model never saw (stores from prepare_public.py).

A "window" is 50 consecutive keystrokes (about one Aalto sentence). For every user:
  template = their first E windows of the enrolment recording(s)
  probes   = up to --max-probes disjoint blocks of P windows from the probe recording(s)
Protocols (each run where the dataset supports it):
  same_session   probes come later in the first recording (a 2-window gap)
  cross_session  dated data: enrol on day 1, probe on another day / visit;
                 undated: enrol on the first recording(s), probe on the later ones
  cross_task     enrol on transcribed text, probe on free composition, another day (CMU)
All other users' templates are impostors (all pairs). Reports EER, FNMR at 1% FMR,
and rank-1 identification among all users of the dataset. --baseline adds a classic
digraph-statistics method on exactly the same trials.

    python scripts/cross_dataset.py --run runs/aalto_conformer_24k \
        --store data/processed/cmu_laser --store data/processed/neuroqwerty --baseline
"""

import argparse
from collections import defaultdict

import _bootstrap  # noqa: F401
import torch

from keyembed.data.dataset import Corpus
from keyembed.data.features import TimingPrior
from keyembed.eval import digraph_baseline as dgb
from keyembed.eval.templates import all_pairs_report, embed_groups, score_matrix
from keyembed.models import build_model
from keyembed.utils import dump_json, resolve

GAP = 2


def _renorm(x, metric):
    return torch.nn.functional.normalize(x, dim=-1) if metric == "cosine" else x


def pick_recordings(recs: list[dict], protocol: str, n_windows: list[int], need: int):
    """-> (enrolment recordings, probe recordings) as index lists, or None.
    Probe recordings None means "later in the enrolment recording" (same_session)."""
    idx = list(range(len(recs)))
    if protocol == "same_session":
        return [0], None
    if protocol == "cross_session":
        d0 = recs[0].get("day") if recs else None
        if d0 is not None:   # dated: enrol on the first day, probe on any other day
            A = [i for i in idx if recs[i].get("day") == d0]
            B = [i for i in idx if recs[i].get("day") not in (None, d0)]
        else:                # undated: shortest prefix of recordings giving `need` windows; probe on the rest
            A, tot = [], 0
            for i in idx:
                A.append(i)
                tot += n_windows[i]
                if tot >= need:
                    break
            B = idx[len(A):]
        return (A, B) if B else None
    if protocol == "cross_task":   # enrol on transcription, probe on free composition on another day
        for a in idx:
            if recs[a].get("task") != "transcribe":
                continue
            d = recs[a].get("day")
            A = [i for i in idx if recs[i].get("task") == "transcribe" and recs[i].get("day") == d]
            B = [i for i in idx if recs[i].get("task") == "free" and recs[i].get("day") != d]
            if B:
                return A, B
        return None
    raise ValueError(protocol)


def build_trials(corpus, si, protocol, Es, Ps, max_probes):
    store = corpus.stores[si]
    Emax, Pmax = max(Es), max(Ps)
    users = []
    for u in range(store.n_users):
        meta = store.user_meta[u]
        recs = meta.get("recordings", [])
        by_rec = defaultdict(list)
        for s, r in zip(store.user_sessions(u), meta.get("rec", [])):
            by_rec[r].append(int(s))
        pr = pick_recordings(recs, protocol, [len(by_rec[i]) for i in range(len(recs))], Emax)
        if pr is None:
            continue
        A = [s for i in pr[0] for s in by_rec[i]]
        pool = A[Emax + GAP:] if pr[1] is None else [s for i in pr[1] for s in by_rec[i]]
        if len(A) < Emax or len(pool) < Pmax:
            continue
        users.append((u, A, pool))
    return users


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--store", action="append", required=True)
    ap.add_argument("--protocol", action="append", default=[])
    ap.add_argument("--enroll", default="1,3,5,10")
    ap.add_argument("--probe", default="1,3,5")
    ap.add_argument("--max-probes", type=int, default=10)
    ap.add_argument("--baseline", action="store_true", help="also score the digraph-statistics baseline")
    ap.add_argument("--chunk", type=int, default=3,
                    help="windows per forward pass (3 = our model's training length; 1 for single-sentence baselines)")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers (0 is fastest for small sets on Windows)")
    ap.add_argument("--center", action="store_true",
                    help="unsupervised domain adaptation: subtract the dataset's mean embedding (no labels used)")
    ap.add_argument("--group-by", default=None, help="user metadata key, e.g. parkinsons / gender: per-group rows")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    Es = [int(x) for x in a.enroll.split(",")]
    Ps = [int(x) for x in a.probe.split(",")]
    protocols = a.protocol or ["same_session", "cross_session", "cross_task"]

    run = resolve(a.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model = build_model(ckpt["config"]["model"]).to(device).eval()
    model.load_state_dict(ckpt["model"])
    prior = TimingPrior.load(run / "prior.npz") if (run / "prior.npz").exists() else None
    lt = ckpt["config"].get("loss", {})
    metric = ("euclidean" if lt.get("type") == "set_margin" or lt.get("distance") in ("euclidean", "sqeuclidean")
              else "cosine")
    corpus = Corpus([{"path": p, "role": "heldout"} for p in a.store], {}, 1)

    out = {"run": str(run), "window_keys": 50, "results": []}
    for si, store in enumerate(corpus.stores):
        for protocol in protocols:
            users = build_trials(corpus, si, protocol, Es, Ps, a.max_probes)
            if len(users) < 5:
                continue
            print(f"\n== {store.name} / {protocol}: {len(users)} users "
                  f"(enrol E windows, probe P windows; EER / FNMR@1%FMR / rank-1)", flush=True)
            templates = {E: embed_groups(model, corpus, prior, [(si, u, A[:E]) for u, A, _ in users], device,
                                         workers=a.workers, chunk=a.chunk, metric=metric) for E in Es}
            mu = None
            if a.center:   # mean embedding of unlabeled 3-window chunks of every user in this store
                pool = [(si, u, list(store.user_sessions(u))) for u in range(store.n_users)]
                chunks = [(si, u, s[i:i + 3]) for si_, u, s in pool for i in range(0, len(s) - 2, 3)]
                mu = embed_groups(model, corpus, prior, chunks, device, workers=a.workers, chunk=a.chunk, metric=metric).mean(0)
                templates = {E: _renorm(T - mu, metric) for E, T in templates.items()}
            for P in Ps:
                probes, owner = [], []
                for j, (u, A, pool) in enumerate(users):
                    for b in range(min(a.max_probes, len(pool) // P)):
                        probes.append(pool[b * P:(b + 1) * P])
                        owner.append(j)
                Q = embed_groups(model, corpus, prior, [(si, users[o][0], p) for o, p in zip(owner, probes)], device,
                                 workers=a.workers, chunk=a.chunk, metric=metric)
                if mu is not None:
                    Q = _renorm(Q - mu, metric)
                if a.baseline:
                    prof = dgb.DigraphProfiles()
                    qm, qc = prof.build(store, probes)
                for E in Es:
                    T = templates[E]
                    r = all_pairs_report(score_matrix(Q, T, metric), owner)
                    row = {"store": store.name, "protocol": protocol, "enroll_windows": E, "probe_windows": P,
                           "method": "keyembed+center" if a.center else "keyembed", **r}
                    out["results"].append(row)
                    line = (f"  E={E:<3} P={P:<2} {row['method']:<15} EER {100 * r['eer']:5.2f}%  FNMR@1% {100 * r['fnmr@fmr1%']:6.2f}%"
                            f"  rank-1 {100 * r['rank1']:5.1f}%  ({r['probes']} probes)")
                    if a.baseline:
                        tm, tc = prof.build(store, [A[:E] for _, A, _ in users])
                        b = all_pairs_report(dgb.similarity(qm, qc, tm, tc, device=device), owner)
                        out["results"].append({**row, "method": "digraph_baseline", **b})
                        line += f"   | digraph  EER {100 * b['eer']:5.2f}%  rank-1 {100 * b['rank1']:5.1f}%"
                    print(line, flush=True)
                    if a.group_by:
                        S = score_matrix(Q, T, metric)
                        groups = [str(store.user_meta[u].get(a.group_by)) for u, _, _ in users]
                        for g in sorted(set(groups)):
                            rows = [i for i, o in enumerate(owner) if groups[o] == g]
                            if not rows:
                                continue
                            gr = all_pairs_report(S[rows], [owner[i] for i in rows])
                            out["results"].append({**row, **gr, "group_by": a.group_by, "group": g})
                            print(f"      {a.group_by}={g:<8} EER {100 * gr['eer']:5.2f}%  rank-1 {100 * gr['rank1']:5.1f}%"
                                  f"  ({len({owner[i] for i in rows})} users)", flush=True)
    dst = resolve(a.out) if a.out else run / "cross_dataset.json"
    dump_json(out, dst)
    print(f"\nsaved {dst}")


if __name__ == "__main__":
    main()
