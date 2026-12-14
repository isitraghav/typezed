"""Open-set identification: who typed this?

Enrols named people from CSVs (tools/collect.html), adds the run's unseen test
users as distractors, then ranks every identity for the query recording.
Answers "unknown" when nobody clears a threshold calibrated on the distractors
in the same enrolment/query setting.

    python scripts/whois.py --run runs/aalto_conformer_24k \
        --enroll data/raw/mine/raghav.csv --enroll data/raw/mine/parth.csv \
        --query data/raw/mine/anonymousperson.csv

Query sentences that are exact copies of an enrolled sentence are dropped
(otherwise the "match" would just be the model recognising duplicated data).
"""

import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from keyembed.data.dataset import Corpus, collate, make_sample
from keyembed.data.features import TimingPrior
from keyembed.data.sources.csv_source import read_csv_users
from keyembed.eval.metrics import eer, threshold_at_eer, threshold_at_fmr
from keyembed.eval.protocol import embed_items
from keyembed.models import build_model
from keyembed.utils import dump_json, resolve

CHUNK = 3  # sentences per sample (the model's intended input size)


def load_csv(path):
    out = {}
    for user, sessions, _ in read_csv_users(resolve(path), keycode_scheme="js"):
        out[user] = [(k, p - p.min(), r - p.min()) for k, p, r in sessions]
    return out


def chunks(sessions, size=CHUNK):
    return [sessions[i:i + size] for i in range(0, len(sessions), size) if len(sessions[i:i + size]) >= 2]


@torch.no_grad()
def embed_samples(model, prior, samples, device):
    b = collate([make_sample(s, prior, 512) for s in samples])
    e = model(b["keys"].to(device), b["cont"].to(device), b["mask"].to(device))["emb"]
    return F.normalize(e.float().cpu(), dim=-1)


def template(e: torch.Tensor) -> torch.Tensor:
    return F.normalize(e.mean(0), dim=-1)


def same_sentence(a, b) -> bool:
    return a[0].shape == b[0].shape and np.array_equal(a[0], b[0]) and np.allclose(a[1], b[1]) and np.allclose(a[2], b[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--enroll", action="append", required=True, help="CSV(s) of known people")
    ap.add_argument("--query", required=True, help="CSV of the unknown typist")
    ap.add_argument("--distractor-sentences", type=int, default=6, help="enrolment sentences per distractor")
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()

    run = resolve(a.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run / "best.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model"]).to(device).eval()
    model.load_state_dict(ckpt["model"])
    prior = TimingPrior.load(run / "prior.npz")

    # ---- known people
    known: dict[str, list] = {}
    for path in a.enroll:
        known.update(load_csv(path))
    query_users = load_csv(a.query)
    names, templates = [], []
    for name, sess in known.items():
        e = embed_samples(model, prior, chunks(sess), device)
        names.append(name)
        templates.append(template(e))
        print(f"enrolled {name}: {len(sess)} sentences -> {len(chunks(sess))} samples")

    # ---- distractors: unseen test users, same enrolment amount; their next 3 sentences calibrate the threshold
    corpus = Corpus(cfg["data"]["stores"], cfg["data"].get("split"), int(cfg["data"].get("min_train_sessions", 2)))
    D = a.distractor_sentences
    users = [(int(si), int(u)) for si, u in corpus.splits["test"] if corpus.stores[si].sessions_per_user()[u] >= D + CHUNK]
    n_chunks = D // CHUNK
    enr_items, q_items = [], []
    for si, u in users:
        s = corpus.user_sessions(si, u)
        enr_items += [(si, u, tuple(int(x) for x in s[c * CHUNK:(c + 1) * CHUNK])) for c in range(n_chunks)]
        q_items.append((si, u, tuple(int(x) for x in s[D:D + CHUNK])))
    E = F.normalize(embed_items(model, corpus, enr_items, prior, 512, device, num_workers=4), dim=-1)
    Dt = F.normalize(E.view(len(users), n_chunks, -1).mean(1), dim=-1)            # distractor templates
    Q = F.normalize(embed_items(model, corpus, q_items, prior, 512, device, num_workers=4), dim=-1)
    gen = (Dt * Q).sum(-1).numpy()
    rng = np.random.default_rng(0)
    o = rng.integers(0, len(users) - 1, size=(len(users), 20))
    o += o >= np.arange(len(users))[:, None]
    imp = (Dt[:, None, :] * Q[torch.as_tensor(o)]).sum(-1).numpy().ravel()
    thr = {"eer": threshold_at_eer(gen, imp), "fmr1%": threshold_at_fmr(imp, 0.01), "fmr0.1%": threshold_at_fmr(imp, 0.001)}
    print(f"distractors: {len(users)} unseen typists; calibration EER {100 * eer(gen, imp):.2f}%  "
          f"thresholds: EER {thr['eer']:.3f}, FMR1% {thr['fmr1%']:.3f}, FMR0.1% {thr['fmr0.1%']:.3f}")

    all_names = names + [f"aalto:{corpus.stores[si].users[u]}" for si, u in users]
    all_templates = torch.cat([torch.stack(templates), Dt]) if templates else Dt

    report = []
    for qname, sess in query_users.items():
        dup = [i for i, s in enumerate(sess) if any(same_sentence(s, t) for ks in known.values() for t in ks)]
        clean = [s for i, s in enumerate(sess) if i not in dup]
        if dup:
            print(f"\n!! {qname}: dropped {len(dup)} sentence(s) {[i + 1 for i in dup]} that are exact copies of enrolled data")
        if len(clean) < 2:
            print(f"{qname}: not enough genuine sentences left")
            continue
        q = template(embed_samples(model, prior, chunks(clean), device))
        sims = all_templates @ q
        order = torch.argsort(sims, descending=True)
        top = [(all_names[i], float(sims[i])) for i in order[: a.top].tolist()]
        best_name, best = top[0]
        if best >= thr["fmr0.1%"]:
            verdict = f"{best_name} (strong match: above the FMR 0.1% threshold)"
        elif best >= thr["eer"]:
            verdict = f"probably {best_name} (above the EER threshold, below FMR 0.1%)"
        else:
            verdict = "unknown: nobody clears the EER threshold"
        print(f"\nquery '{qname}': {len(clean)} genuine sentences")
        for rank, (n, s) in enumerate(top, 1):
            print(f"  {rank}. {n:<22} {s:.3f}")
        for n in names:
            i = all_names.index(n)
            print(f"  similarity to {n}: {float(sims[i]):.3f} (rank {int((sims > sims[i]).sum()) + 1} of {len(all_names)})")
        print(f"  -> {verdict}")
        report.append({"query": qname, "sentences_used": len(clean), "dropped_duplicates": [i + 1 for i in dup],
                       "top": top, "thresholds": thr, "verdict": verdict,
                       "known_similarity": {n: float(sims[all_names.index(n)]) for n in names}})
    dump_json(report, run / f"whois_{resolve(a.query).stem}.json")


if __name__ == "__main__":
    main()
