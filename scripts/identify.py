"""Can the model find *you* among thousands of unseen typists?

Your CSV (from tools/collect.html) is split into an enrolment sample (first
--enroll sentences) and a probe sample (next --probe sentences). Your
enrolment template is hidden among the run's test-split users (each enrolled
with their own first --enroll sentences). Reports:
  * your genuine similarity vs the decision threshold calibrated on those users
  * your rank when your probe searches the whole gallery (1 = identified)
  * how many strangers' templates would falsely match your probe

    python scripts/identify.py --run runs/aalto_conformer_24k --csv data/raw/mine/raghav.csv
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--enroll", type=int, default=3, help="sentences in the enrolment sample")
    ap.add_argument("--probe", type=int, default=3, help="sentences in the probe sample")
    ap.add_argument("--max-users", type=int, default=0, help="gallery size limit (0 = whole test split)")
    a = ap.parse_args()

    run = resolve(a.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run / "best.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model"]).to(device).eval()
    model.load_state_dict(ckpt["model"])
    prior = TimingPrior.load(run / "prior.npz")
    corpus = Corpus(cfg["data"]["stores"], cfg["data"].get("split"), int(cfg["data"].get("min_train_sessions", 2)))

    # ---- gallery: unseen test users, enrolment = first E sentences, probe = next P
    E, P = a.enroll, a.probe
    users = [(int(si), int(u)) for si, u in corpus.splits["test"]
             if corpus.stores[si].sessions_per_user()[u] >= E + P]
    if a.max_users and len(users) > a.max_users:
        users = users[: a.max_users]
    enr_items = [(si, u, tuple(int(s) for s in corpus.user_sessions(si, u)[:E])) for si, u in users]
    prb_items = [(si, u, tuple(int(s) for s in corpus.user_sessions(si, u)[E:E + P])) for si, u in users]
    G_enr = F.normalize(embed_items(model, corpus, enr_items, prior, 512, device, num_workers=4), dim=-1)
    G_prb = F.normalize(embed_items(model, corpus, prb_items, prior, 512, device, num_workers=4), dim=-1)
    U = len(users)

    # calibration on the gallery: genuine = own probe, impostor = 20 random other probes per user
    gen = (G_enr * G_prb).sum(-1).numpy()
    rng = np.random.default_rng(0)
    others = rng.integers(0, U - 1, size=(U, 20))
    others += others >= np.arange(U)[:, None]
    imp = (G_enr[:, None, :] * G_prb[torch.as_tensor(others)]).sum(-1).numpy().ravel()
    thr_eer, thr_1 = threshold_at_eer(gen, imp), threshold_at_fmr(imp, 0.01)

    # ---- you
    results = []
    for user, sessions, _ in read_csv_users(resolve(a.csv), keycode_scheme="js"):
        if len(sessions) < E + P:
            print(f"{user}: has {len(sessions)} sentences, needs {E + P}")
            continue
        sessions = [(k, p - p.min(), r - p.min()) for k, p, r in sessions]
        batch = collate([make_sample(sessions[:E], prior, 512), make_sample(sessions[E:E + P], prior, 512)])
        with torch.no_grad():
            me = model(batch["keys"].to(device), batch["cont"].to(device), batch["mask"].to(device))["emb"]
        me = F.normalize(me.float().cpu(), dim=-1)
        my_enr, my_prb = me[0], me[1]
        genuine = float(my_enr @ my_prb)
        # identification: my probe against everyone's enrolment template (mine included)
        sims_gallery = G_enr @ my_prb
        rank = int((sims_gallery > genuine).sum().item()) + 1
        closest = float(sims_gallery.max())
        false_matches = int((sims_gallery >= thr_eer).sum())
        false_matches_1 = int((sims_gallery >= thr_1).sum())
        # the reverse direction: strangers' probes against my enrolment
        rev = G_prb @ my_enr
        rev_false = int((rev >= thr_eer).sum())
        r = {
            "user": user, "gallery_users": U + 1,
            "your_similarity": genuine,
            "threshold@eer": thr_eer, "threshold@fmr1%": thr_1,
            "accepted_at_eer_threshold": genuine >= thr_eer,
            "accepted_at_fmr1%_threshold": genuine >= thr_1,
            "rank_among_gallery": rank,
            "best_stranger_similarity": closest,
            "strangers_matching_your_probe@eer_thr": false_matches,
            "strangers_matching_your_probe@fmr1%_thr": false_matches_1,
            "strangers_probes_matching_your_template@eer_thr": rev_false,
            "gallery_eer": eer(gen, imp),
            "gallery_genuine_mean": float(gen.mean()), "gallery_impostor_mean": float(imp.mean()),
        }
        results.append(r)
        print(json.dumps(r, indent=2))
    dump_json(results, run / f"identify_{resolve(a.csv).stem}.json")


if __name__ == "__main__":
    main()
