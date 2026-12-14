"""KVC-onGoing-style scores on our Aalto test users, for comparison with published tables
(Type2Branch, EERLoss, KVC-onGoing). Same rules as the KVC evaluation, our users:

* G enrolment samples per subject (G in 1, 2, 5, 7, 10), each one sentence; a probe's
  score is its similarity to each enrolment sample, averaged over the G samples.
* 10 genuine probes per subject (15 - G when fewer sentences remain: 8 at G=7, 5 at G=10).
* 20 impostor scores per subject: 10 from users of the same gender and KVC age group
  (10-13, 14-17, 18-26, 27-35, 36-44, 45-79), 10 from users of a different gender AND a
  different age group; each impostor contributes one of its probe sentences.
* Reported: global EER (one threshold for everyone), mean per-subject EER (threshold per
  subject over its genuine + 20 impostor scores), FNMR at 1% FMR, AUC, and per-subject
  rank-1: the share of a subject's genuine probes that score above all 20 of its impostors.

All 15,000 test users of runs/aalto_conformer_24k's split (unseen in training; each has 15
sentences). Not the official KVC evaluation set: that one is scored on CodaLab
(scripts/kvc_predict.py). Same users, same impostors, same probes for every model.

    python scripts/kvc_compare.py                       # default model list
    python scripts/kvc_compare.py --runs runs/a,runs/b
    python scripts/kvc_compare.py --runs runs/new --label "typezed v2" --merge   # add a row, keep the others

The protocol itself lives in keyembed/eval/kvc.py (scripts/fewshot_val.py runs the same
trials on the validation users for model selection).
"""

import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from keyembed.data.dataset import Corpus
from keyembed.data.features import TimingPrior
from keyembed.eval.kvc import (GS, cohort_items, kvc_report, kvc_report_calibrated, kvc_trials,
                               sentence_quality)
from keyembed.eval.protocol import embed_items
from keyembed.models import build_model
from keyembed.utils import dump_json, resolve

DEFAULT_RUNS = ["runs/aalto_conformer_24k", "runs/aalto_conformer_24k_s1", "runs/aalto_forgery_hn_ft",
                "runs/aalto_typenet", "runs/aalto_type2branch"]
LABEL = {"aalto_conformer_24k": "typezed (seed 0)", "aalto_conformer_24k_s1": "typezed (seed 1)",
         "aalto_forgery_hn_ft": "typezed + forgery fine-tune",
         "aalto_typenet": "TypeNet (our re-implementation)", "aalto_type2branch": "Type2Branch (our re-implementation)",
         "fs_final60k_noaug_s0": "typezed, current recipe (seed 0)", "fs_final60k_noaug_s1": "typezed, current recipe (seed 1)",
         "aalto_momeni": "Transformer of Momeni & BabaAli (our re-implementation)"}
# Published, official KVC-onGoing desktop evaluation set (different users; same protocol at G=5)
PUBLISHED = [
    ("Type2Branch, official (KVC-onGoing winner)", {5: (3.33, 0.77)}),
    ("EERLoss (2026), official", {1: (2.74, 2.05), 2: (1.79, 1.43), 5: (1.37, 0.92), 7: (1.29, 0.87), 10: (1.15, 0.92)}),
    ("Set2Set loss (in EERLoss paper), official", {1: (3.20, 2.36), 2: (2.36, 1.65), 5: (1.80, 1.34), 7: (1.69, 1.27), 10: (1.66, 1.29)}),
]


def load(run, device):
    ckpt = torch.load(run / "best.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(ckpt["model"])
    prior = TimingPrior.load(run / "prior.npz") if (run / "prior.npz").exists() else None
    lt = cfg.get("loss", {})
    metric = "euclidean" if (lt.get("type") == "set_margin" or lt.get("distance") in ("euclidean", "sqeuclidean")
                             or (lt.get("type") == "eerloss" and lt.get("normalize") is False)) else "cosine"
    return model, prior, metric, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=",".join(DEFAULT_RUNS))
    ap.add_argument("--label", action="append", default=[], help="table label per run (in --runs order)")
    ap.add_argument("--merge", action="store_true", help="keep the models already in <out>.json, add/replace these")
    ap.add_argument("--qcal", action="store_true",
                    help="also score with the quality-aware calibration fitted on the VALIDATION users "
                         "(runs/<run>/qcal_val.json from scripts/fewshot_val.py; fitted now if missing)")
    ap.add_argument("--external", nargs=3, action="append", default=[], metavar=("NAME", "NPY", "LABEL"),
                    help="score precomputed embeddings [users, 15, D] of the test users, in this script's trial "
                         "order (e.g. the official Type2Branch code, tmp/ext/t2b_work), Euclidean distance")
    ap.add_argument("--max-users", type=int, default=None, help="subsample test users (quick check)")
    ap.add_argument("--out", default="runs/kvc_compare")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = resolve(a.out)

    # one fixed set of users, sentences and impostors for every model
    _, _, _, cfg0 = load(resolve(DEFAULT_RUNS[0]), "cpu")
    corpus = Corpus(cfg0["data"]["stores"], cfg0["data"].get("split"), int(cfg0["data"].get("min_train_sessions", 2)))
    trials = kvc_trials(corpus, "test", a.max_users, seed=0)
    U = trials.n_users
    print(f"{U} test users x 15 sentences; impostor fallbacks: {trials.fallbacks}")

    results = {"n_users": U, "impostor_fallbacks": trials.fallbacks, "models": {}}
    if a.merge and out.with_suffix(".json").exists():
        old = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
        if old.get("n_users") != U:
            raise SystemExit(f"--merge: {out}.json has {old.get('n_users')} users, this run {U}")
        results["models"] = {k: {**m, "G": {int(g): v for g, v in m["G"].items()}} for k, m in old["models"].items()}
    for ri, r in enumerate(a.runs.split(",")):
        run = resolve(r)
        if not (run / "best.pt").exists():
            print(f"skip {r}: no checkpoint")
            continue
        model, prior, metric, _ = load(run, device)
        raw = embed_items(model, corpus, trials.items, prior, max_len=512, device=device, batch_size=512)
        emb = F.normalize(raw, dim=-1) if metric == "cosine" else raw
        emb = emb.view(U, 15, -1).to(device)
        per_g = kvc_report(emb, trials, metric, GS)
        name = run.name
        label = a.label[ri] if ri < len(a.label) else LABEL.get(name, name)
        results["models"].pop(name, None)
        results["models"][name] = {"label": label, "metric": metric, "G": per_g}
        print(name, {G: f"{100 * v['global_eer']:.2f} / {100 * v['per_subject_eer']:.2f}" for G, v in per_g.items()})
        if a.qcal:
            cal_path = run / "qcal_val.json"
            if not cal_path.exists():   # fit on the validation users (never on these test users)
                from fewshot_val import score_run
                score_run(run, corpus, kvc_trials(corpus, "val", None, seed=0), device)
            calib = json.loads(cal_path.read_text(encoding="utf-8"))
            coh = F.normalize(embed_items(model, corpus, cohort_items(corpus, 10000, seed=0), prior, max_len=512,
                                          device=device, batch_size=512), dim=-1).to(device)
            qual = sentence_quality(corpus, trials.items, raw, coh, 200).reshape(U, 15, -1)
            per_gq = kvc_report_calibrated(emb, qual, trials, GS, calib=calib, metric=metric)
            results["models"].pop(name + "+qcal", None)
            results["models"][name + "+qcal"] = {"label": label + " + quality calibration (fitted on val users)",
                                                 "metric": metric, "G": per_gq}
            print(name + "+qcal", {G: f"{100 * v['global_eer']:.2f} / {100 * v['per_subject_eer']:.2f}"
                                   for G, v in per_gq.items()})
            per_gp = kvc_report_calibrated(emb, qual, trials, GS, calib=calib, metric=metric, pairwise=True)
            results["models"].pop(name + "+qcal_pair", None)
            results["models"][name + "+qcal_pair"] = {
                "label": label + " + pairwise quality calibration (as a KVC submission; fitted on val users)",
                "metric": metric, "G": per_gp}
            print(name + "+qcal_pair", {G: f"{100 * v['global_eer']:.2f} / {100 * v['per_subject_eer']:.2f}"
                                        for G, v in per_gp.items()})
        del model, emb, raw
        torch.cuda.empty_cache()

    for name, path, label in a.external:
        emb = torch.as_tensor(np.load(resolve(path)), device=device)
        if tuple(emb.shape[:2]) != (U, 15):
            raise SystemExit(f"--external {name}: shape {tuple(emb.shape)}, expected ({U}, 15, D)")
        per_g = kvc_report(emb, trials, "euclidean", GS)
        results["models"].pop(name, None)
        results["models"][name] = {"label": label, "metric": "euclidean", "G": per_g}
        print(name, {G: f"{100 * v['global_eer']:.2f} / {100 * v['per_subject_eer']:.2f}" for G, v in per_g.items()})

    # markdown
    L = ["# KVC-style comparison", "",
         f"Our split: {U} unseen Aalto desktop test users, KVC rules (1-sentence samples, scores averaged over "
         "G enrolment samples, 10 genuine probes, 20 impostors per subject: 10 same gender + age group, "
         "10 different gender and age group). Published rows are on the official KVC-onGoing desktop "
         "evaluation set: the same protocol on different users, so they are close but not identical comparisons.", "",
         "## Global EER % / mean per-subject EER %, by number of enrolment samples G", "",
         "| Model | " + " | ".join(f"G={G}" for G in GS) + " |", "|---|" + "---|" * len(GS)]
    for name, m in results["models"].items():
        L.append(f"| {m['label']} | " + " | ".join(
            f"{100 * m['G'][G]['global_eer']:.2f} / {100 * m['G'][G]['per_subject_eer']:.2f}" for G in GS) + " |")
    for label, vals in PUBLISHED:
        L.append(f"| *{label}* | " + " | ".join(
            (f"{vals[G][0]:.2f} / {vals[G][1]:.2f}" if G in vals else "-") for G in GS) + " |")
    L += ["", "## Other metrics at G=5 (the KVC setting)", "",
          "| Model | global EER | per-subject EER | FNMR @ 1% FMR | AUC | rank-1 per subject (vs 20 impostors) |",
          "|---|---|---|---|---|---|"]
    for name, m in results["models"].items():
        v = m["G"][5]
        L.append(f"| {m['label']} | {100 * v['global_eer']:.2f} | {100 * v['per_subject_eer']:.2f} | "
                 f"{100 * (v['fnmr@fmr1%'] or float('nan')):.2f} | {100 * (v['auc'] or float('nan')):.2f} | "
                 f"{100 * v['rank1_per_subject']:.2f} |")
    L += ["| *Type2Branch, official KVC: 3.33 / 0.77, FNMR@1%FMR 11.96, rank-1 98.04 (published)* | | | | | |", "",
          "Rank-1 per subject is our reading of KVC's 'rank-1 (mean per-subject)'; the KVC paper gives "
          "no formula, so treat that column as approximate."]
    text = "\n".join(L) + "\n"
    print(text)
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    dump_json(results, out.with_suffix(".json"))


if __name__ == "__main__":
    main()
