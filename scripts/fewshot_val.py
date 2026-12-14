"""KVC-style scores on the VALIDATION users (model selection for the few-shot experiments).

Same rules and code as scripts/kvc_compare.py (keyembed/eval/kvc.py), on the 2,000
validation users instead of the 15k test users: G = 1, 2, 5, 7, 10 one-sentence enrolment
samples, 10 genuine probes, 20 demographic impostors per user.

Besides the raw scores (the KVC scoring), every run gets
* ``qcal``: quality-aware score calibration (keyembed/eval/kvc.py), cross-fitted over two
  halves of the validation users, so each user's scores come from a calibration fitted on
  the other half. The calibration fitted on all validation users is saved to
  runs/<run>/qcal_val.json; scripts/kvc_compare.py --qcal applies it to the test users.
* ``qcal_pair``: the same, as a pairwise submission (KVC scores one session pair per line):
  the G = 1 calibration on every probe-vs-enrolment-sample pair, averaged over the G samples.
* z-, t- and AS-norm (cohort score normalisation), kept in the JSON only: they did not help.
Cohort (hubness, AS-norm): one sentence from each of 10,000 training users, top 200.

    python scripts/fewshot_val.py --runs runs/abl_ref,runs/fs_k4_s0     # score (cached per run)
    python scripts/fewshot_val.py --report                              # runs/fewshot_val.md
"""

import argparse
import json
import time

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from keyembed.data.dataset import Corpus
from keyembed.eval.kvc import (GS, NORMS, cohort_items, cohort_stats, fit_calibration, kvc_report,
                               kvc_report_calibrated, kvc_trials, sentence_quality)
from keyembed.eval.protocol import embed_items
from keyembed.utils import dump_json, resolve
from kvc_compare import load

COHORT_USERS, TOPK = 10000, 200
CACHE = "kvc_val.json"


def embed_with_quality(run, corpus, trials, device):
    """L2-normalised embeddings [U, 15, D], quality measures [U, 15, 4], cohort statistics, metric, cfg."""
    model, prior, metric, cfg = load(run, device)
    U = trials.n_users
    raw = embed_items(model, corpus, trials.items, prior, max_len=512, device=device, batch_size=512,
                       num_workers=4)
    coh = embed_items(model, corpus, cohort_items(corpus, COHORT_USERS, seed=0), prior, max_len=512, device=device,
                      batch_size=512, num_workers=4)
    coh = F.normalize(coh, dim=-1).to(device)
    qual = sentence_quality(corpus, trials.items, raw, coh, TOPK).reshape(U, 15, -1)
    emb = (F.normalize(raw, dim=-1) if metric == "cosine" else raw).view(U, 15, -1).to(device)
    stats = cohort_stats(emb, coh if metric == "cosine" else coh, metric, TOPK)
    del model
    return emb, qual, stats, metric, cfg


def score_run(run, corpus, trials, device):
    ckpt_meta = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    emb, qual, stats, metric, cfg = embed_with_quality(run, corpus, trials, device)
    res = {"run": run.name, "split": "val", "n_users": trials.n_users, "impostor_fallbacks": trials.fallbacks,
           "metric": metric, "step": ckpt_meta.get("step"), "train_val_eer": ckpt_meta.get("metrics", {}).get("val_eer"),
           "cohort": {"users": COHORT_USERS, "topk": TOPK}, "norms": {}}
    for norm in NORMS:
        res["norms"][norm] = kvc_report(emb, trials, metric, GS, norm, stats)
    res["norms"]["qcal"] = kvc_report_calibrated(emb, qual, trials, GS, None, folds=2, metric=metric)
    res["norms"]["qcal_pair"] = kvc_report_calibrated(emb, qual, trials, GS, None, folds=2, metric=metric,
                                                      pairwise=True)
    dump_json(fit_calibration(emb, qual, trials, GS, metric=metric), run / "qcal_val.json")
    return res


def fmt(v):
    return f"{100 * v:.2f}"


def report(out_path):
    from run_fewshot import SETTINGS, runs_of
    show = (1, 2, 5, 10)
    rows, means = [], {}
    for st, (stage, desc, _, _) in SETTINGS.items():
        res = {}
        for seed, name in sorted(runs_of(st).items()):
            p = resolve(f"runs/{name}") / CACHE
            if p.exists():
                res[seed] = json.loads(p.read_text(encoding="utf-8"))
        if res:
            rows.append((st, stage, desc, res))
    if not rows:
        print("nothing scored yet")
        return

    def get(r, norm, G, k):
        return r["norms"][norm][str(G)][k]

    L = ["# Few-shot enrolment experiments: validation users", "",
         "KVC rules on the 2,000 validation users (unseen in training; never the test users): "
         "1-sentence samples, scores averaged over G enrolment samples, 10 genuine probes and 20 "
         "demographic impostors per user. Cells: global EER % / mean per-subject EER %. "
         "All settings: configs/ablation.yaml (12k steps) plus the one change listed, unless noted. "
         "`train val` = the validation EER used for checkpoint selection during training "
         "(kvc_like, G=5, random impostors). Seed-to-seed spread is about 0.04 pt.", ""]
    for norm, title in (("none", "Raw scores (the KVC scoring)"),
                        ("qcal", "With quality-aware score calibration (post-hoc; out-of-fold over 2 halves of the users)"),
                        ("qcal_pair", "With pairwise quality calibration (as a KVC submission: G=1 model per pair, "
                                      "averaged over the G samples; out-of-fold)")):
        L += [f"## {title}", "",
              "| setting | seed | train val | " + " | ".join(f"G={G}" for G in show) + " |",
              "|---|---|---|" + "---|" * len(show)]
        for st, stage, desc, res in rows:
            res = {sd: r for sd, r in res.items() if norm in r["norms"]}
            if not res:
                continue
            for seed, r in res.items():
                L.append(f"| {st} | {seed} | {fmt(r['train_val_eer'] or float('nan'))} | " + " | ".join(
                    f"{fmt(get(r, norm, G, 'global_eer'))} / {fmt(get(r, norm, G, 'per_subject_eer'))}" for G in show) + " |")
            m = {G: (np.mean([get(r, norm, G, "global_eer") for r in res.values()]),
                     np.mean([get(r, norm, G, "per_subject_eer") for r in res.values()]),
                     np.std([get(r, norm, G, "global_eer") for r in res.values()], ddof=1) if len(res) > 1 else np.nan)
                 for G in show}
            means[(norm, st)] = m
            tv = np.mean([r["train_val_eer"] or np.nan for r in res.values()])
            L.append(f"| **{st}** | mean of {len(res)} | {fmt(tv)} | " + " | ".join(
                f"**{fmt(m[G][0])}**{'' if np.isnan(m[G][2]) else ' ±' + fmt(m[G][2])} / **{fmt(m[G][1])}**"
                for G in show) + " |")
        L.append("")
        if (norm, "ref") in means:
            L += [f"Change in mean global EER vs the baseline on the same schedule, under the same scoring "
                  f"(pt; negative is better; ± in the table above = sd over seeds). Stages 1-2 vs `ref` (12k "
                  f"steps); stage 3 (60k steps) vs `ref24k`, the current typezed model; stage 4 vs `k3_ms` "
                  f"(the stage-1/2 winner, 12k steps); stage 5 vs `final60k`:", "",
                  "| setting | vs | " + " | ".join(f"G={G}" for G in show) + " |", "|---|---|" + "---|" * len(show)]
            for st, stage, *_ in rows:
                refs = (["ref60k", "ref24k"] if st == "final60k" else ["ref24k"] if stage == 3
                        else ["k3_ms"] if stage == 4 else ["final60k"] if stage == 5 else ["ref"])
                for ref in refs:
                    if (norm, st) not in means or (norm, ref) not in means or st == ref:
                        continue
                    base = means[(norm, ref)]
                    L.append(f"| {st} | {ref} | " + " | ".join(
                        f"{100 * (means[(norm, st)][G][0] - base[G][0]):+.2f}" for G in show) + " |")
            L.append("")
    L += ["Settings:", ""] + [f"* `{st}` (stage {stage}): {desc}" for st, stage, desc, _ in rows]
    text = "\n".join(L) + "\n"
    out_path.write_text(text, encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="cpu: score without touching the GPU (e.g. while it trains)")
    ap.add_argument("--out", default="runs/fewshot_val.md")
    a = ap.parse_args()
    runs = [resolve(r) for r in a.runs.split(",") if r]
    todo = [r for r in runs if a.force or not (r / CACHE).exists()]
    if todo:
        device = torch.device(a.device)
        _, _, _, cfg0 = load(todo[0], "cpu")
        corpus = Corpus(cfg0["data"]["stores"], cfg0["data"].get("split"),
                        int(cfg0["data"].get("min_train_sessions", 2)))
        trials = kvc_trials(corpus, "val", None, seed=0)
        for run in todo:
            t0 = time.time()
            res = score_run(run, corpus, trials, device)
            dump_json(res, run / CACHE)
            r = res["norms"]
            print(f"{run.name} ({time.time() - t0:.0f}s): " + "  ".join(
                f"G={G} {fmt(r['none'][G]['global_eer'])}/{fmt(r['none'][G]['per_subject_eer'])}"
                f" (qcal {fmt(r['qcal'][G]['global_eer'])}/{fmt(r['qcal'][G]['per_subject_eer'])})" for G in GS), flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if a.report:
        report(resolve(a.out))


if __name__ == "__main__":
    main()
