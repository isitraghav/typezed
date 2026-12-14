"""Audit of the final test numbers (no new decisions: re-scores the already-reported models).

1. exports test embeddings [15000, 15, D] (trial order of kvc_compare.py) for our models;
2. checks splits/aalto_kvc/score.py (cosine) against runs/kvc_compare.json;
3. bootstrap over users (1000 resamples): 95% CIs of global EER and of paired differences.

    .venv/Scripts/python.exe scripts/kvc_audit.py

Embeddings go to tmp/audit/ (large, not committed); results to runs/kvc_compare_ci.json
(summarised in runs/kvc_compare_ci.md). External embeddings: tmp/ext/t2b_data/.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "scripts")
import _bootstrap  # noqa: F401,E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from keyembed.data.dataset import Corpus  # noqa: E402
from keyembed.eval.kvc import kvc_trials  # noqa: E402
from keyembed.eval.protocol import embed_items  # noqa: E402
from kvc_compare import load  # noqa: E402

OUT = Path("tmp/audit")
OUT.mkdir(parents=True, exist_ok=True)
RUNS = ["fs_final60k_noaug_s0", "fs_final60k_noaug_s1", "aalto_momeni", "aalto_typenet"]
EXTERNAL = {"eerloss_official": "tmp/ext/t2b_data/test_emb_eer.npy", "t2b_official": "tmp/ext/t2b_data/test_emb_best.npy"}
GS = (1, 2, 5, 7, 10)
B = 1000


def main():
    dev = torch.device("cuda")
    _, _, _, cfg0 = load(Path("runs/aalto_conformer_24k"), "cpu")
    corpus = Corpus(cfg0["data"]["stores"], cfg0["data"].get("split"), int(cfg0["data"].get("min_train_sessions", 2)))
    trials = kvc_trials(corpus, "test", None, seed=0)
    U = trials.n_users
    np.save(OUT / "imp_users.npy", np.asarray(trials.imp_users))
    np.save(OUT / "imp_which.npy", np.asarray(trials.imp_which))
    metric = {}
    for r in RUNS:
        f = OUT / f"test_emb_{r}.npy"
        model, prior, m, _ = load(Path("runs") / r, dev)
        metric[r] = m
        if not f.exists():
            t = time.time()
            raw = embed_items(model, corpus, trials.items, prior, max_len=512, device=dev, batch_size=512)
            emb = (F.normalize(raw, dim=-1) if m == "cosine" else raw).view(U, 15, -1).cpu().numpy()
            np.save(f, emb.astype(np.float32))
            print(f"embedded {r} ({m}) in {time.time() - t:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()

    # 2. reference scorer vs kvc_compare.json (needs the same trials: check the csv matches)
    import csv
    rows = list(csv.reader(open("splits/aalto_kvc/trials_test.csv", encoding="utf-8")))[1:]
    idx = {r[0]: k for k, r in enumerate(rows)}
    csv_users = np.array([[idx[p] for p in r[16:36]] for r in rows])
    csv_which = np.array([[int(x) for x in r[36:56]] for r in rows])
    same = np.array_equal(csv_users, np.asarray(trials.imp_users)) and np.array_equal(csv_which, np.asarray(trials.imp_which))
    print("trials_test.csv == kvc_trials:", same, flush=True)
    ref = json.load(open("runs/kvc_compare.json"))["models"]
    check = {}
    for r in RUNS:
        out = subprocess.run([sys.executable, "splits/aalto_kvc/score.py", str(OUT / f"test_emb_{r}.npy"),
                              "--metric", metric[r]], capture_output=True, text=True).stdout
        got = {int(l.split()[0]): (float(l.split()[1]), float(l.split()[2])) for l in out.splitlines()[1:]}
        exp = {G: (100 * ref[r]["G"][str(G)]["global_eer"], 100 * ref[r]["G"][str(G)]["per_subject_eer"]) for G in GS}
        dmax = max(max(abs(got[G][0] - exp[G][0]), abs(got[G][1] - exp[G][1])) for G in GS)
        check[r] = {"score_py": got, "kvc_compare": exp, "max_abs_diff_pt": dmax}
        print(r, metric[r], "max |score.py - kvc_compare| =", f"{dmax:.4f} pt", flush=True)

    # 3. bootstrap over users
    sys.path.insert(0, "splits/aalto_kvc")
    from score import eer as eer1, scores, sim  # noqa: F401
    iu, iw = csv_users, csv_which
    embs = {r: (np.load(OUT / f"test_emb_{r}.npy"), metric[r]) for r in RUNS}
    embs.update({k: (np.load(v), "euclidean") for k, v in EXTERNAL.items()})
    rng = np.random.default_rng(0)
    counts = rng.multinomial(U, np.full(U, 1.0 / U), size=B)          # [B, U] resample weights, shared (paired)
    res = {}
    for G in (1, 5, 10):
        res[G] = {}
        per = {}
        for name, (e, m) in embs.items():
            e = e.astype(np.float32)
            if m == "cosine":
                e = e / np.linalg.norm(e, axis=-1, keepdims=True)
            g, i = scores(e, G, iu, iw, m)                        # [U, Q], [U, 20]
            per[name] = boot_eer(g, i, counts)
            res[G][name] = {"eer": float(eer1(g, i)) * 100, "lo": float(np.percentile(per[name], 2.5)),
                            "hi": float(np.percentile(per[name], 97.5))}
            print(f"G={G} {name:22s} {res[G][name]['eer']:.3f} [{res[G][name]['lo']:.3f}, {res[G][name]['hi']:.3f}]",
                  flush=True)
        ty = (per["fs_final60k_noaug_s0"] + per["fs_final60k_noaug_s1"]) / 2
        for other in ("aalto_momeni", "aalto_typenet", "eerloss_official", "t2b_official"):
            d = per[other] - ty
            res[G][f"diff_{other}_minus_typezed"] = {"lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
                                                     "ratio_lo": float(np.percentile(per[other] / ty, 2.5)),
                                                     "ratio_hi": float(np.percentile(per[other] / ty, 97.5))}
            print(f"  {other} - typezed: [{np.percentile(d, 2.5):.3f}, {np.percentile(d, 97.5):.3f}] pt; "
                  f"ratio [{np.percentile(per[other] / ty, 2.5):.2f}, {np.percentile(per[other] / ty, 97.5):.2f}]",
                  flush=True)
        d = per["eerloss_official"] - per["t2b_official"]
        res[G]["diff_eerloss_minus_t2b"] = {"lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}
        print(f"  eerloss - t2b official: [{np.percentile(d, 2.5):.3f}, {np.percentile(d, 97.5):.3f}] pt", flush=True)
    json.dump({"scorer_check": {k: {"max_abs_diff_pt": v["max_abs_diff_pt"]} for k, v in check.items()},
               "trials_csv_matches": bool(same), "bootstrap": res, "B": B}, open("runs/kvc_compare_ci.json", "w"), indent=1)


def boot_eer(g, i, counts):
    """Global EER (%) for each user-resample: weights = how often each user is drawn."""
    U, Q = g.shape
    s = np.concatenate([g.ravel(), i.ravel()])
    lab = np.concatenate([np.ones(g.size, bool), np.zeros(i.size, bool)])
    usr = np.concatenate([np.repeat(np.arange(U), Q), np.repeat(np.arange(U), i.shape[1])])
    o = np.argsort(s, kind="stable")
    lab, usr = lab[o], usr[o]
    out = np.empty(len(counts))
    for b, c in enumerate(counts):
        w = c[usr].astype(np.float64)
        gw, iw = np.where(lab, w, 0.0), np.where(lab, 0.0, w)
        fnmr = np.cumsum(gw) / gw.sum()                 # genuine at or below each score
        fmr = 1.0 - np.cumsum(iw) / iw.sum()            # impostors above it
        k = int(np.argmin(np.abs(fmr - fnmr)))
        out[b] = 50.0 * (fmr[k] + fnmr[k])
    return out


if __name__ == "__main__":
    main()
