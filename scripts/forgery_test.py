"""Do synthetic forgeries fool the verifier? Uses the liveness dataset of
Gonzalez, Calot, Ierache & Hasperue (2022; Mendeley mzm86rcxxd).

Each human sample in that dataset comes with 25 forgeries: the same key sequence
with timings synthesised by 5 methods (uniform, average, Gaussian, histogram,
non-stationary histogram), each fitted with 5 levels of attacker knowledge:
  BetweenSubject       only other people's typing (a population model)
  WithinSubject100     100 of the victim's keystrokes
  WithinSubject500 / WithinSubject2500 / WithinSubjectAll   more, up to all past samples

For every user:
  template   = first E windows (50 keys each) of their HUMAN sample 1
  genuine    = first P windows of their HUMAN sample 2
  zero-effort impostors = every other user's genuine probe
  attacks    = first P windows of each forgery of HUMAN sample 2
The identity threshold comes from genuine vs zero-effort trials only (1% FMR).
IAPMR (ISO/IEC 30107-3) = share of attacks accepted.

Runs trained with forgeries (configs/aalto_forgery_ft.yaml) also have a liveness
head. Then a sample is accepted only if it matches AND looks human; the liveness
threshold is set so that 5% of genuine (bona fide) probes are rejected
(BPCER 5%; no attack data is used to set it). Reported: IAPMR for identity only and
with the liveness gate, plus the liveness AUC (human vs that forgery type).

    python scripts/forgery_test.py --run runs/aalto_conformer_24k --subset REVIEW
    python scripts/forgery_test.py --run runs/aalto_forgery_ft --subset REVIEW
"""

import argparse

import _bootstrap  # noqa: F401
import numpy as np

from keyembed.data.sources.public import LIVENESS_PROFILES, LIVENESS_SYNTHS, LivenessZip
from keyembed.eval.metrics import auc, eer, threshold_at_fmr
from keyembed.infer import TypingEncoder
from keyembed.utils import dump_json, resolve

W = 50


def windows(pieces, n):
    """First n full 50-key windows; windows never span a logging gap."""
    out = []
    for k, p, r in pieces or []:
        out += [(k[i:i + W], p[i:i + W], r[i:i + W]) for i in range(0, len(k) - W + 1, W)]
        if len(out) >= n:
            break
    return out[:n]


def embed_groups(enc, groups, chunk=3):
    """groups: list of window lists -> (embeddings [G, D], liveness logits [G]).
    Chunks of <=3 windows are embedded; embeddings and logits are averaged per group."""
    samples, owner = [], []
    for j, g in enumerate(groups):
        for i in range(0, len(g), chunk):
            samples.append(g[i:i + chunk])
            owner.append(j)
    e, lv = enc.embed(samples, with_liveness=True)
    owner = np.asarray(owner)
    out = np.zeros((len(groups), e.shape[1]), dtype=np.float32)
    np.add.at(out, owner, e)
    live = np.zeros(len(groups))
    np.add.at(live, owner, lv)
    live /= np.bincount(owner, minlength=len(groups))
    return out / np.linalg.norm(out, axis=1, keepdims=True).clip(1e-9), live


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--zip", default="data/raw/liveness/DATASET.zip")
    ap.add_argument("--subset", default="REVIEW", help="REVIEW | GAY | GUN | LSIA | KM")
    ap.add_argument("--enroll", default="3,10", help="template sizes in windows")
    ap.add_argument("--probe", default="1,3", help="probe sizes in windows")
    ap.add_argument("--bpcer", type=float, default=0.05, help="genuine rejection allowed by the liveness gate")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    Es = [int(x) for x in a.enroll.split(",")]
    Ps = [int(x) for x in a.probe.split(",")]
    Emax, Pmax = max(Es), max(Ps)

    enc = TypingEncoder.from_run(a.run, checkpoint=a.checkpoint)
    has_live = enc.liveness_head is not None
    lz = LivenessZip(resolve(a.zip))
    index = lz.human_index((a.subset,))
    users, enrol, probe, forged = [], [], [], {}
    for u in sorted(index):
        nums = [n for _, n in index[u]]
        if 1 not in nums or 2 not in nums:
            continue
        e, g = windows(lz.sample(a.subset, u, 1), Emax), windows(lz.sample(a.subset, u, 2), Pmax)
        if len(e) < Emax or len(g) < Pmax:
            continue
        fw = {}
        for prof in LIVENESS_PROFILES:
            for syn in LIVENESS_SYNTHS:
                f = windows(lz.sample(a.subset, u, 2, f"{prof}-{syn}"), Pmax)
                if len(f) == Pmax:
                    fw[(prof, syn)] = f
        if len(fw) < len(LIVENESS_PROFILES) * len(LIVENESS_SYNTHS):
            continue
        users.append(u)
        enrol.append(e)
        probe.append(g)
        for k, v in fw.items():
            forged.setdefault(k, []).append(v)
    U = len(users)
    print(f"{a.subset}: {U} users with 2 human samples and all 25 forgeries; "
          f"liveness head: {'yes' if has_live else 'no'}", flush=True)

    out = {"run": str(resolve(a.run)), "checkpoint": a.checkpoint, "subset": a.subset, "users": U,
           "window_keys": W, "liveness_head": has_live, "bpcer_target": a.bpcer, "results": []}
    T = {E: embed_groups(enc, [x[:E] for x in enrol])[0] for E in Es}
    for P in Ps:
        G, gl = embed_groups(enc, [x[:P] for x in probe])
        Fz = {k: embed_groups(enc, [x[:P] for x in v]) for k, v in forged.items()}
        lam = float(np.quantile(gl, a.bpcer)) if has_live else -np.inf   # liveness gate on bona fide only
        for E in Es:
            S = G @ T[E].T
            gen = np.diag(S)
            imp = S[~np.eye(U, dtype=bool)]
            thr = threshold_at_fmr(imp, 0.01)
            g_ok = (gen >= thr) & (gl >= lam)
            base = {"enroll_windows": E, "probe_windows": P, "zero_effort_eer": eer(gen, imp),
                    "threshold@fmr1%": thr, "liveness_threshold": lam if has_live else None,
                    "genuine_accept_identity": float((gen >= thr).mean()),
                    "genuine_accept_with_liveness": float(g_ok.mean())}
            print(f"\n E={E} P={P}: zero-effort EER {100 * base['zero_effort_eer']:.2f}%; at the 1%-FMR threshold "
                  f"{100 * base['genuine_accept_identity']:.1f}% of genuine probes pass"
                  + (f", {100 * base['genuine_accept_with_liveness']:.1f}% with the liveness gate" if has_live else ""))
            hdr = "IAPMR identity" + (" -> with liveness gate, liveness AUC" if has_live else "")
            print(f"   {'attacker knowledge':<18}" + "".join(f"{s.replace('Synthesizer', ''):>27}" for s in LIVENESS_SYNTHS)
                  + f"     ({hdr})")
            for prof in LIVENESS_PROFILES:
                line = f"   {prof:<18}"
                for syn in LIVENESS_SYNTHS:
                    fe, fl = Fz[(prof, syn)]
                    fs = np.sum(fe * T[E], axis=1)        # forgery of user u vs u's template
                    r = {**base, "profile": prof, "synthesizer": syn,
                         "iapmr_identity": float((fs >= thr).mean()),
                         "mean_score_forgery": float(fs.mean()), "mean_score_genuine": float(gen.mean())}
                    if has_live:
                        r["iapmr_with_liveness"] = float(((fs >= thr) & (fl >= lam)).mean())
                        r["liveness_auc"] = auc(gl, fl)
                        line += f"  {100 * r['iapmr_identity']:5.1f}%->{100 * r['iapmr_with_liveness']:5.1f}% {r['liveness_auc']:.3f}"
                    else:
                        line += f"  {100 * r['iapmr_identity']:22.1f}%   "
                    out["results"].append(r)
                print(line, flush=True)
    tag = "" if a.checkpoint == "best.pt" else "_" + a.checkpoint.replace(".pt", "")
    dst = resolve(a.out) if a.out else resolve(a.run) / f"forgery_{a.subset}{tag}.json"
    dump_json(out, dst)
    print(f"\nsaved {dst}")


if __name__ == "__main__":
    main()
