"""Open-set verification + identification protocol on unseen users.

For every evaluated user (needs E*Se + Q*Sp sessions, in chronological order):
  enrolment : E samples of Se sentences each (the first sessions)
  probes    : Q samples of Sp sentences each (the following sessions)

Verification (KVC-style): score(probe, user) = mean over the E enrolment samples
of the similarity (or similarity to the mean template). Genuine = own probes;
impostors = one random probe from each of I other users. Reports global EER,
FNMR @ FMR 0.1/1/10 %, AUC and mean per-subject EER.

Identification: closed-set rank-1 of every probe against mean enrolment
templates of a gallery of G users (several G, to show how it scales).

``kvc_like``      E=5, Q=10, Se=Sp=1  (mirrors KVC; ~50 keystrokes per sample)
``three_sentence``E=2, Q=3,  Se=Sp=3  (the "2-3 sentences in, identity out" use case)
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..data.dataset import Corpus, EvalDataset, collate
from ..data.features import TimingPrior
from .metrics import eer, verification_report

PROTOCOLS: dict[str, dict] = {
    "kvc_like": dict(enroll_samples=5, probe_samples=10, enroll_sentences=1, probe_sentences=1),
    "three_sentence": dict(enroll_samples=2, probe_samples=3, enroll_sentences=3, probe_sentences=3),
    "one_vs_three": dict(enroll_samples=1, probe_samples=4, enroll_sentences=3, probe_sentences=3),
}

DEFAULTS = dict(
    impostors_per_user=20,
    max_users=None,
    score="mean",             # mean | template
    rank1_gallery=[100, 1000, "all"],
    as_norm=False,
    cohort_users=2000,
    as_norm_topk=200,
    seed=0,
    batch_size=512,
    max_len=512,
    num_workers=0,
    store=None,               # restrict to one store index (per-dataset numbers)
    quantize_ms=None,         # floor enrolment+probe timestamps to this timer resolution
    group_by=None,            # user-metadata field, e.g. KEYBOARD_TYPE -> EER per group
    impostors="random",       # random | demographic (KVC-style: half same gender+age band)
)


def resolve_protocol(p: dict | str) -> dict:
    if isinstance(p, str):
        p = {"name": p}
    p = dict(p)
    name = p.get("name", "kvc_like")
    out = {**DEFAULTS, **PROTOCOLS.get(name, {}), **p}
    out["name"] = name
    return out


@torch.no_grad()
def embed_items(model, corpus: Corpus, items, prior: TimingPrior | None, max_len: int, device,
                batch_size: int = 512, num_workers: int = 0, quantize_ms: float | None = None) -> torch.Tensor:
    ds = EvalDataset(corpus, items, prior, max_len, quantize_ms=quantize_ms)
    # Fast path: items sorted by length and packed to a token budget, so batches carry almost no padding
    # (unsorted batches of 512 pad every sentence to the longest one). Results are returned in item order;
    # padding is masked everywhere (attention, conv, pooling; BN in eval mode), so embeddings do not depend
    # on batch composition beyond float rounding.
    lens = np.array([min(sum(int(corpus.stores[si].offsets[x + 1] - corpus.stores[si].offsets[x]) for x in sess),
                         int(max_len)) for si, _, sess in items], dtype=np.int64)
    order = np.argsort(-lens, kind="stable")
    budget = max(int(batch_size), 1) * 192          # tokens per batch (512 x 192 = 98k: about 1 GB at width 256)
    budget = int(os.environ.get("KEYEMBED_TOKEN_BUDGET", budget))   # smaller when sharing the GPU
    batches, i = [], 0
    while i < len(order):
        b = max(1, min(4 * int(batch_size), budget // max(int(lens[order[i]]), 1)))
        batches.append(order[i:i + b].tolist())
        i += b
    loader = DataLoader(ds, batch_sampler=batches, collate_fn=collate, num_workers=num_workers,
                        pin_memory=device.type == "cuda", persistent_workers=False,
                        prefetch_factor=4 if num_workers > 0 else None)
    was_training = model.training
    model.eval()
    out = torch.empty(len(items), getattr(model, "emb_dim", 1))
    use_amp = device.type == "cuda"
    # bf16 where the GPU has it natively, else fp16 (T4); embeddings are normalised, so fp16 range is ample
    amp_dtype = torch.bfloat16 if not use_amp or torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    for bi, b in enumerate(loader):
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            e = model(b["keys"].to(device, non_blocking=True), b["cont"].to(device, non_blocking=True),
                      b["mask"].to(device, non_blocking=True))["emb"]
        if out.shape[1] != e.shape[1]:
            out = torch.empty(len(items), e.shape[1])
        out[batches[bi]] = e.float().cpu()
    model.train(was_training)
    return out


def similarity(a: torch.Tensor, b: torch.Tensor, metric: str) -> torch.Tensor:
    """Pairwise similarity [..., N, M]. Cosine expects normalised inputs."""
    if metric == "cosine":
        return a @ b.transpose(-1, -2)
    d2 = (a * a).sum(-1)[..., :, None] + (b * b).sum(-1)[..., None, :] - 2.0 * a @ b.transpose(-1, -2)
    return -d2.clamp_min(0.0).sqrt()


def build_trials(corpus: Corpus, split: str, p: dict):
    E, Q, Se, Sp = p["enroll_samples"], p["probe_samples"], p["enroll_sentences"], p["probe_sentences"]
    need = E * Se + Q * Sp
    rng = np.random.default_rng(p["seed"])
    spu = [s.sessions_per_user() for s in corpus.stores]
    users = [(int(si), int(u)) for si, u in corpus.splits[split]
             if spu[si][u] >= need and (p.get("store") is None or int(si) == int(p["store"]))]
    if p["max_users"] and len(users) > p["max_users"]:
        pick = np.sort(rng.choice(len(users), size=p["max_users"], replace=False))
        users = [users[i] for i in pick]
    enroll, probe = [], []
    for si, u in users:
        sess = corpus.user_sessions(si, u)[:need]
        for e in range(E):
            enroll.append((si, u, tuple(int(s) for s in sess[e * Se:(e + 1) * Se])))
        base = E * Se
        for q in range(Q):
            probe.append((si, u, tuple(int(s) for s in sess[base + q * Sp: base + (q + 1) * Sp])))
    return users, enroll, probe


def _asnorm_stats(x: torch.Tensor, cohort: torch.Tensor, metric: str, k: int, chunk: int = 512):
    """Mean/std of the top-k cohort similarities of every vector in x [..., D]."""
    lead = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1])
    k = min(k, cohort.shape[0])
    mus, sds = [], []
    for a in range(0, flat.shape[0], chunk):
        top = similarity(flat[a:a + chunk], cohort, metric).topk(k, dim=-1).values
        mus.append(top.mean(-1))
        sds.append(top.std(-1).clamp_min(1e-4))
    return torch.cat(mus).view(lead), torch.cat(sds).view(lead)


@torch.no_grad()
def run_protocol(model, corpus: Corpus, split: str, prior: TimingPrior | None, protocol: dict | str,
                 device, metric: str = "cosine") -> dict:
    p = resolve_protocol(protocol)
    users, enroll_items, probe_items = build_trials(corpus, split, p)
    U = len(users)
    res: dict = {"protocol": p["name"], "split": split, "n_users": U}
    if U < 3:
        res["error"] = "not enough users with the required number of sessions"
        return res
    E, Q = p["enroll_samples"], p["probe_samples"]
    emb_kw = dict(prior=prior, max_len=p["max_len"], device=device, batch_size=p["batch_size"], num_workers=p["num_workers"])
    q = p.get("quantize_ms")
    enr = embed_items(model, corpus, enroll_items, quantize_ms=q, **emb_kw)
    prb = embed_items(model, corpus, probe_items, quantize_ms=q, **emb_kw)
    if q:
        res["quantize_ms"] = q
    if metric == "cosine":
        enr, prb = F.normalize(enr, dim=-1), F.normalize(prb, dim=-1)
    D = enr.shape[-1]
    enr = enr.view(U, E, D).to(device)
    prb = prb.view(U, Q, D).to(device)
    templ = enr.mean(1)
    if metric == "cosine":
        templ = F.normalize(templ, dim=-1)

    def score(probes: torch.Tensor, user_idx: torch.Tensor) -> torch.Tensor:
        """probes [U, n, D] scored against enrolment of user_idx [U]."""
        if p["score"] == "template":
            return similarity(probes, templ[user_idx][:, None, :], metric)[..., 0]
        return similarity(probes, enr[user_idx], metric).mean(-1)

    idx = torch.arange(U, device=device)
    gen = score(prb, idx)  # [U, Q]
    rng = np.random.default_rng(p["seed"] + 1)
    I = min(p["impostors_per_user"], U - 1)
    if p.get("impostors", "random") == "demographic":
        others = demographic_impostors(corpus, users, I, rng)
        res["impostors"] = "demographic"
    else:
        others = np.empty((U, I), dtype=np.int64)
        for u in range(U):  # I distinct users != u
            o = rng.choice(U - 1, size=I, replace=False)
            o[o >= u] += 1
            others[u] = o
    which = rng.integers(0, Q, size=others.shape)
    imp_probes = prb[torch.as_tensor(others, device=device), torch.as_tensor(which, device=device)]  # [U, I, D]
    imp = score(imp_probes, idx)  # [U, I]

    if p["as_norm"]:
        cohort_items = _cohort_items(corpus, p, rng)
        if cohort_items:
            coh = embed_items(model, corpus, cohort_items, **emb_kw)
            if metric == "cosine":
                coh = F.normalize(coh, dim=-1)
            coh = coh.to(device)
            k = p["as_norm_topk"]
            mu_e, sd_e = _asnorm_stats(templ, coh, metric, k)          # [U]
            mu_g, sd_g = _asnorm_stats(prb, coh, metric, k)            # [U, Q]
            mu_i, sd_i = _asnorm_stats(imp_probes, coh, metric, k)     # [U, I]
            gen = 0.5 * ((gen - mu_e[:, None]) / sd_e[:, None] + (gen - mu_g) / sd_g)
            imp = 0.5 * ((imp - mu_e[:, None]) / sd_e[:, None] + (imp - mu_i) / sd_i)
            res["as_norm_cohort"] = len(cohort_items)

    g_np, i_np = gen.cpu().numpy(), imp.cpu().numpy()
    res.update(verification_report(g_np.ravel(), i_np.ravel()))
    res["eer_per_subject"] = float(np.nanmean([eer(g_np[u], i_np[u]) for u in range(U)]))

    if p.get("group_by"):
        # EER of each user group (its users' genuine scores vs the impostor attempts against them)
        field = p["group_by"]
        groups = np.array([str(corpus.stores[si].user_meta[u].get(field, "?")) for si, u in users])
        res["groups"] = {}
        for g in sorted(set(groups)):
            sel = groups == g
            if sel.sum() >= 20:
                res["groups"][g] = {"n_users": int(sel.sum()), "eer": eer(g_np[sel].ravel(), i_np[sel].ravel())}

    # identification
    probes_flat = prb.reshape(U * Q, D)
    truth = torch.arange(U, device=device).repeat_interleave(Q)
    rng_id = np.random.default_rng(p["seed"] + 2)
    for G in p["rank1_gallery"]:
        g = U if G == "all" else int(G)
        if g > U:
            continue
        gal = torch.as_tensor(np.sort(rng_id.choice(U, size=g, replace=False)), device=device) if g < U else idx
        sel = torch.isin(truth, gal)
        pr, tr = probes_flat[sel], truth[sel]
        pos = torch.full((U,), -1, device=device, dtype=torch.long)
        pos[gal] = torch.arange(g, device=device)
        correct = 0
        for a in range(0, pr.shape[0], 4096):
            s = similarity(pr[a:a + 4096], templ[gal], metric)
            correct += (s.argmax(1) == pos[tr[a:a + 4096]]).sum().item()
        res[f"rank1@{'all' if G == 'all' else g}"] = correct / max(pr.shape[0], 1)
        if G == "all":
            res["rank1_gallery_all"] = U
    return res


AGE_BINS = (18, 26, 36, 46, 56)  # <18, 18-25, 26-35, 36-45, 46-55, 56+


def demographic_group(meta: dict) -> str:
    try:
        age = int(float(meta.get("AGE", "")))
        band = int(np.searchsorted(AGE_BINS, age, side="right"))
    except ValueError:
        band = -1
    return f"{str(meta.get('GENDER', '?')).lower()}|{band}"


def demographic_impostors(corpus: Corpus, users, I: int, rng: np.random.Generator) -> np.ndarray:
    """KVC-style impostors: half from users of the same gender and age band (harder),
    half from users of different groups. Falls back to random users when a group is small."""
    U = len(users)
    groups = np.array([demographic_group(corpus.stores[si].user_meta[u]) for si, u in users])
    members: dict[str, np.ndarray] = {g: np.nonzero(groups == g)[0] for g in set(groups)}
    out = np.empty((U, I), dtype=np.int64)
    n_same = I // 2
    for u in range(U):
        same = members[groups[u]]
        same = same[same != u]
        pick_same = rng.choice(same, size=min(n_same, same.size), replace=False) if same.size else np.empty(0, np.int64)
        chosen = set(pick_same.tolist()) | {u}
        rest = []
        need = I - pick_same.size
        n_diff = U - members[groups[u]].size
        allow_any = same.size < n_same or n_diff < need  # tiny groups: fall back to random users
        while len(rest) < need:
            c = int(rng.integers(U))
            if c not in chosen and (allow_any or groups[c] != groups[u]):
                chosen.add(c)
                rest.append(c)
        out[u] = np.concatenate([pick_same, np.asarray(rest, dtype=np.int64)])
    return out


def _cohort_items(corpus: Corpus, p: dict, rng: np.random.Generator):
    tr = corpus.splits["train"]
    if len(tr) == 0:
        return []
    n = min(p["cohort_users"], len(tr))
    items = []
    S = p["probe_sentences"]
    for j in rng.choice(len(tr), size=n, replace=False):
        si, u = (int(v) for v in tr[j])
        sess = corpus.user_sessions(si, u)
        if len(sess) >= S:
            items.append((si, u, tuple(int(s) for s in sess[:S])))
    return items
