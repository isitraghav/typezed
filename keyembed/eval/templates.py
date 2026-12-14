"""Templates from several samples, and all-pairs scoring for small test sets."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import eer, fnmr_at_fmr
from .protocol import embed_items

CHUNK = 3  # samples per forward pass: the model was trained on 1-3 sentences


def chunked(sess, chunk: int = CHUNK):
    return [tuple(int(s) for s in sess[i:i + chunk]) for i in range(0, len(sess), chunk)]


def embed_groups(model, corpus, prior, groups, device, max_len: int = 512, workers: int = 6,
                 chunk: int = CHUNK, metric: str = "cosine") -> torch.Tensor:
    """groups: list of (store_index, user, [session ids]). Long groups are split into
    chunks of <= ``chunk`` sessions, embedded, and averaged. Returns [len(groups), D]:
    L2-normalised for cosine models, the plain mean for Euclidean ones (set-margin)."""
    items, owner = [], []
    for j, (si, u, sess) in enumerate(groups):
        for c in chunked(sess, chunk):
            items.append((si, u, c))
            owner.append(j)
    e = embed_items(model, corpus, items, prior, max_len, device, batch_size=512, num_workers=workers)
    if metric == "cosine":
        e = F.normalize(e, dim=-1)
    owner = torch.as_tensor(owner)
    out = torch.zeros(len(groups), e.shape[1]).index_add_(0, owner, e)
    if metric == "cosine":
        return F.normalize(out, dim=-1)
    return out / torch.bincount(owner, minlength=len(groups)).clamp_min(1)[:, None].float()


def score_matrix(Q: torch.Tensor, T: torch.Tensor, metric: str = "cosine") -> torch.Tensor:
    """Similarity [probes, templates]: cosine, or negative Euclidean distance."""
    return Q @ T.t() if metric == "cosine" else -torch.cdist(Q, T)


def all_pairs_report(S: torch.Tensor | np.ndarray, owner) -> dict:
    """S[probe, template] similarities; owner[probe] = index of its own template.
    Every other template is an impostor (all pairs; fine for test sets of <= a few thousand users)."""
    S = torch.as_tensor(S, dtype=torch.float32)
    owner = torch.as_tensor(owner, dtype=torch.long)
    nq, U = S.shape
    idx = torch.arange(nq)
    gen = S[idx, owner].numpy()
    mask = torch.ones_like(S, dtype=torch.bool)
    mask[idx, owner] = False
    imp = S[mask].numpy()
    f = fnmr_at_fmr(gen, imp)
    return {"eer": eer(gen, imp), "fnmr@fmr1%": f[0.01], "fnmr@fmr0.1%": f[0.001],
            "rank1": float((S.argmax(1) == owner).float().mean()), "users": int(U), "probes": int(nq),
            "genuine": int(gen.size), "impostor": int(imp.size)}
