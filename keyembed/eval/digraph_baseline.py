"""Classic free-text baseline: mean hold time per key and mean key-down-key-down time per
digraph (log ms), compared with an L1 distance over the n-graphs two samples share
(Monrose & Rubin 1997; Gunetti & Picardi 2005 use the same features). No training,
so it is a fair zero-shot reference for the neural encoder.
"""

from __future__ import annotations

import numpy as np
import torch

MAX_DD_MS = 2000.0


class DigraphProfiles:
    def __init__(self):
        self.index: dict[tuple, int] = {}

    def _fid(self, key: tuple) -> int:
        return self.index.setdefault(key, len(self.index))

    def build(self, store, groups) -> tuple[torch.Tensor, torch.Tensor]:
        """groups: list of [session ids] -> (means [G, F], counts [G, F])."""
        rows = []
        for sess in groups:
            acc: dict[int, list[float]] = {}
            for s in sess:
                k, p, r = store.session(int(s))
                h = r - p
                for kk, hh in zip(k, h):
                    if hh > 0:
                        acc.setdefault(self._fid(("h", int(kk))), []).append(np.log(hh))
                dd = np.diff(p)
                for a, b, d in zip(k[:-1], k[1:], dd):
                    if 0 < d < MAX_DD_MS:
                        acc.setdefault(self._fid(("d", int(a), int(b))), []).append(np.log(d))
            rows.append({f: (float(np.mean(v)), len(v)) for f, v in acc.items()})
        F_ = len(self.index)
        means = torch.zeros(len(rows), F_)
        counts = torch.zeros(len(rows), F_)
        for i, row in enumerate(rows):
            if row:
                ids = torch.as_tensor(list(row.keys()))
                vals = torch.as_tensor([v[0] for v in row.values()], dtype=torch.float32)
                cnt = torch.as_tensor([v[1] for v in row.values()], dtype=torch.float32)
                means[i, ids] = vals
                counts[i, ids] = cnt
        return means, counts


def similarity(qm, qc, tm, tc, device="cpu", block: int = 64) -> torch.Tensor:
    """-(mean |q - t| over shared features). Pads feature dims if the index grew."""
    F_ = max(qm.shape[1], tm.shape[1])
    qm, qc, tm, tc = (torch.nn.functional.pad(x, (0, F_ - x.shape[1])).to(device) for x in (qm, qc, tm, tc))
    qmask, tmask = (qc > 0).float(), (tc > 0).float()
    out = torch.empty(qm.shape[0], tm.shape[0])
    for a in range(0, qm.shape[0], block):
        q, mq = qm[a:a + block, None, :], qmask[a:a + block, None, :]
        shared = mq * tmask[None]
        d = ((q - tm[None]).abs() * shared).sum(-1) / shared.sum(-1).clamp_min(1.0)
        d = torch.where(shared.sum(-1) > 0, d, torch.full_like(d, 10.0))
        out[a:a + block] = -d.cpu()
    return out
