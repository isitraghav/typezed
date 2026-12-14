"""Use a trained run as an embedding model.

    from keyembed.infer import TypingEncoder
    enc = TypingEncoder.from_run("runs/aalto_conformer")
    # one sample = list of sentences; each sentence = (keycodes, press_ms, release_ms)
    e = enc.embed([[(codes, press, release), (codes2, press2, release2)]])
    enc.similarity(e[0], e_other)   # cosine, higher = more likely the same typist
"""

from __future__ import annotations

from pathlib import Path

import os

import numpy as np
import torch
import torch.nn.functional as F

from .data.dataset import collate, make_sample
from .data.features import TimingPrior
from .data.keyboard import detect_scheme, normalize_keycodes
from .models import build_model
from .utils import resolve


class TypingEncoder:
    def __init__(self, model, prior: TimingPrior | None, metric: str = "cosine", max_len: int = 512, device=None,
                 liveness_head=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()
        self.prior = prior
        self.metric = metric
        self.max_len = max_len
        self.liveness_head = liveness_head.to(self.device).eval() if liveness_head is not None else None

    @classmethod
    def from_run(cls, run_dir: str | Path, checkpoint: str = "best.pt", device=None) -> "TypingEncoder":
        run_dir = resolve(run_dir)
        ckpt = torch.load(run_dir / checkpoint, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = build_model(cfg["model"])
        model.load_state_dict(ckpt["model"])
        prior = TimingPrior.load(run_dir / "prior.npz") if (run_dir / "prior.npz").exists() else None
        loss_type = cfg.get("loss", {}).get("type", "aam")
        dist = cfg.get("loss", {}).get("distance", "cosine")
        metric = "euclidean" if loss_type == "set_margin" or dist in ("euclidean", "sqeuclidean") else "cosine"
        live = None
        lstate = {k[len("liveness."):]: v for k, v in ckpt.get("heads", {}).items() if k.startswith("liveness.")}
        if lstate:   # forgery-aware runs (configs/aalto_forgery_ft.yaml) carry a human-vs-synthetic head
            from .models.common import LivenessHead
            live = LivenessHead(model.emb_dim)
            live.load_state_dict(lstate)
        return cls(model, prior, metric, device=device, liveness_head=live)

    def _prepare(self, sample, keycode_scheme: str | None):
        segs = []
        for codes, press, release in sample:
            codes = np.asarray(codes)
            scheme = keycode_scheme or detect_scheme(codes)
            ids = normalize_keycodes(codes, scheme)
            press = np.asarray(press, dtype=np.float64)
            release = np.asarray(release, dtype=np.float64)
            order = np.argsort(press, kind="stable")
            t0 = press.min() if press.size else 0.0
            segs.append((ids[order], press[order] - t0, release[order] - t0))
        return make_sample(segs, self.prior, self.max_len)

    @torch.no_grad()
    def embed(self, samples, keycode_scheme: str | None = "js", batch_size: int = 256,
              with_liveness: bool = False, raw: bool = False, amp: bool = False):
        """-> embeddings [N, D] (normalised for cosine models, unless ``raw``); with ``with_liveness``
        also the liveness logits [N] (> 0 = looks human), NaN if the run has no liveness head.
        ``amp``: bf16 autocast on CUDA, as in evaluation (keyembed.eval.protocol.embed_items)."""
        use_amp = amp and self.device.type == "cuda"
        prepared = [self._prepare(s, keycode_scheme) for s in samples]
        # length-sorted batches under a token budget (almost no padding; bounded memory), no autograd
        lens = np.array([p["keys"].shape[0] for p in prepared], dtype=np.int64)
        order = np.argsort(-lens, kind="stable")
        budget = int(os.environ.get("KEYEMBED_TOKEN_BUDGET", batch_size * 192))
        batches, i = [], 0
        while i < len(order):
            n = max(1, min(4 * batch_size, budget // max(int(lens[order[i]]), 1)))
            batches.append(order[i:i + n])
            i += n
        out = np.zeros((len(samples), self.model.emb_dim), dtype=np.float32)
        live_arr = np.full(len(samples), np.nan, dtype=np.float32)
        self.model.eval()
        for idx in batches:
            b = collate([prepared[j] for j in idx])
            with torch.inference_mode(), torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                                        enabled=use_amp):
                e = self.model(b["keys"].to(self.device), b["cont"].to(self.device),
                               b["mask"].to(self.device))["emb"]
                e = e.float()
                if with_liveness and self.liveness_head is not None:
                    live_arr[idx] = self.liveness_head(e).cpu().numpy()
            if self.metric == "cosine" and not raw:
                e = F.normalize(e, dim=-1)
            out[idx] = e.cpu().numpy()
        if with_liveness:
            return out, live_arr
        return out

    def similarity(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a, b = np.atleast_2d(a), np.atleast_2d(b)
        if self.metric == "cosine":
            return a @ b.T
        d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
        return -np.sqrt(np.maximum(d2, 0.0))
