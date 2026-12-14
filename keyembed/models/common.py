"""Building blocks shared by all encoders."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.features import LATENCY_COLS, N_CONT
from ..data.keyboard import PAD_ID, VOCAB_SIZE, layout_table


class KeystrokeInput(nn.Module):
    """keys [B,L] + cont [B,L,C] -> token vectors [B,L,d].

    Each key contributes a learned embedding plus its physical position
    (x, y, hand, known) so that unseen layouts/keys still carry geometry.
    ``mtm_mask`` / ``lat_mask`` hide features for masked-timing pre-training.
    """

    def __init__(self, d_model: int, key_dim: int = 32, dropout: float = 0.1, use_residuals: bool = True,
                 rel_feats: bool = False):
        super().__init__()
        # rel_feats: also feed the 7 timing columns relative to the sample's own mean (session-relative
        # rhythm, independent of overall speed)
        self.rel_feats = bool(rel_feats)
        self.key_emb = nn.Embedding(VOCAB_SIZE, key_dim, padding_idx=PAD_ID)
        self.register_buffer("layout", torch.from_numpy(layout_table()), persistent=False)
        keep = torch.ones(N_CONT)
        if not use_residuals:
            keep[4:7] = 0.0
        self.register_buffer("cont_keep", keep, persistent=False)
        lat = torch.zeros(N_CONT)
        lat[list(LATENCY_COLS)] = 1.0
        self.register_buffer("lat_cols", lat, persistent=False)
        in_dim = key_dim + 4 + N_CONT + (7 if self.rel_feats else 0)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model), nn.LayerNorm(d_model)
        )
        self.mask_token = nn.Parameter(torch.zeros(d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, keys, cont, mtm_mask=None, lat_mask=None, mask=None):
        cont = cont * self.cont_keep
        if mtm_mask is not None:
            cont = cont.masked_fill(mtm_mask[..., None], 0.0)
        if lat_mask is not None:
            cont = cont * (1.0 - lat_mask[..., None].to(cont.dtype) * self.lat_cols)
        parts = [self.key_emb(keys), self.layout[keys], cont]
        if self.rel_feats:
            m = (mask if mask is not None else keys != PAD_ID)[..., None].to(cont.dtype)
            tim = cont[..., :7]
            mu = (tim * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1.0)
            parts.append((tim - mu) * m)
        x = torch.cat(parts, dim=-1)
        x = self.proj(x)
        if mtm_mask is not None:
            x = x + mtm_mask[..., None].to(x.dtype) * self.mask_token
        return self.dropout(x)


class AttentiveStatsPool(nn.Module):
    """Context-aware attentive statistics pooling (ECAPA-TDNN style).

    Channel-wise attention over time, conditioned on global mean/std; returns
    the attention-weighted mean and std -> [B, 2d]. Length-agnostic, so one
    model handles 1 sentence or 5.
    """

    def __init__(self, d: int, att_dim: int = 128, global_context: bool = True):
        super().__init__()
        self.global_context = global_context
        in_dim = 3 * d if global_context else d
        self.att = nn.Sequential(nn.Linear(in_dim, att_dim), nn.Tanh(), nn.Linear(att_dim, d))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            m = mask[..., None].float()
            n = m.sum(1).clamp_min(1.0)
            h = x
            if self.global_context:
                mu_g = (x * m).sum(1) / n
                sd_g = (((x - mu_g[:, None]) ** 2 * m).sum(1) / n).clamp_min(1e-5).sqrt()
                L = x.shape[1]
                h = torch.cat([x, mu_g[:, None].expand(-1, L, -1), sd_g[:, None].expand(-1, L, -1)], dim=-1)
            logits = self.att(h).masked_fill(~mask[..., None], float("-inf"))
            w = torch.softmax(logits, dim=1)
            mu = (w * x).sum(1)
            sd = ((w * x * x).sum(1) - mu * mu).clamp_min(1e-5).sqrt()
            return torch.cat([mu, sd], dim=-1)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask[..., None].to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp_min(1.0)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class DomainHead(nn.Module):
    """Adversarial dataset/device classifier behind a gradient-reversal layer."""

    def __init__(self, emb_dim: int, n_domains: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(emb_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_domains))

    def forward(self, emb: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
        return self.net(GradReverse.apply(emb, lam))


class MTMHead(nn.Module):
    """Predicts the 4 slog timings of masked keystrokes from frame features."""

    def __init__(self, d_model: int, n_out: int = 4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, n_out))

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.net(frames)


def lengths_of(mask: torch.Tensor) -> torch.Tensor:
    return mask.sum(1).clamp_min(1).cpu()


def zero_pad(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return x.masked_fill(~mask[..., None], 0.0)


__all__ = [
    "KeystrokeInput", "AttentiveStatsPool", "masked_mean", "DomainHead", "MTMHead", "GradReverse",
    "lengths_of", "zero_pad", "F",
]


class LivenessHead(nn.Module):
    """Human vs. synthetic timing, from the (unnormalised) embedding. Logit > 0 = human."""

    def __init__(self, d: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.net(emb).squeeze(-1)
