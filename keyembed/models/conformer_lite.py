"""Conformer-lite keystroke encoder (the main model).

tokens -> N x [ FFN/2 -> RoPE self-attention -> depthwise-conv module -> FFN/2 ]
       -> attentive statistics pooling -> BN -> Linear -> BN -> embedding

Local convolution captures digraph/trigraph rhythm; attention captures
sentence-level context (pauses, speed drift). This mirrors what won KVC
(recurrent + convolutional branches) in a single modern block.
"""

from __future__ import annotations

import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F

from ..data.features import FEATURE_SCALE, SLOG_SCALE_MS
from .common import AttentiveStatsPool, KeystrokeInput


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        assert dim % 2 == 0
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, L: int, device, dtype):
        t = torch.arange(L, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _rope(x, cos, sin):
    return x * cos + _rotate_half(x) * sin


class MHSA(nn.Module):
    """time_heads > 0: the first time_heads heads rotate by elapsed typing time (``t``, in rope units of
    ``rope_time`` ms) instead of by token index, so attention sees real time gaps (pauses, bursts), while
    the other heads keep the index positions."""

    def __init__(self, d: int, heads: int, dropout: float, time_heads: int = 0):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh = heads, d // heads
        self.nt = min(int(time_heads), heads)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.rope = RotaryEmbedding(self.dh)
        self.p = dropout

    def forward(self, x, mask, t=None):
        B, L, d = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        cos, sin = self.rope(L, x.device, q.dtype)
        if t is not None and self.nt > 0:
            f = t.float()[..., None] * self.rope.inv_freq          # [B, L, dh/2]
            f = torch.cat([f, f], dim=-1)[:, None]                  # [B, 1, L, dh]
            ct, st = f.cos().to(q.dtype), f.sin().to(q.dtype)
            n = self.nt
            q = torch.cat([_rope(q[:, :n], ct, st), _rope(q[:, n:], cos, sin)], dim=1)
            k = torch.cat([_rope(k[:, :n], ct, st), _rope(k[:, n:], cos, sin)], dim=1)
        else:
            q = _rope(q, cos, sin)
            k = _rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask[:, None, None, :], dropout_p=self.p if self.training else 0.0
        )
        return self.out(y.transpose(1, 2).reshape(B, L, d))


class FeedForward(nn.Module):
    def __init__(self, d: int, mult: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d * mult), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d * mult, d), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class ConvModule(nn.Module):
    def __init__(self, d: int, kernel: int, dropout: float):
        super().__init__()
        assert kernel % 2 == 1, "conv_kernel must be odd"
        self.norm = nn.LayerNorm(d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d)
        self.norm2 = nn.LayerNorm(d)
        self.pw2 = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        y = F.glu(self.pw1(self.norm(x)), dim=-1)
        y = y.masked_fill(~mask[..., None], 0.0)
        y = self.dw(y.transpose(1, 2)).transpose(1, 2)
        y = self.pw2(F.silu(self.norm2(y)))
        return self.drop(y)


class ConformerBlock(nn.Module):
    def __init__(self, d: int, heads: int, ff_mult: int, kernel: int, dropout: float, use_conv: bool = True,
                 time_heads: int = 0):
        super().__init__()
        self.ff1 = FeedForward(d, ff_mult, dropout)
        self.att_norm = nn.LayerNorm(d)
        self.att = MHSA(d, heads, dropout, time_heads)
        self.att_drop = nn.Dropout(dropout)
        self.conv = ConvModule(d, kernel, dropout) if use_conv else None   # None: Transformer block (ablation)
        self.ff2 = FeedForward(d, ff_mult, dropout)
        self.out_norm = nn.LayerNorm(d)

    def forward(self, x, mask, t=None):
        x = x + 0.5 * self.ff1(x)
        x = x + self.att_drop(self.att(self.att_norm(x), mask, t))
        if self.conv is not None:
            x = x + self.conv(x, mask)
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)


class StatsPool(nn.Module):
    """Unweighted masked mean and std over time -> [B, 2d] (the ablation of attentive pooling)."""

    def forward(self, x, mask):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x, m = x.float(), mask[..., None].float()
            n = m.sum(1).clamp_min(1.0)
            mu = (x * m).sum(1) / n
            sd = (((x - mu[:, None]) ** 2 * m).sum(1) / n).clamp_min(1e-5).sqrt()
            return torch.cat([mu, sd], -1)


class ConformerLite(nn.Module):
    supports_mtm = True

    def __init__(
        self,
        d_model: int = 192,
        n_layers: int = 6,
        n_heads: int = 4,
        ff_mult: int = 2,
        conv_kernel: int = 7,
        dropout: float = 0.1,
        emb_dim: int = 256,
        key_dim: int = 32,
        att_dim: int = 128,
        use_residuals: bool = True,
        mfa: bool = False,
        grad_ckpt: int = 0,
        use_conv: bool = True,
        pooling: str = "attentive",
        rope_time: float = 0.0,
        rope_time_heads: int = 2,
        rel_feats: bool = False,
    ):
        super().__init__()
        self.d_model, self.emb_dim = d_model, emb_dim
        # recompute the first grad_ckpt blocks in the backward pass instead of storing their activations
        # (training only; trades ~10% compute per block for memory, e.g. to stay inside a 6 GB laptop GPU)
        self.grad_ckpt = int(grad_ckpt)
        # rope_time > 0: time-aware rotary positions on rope_time_heads heads, one rope unit = rope_time ms
        self.rope_time = float(rope_time)
        th = int(rope_time_heads) if self.rope_time > 0 else 0
        self.input = KeystrokeInput(d_model, key_dim, dropout, use_residuals, rel_feats)
        self.blocks = nn.ModuleList(
            [ConformerBlock(d_model, n_heads, ff_mult, conv_kernel, dropout, use_conv, th) for _ in range(n_layers)]
        )
        # multi-scale feature aggregation (MFA-Conformer, Zhang et al., Interspeech 2022): pool the
        # concatenated outputs of every block, not only the last, so low-level timing detail from the
        # early blocks reaches the embedding directly
        self.mfa = bool(mfa)
        d_pool = d_model * n_layers if self.mfa else d_model
        self.mfa_norm = nn.LayerNorm(d_pool) if self.mfa else None
        # "attentive": attention-weighted mean and std; "stats": plain masked mean and std (ablation)
        assert pooling in ("attentive", "stats"), f"unknown pooling {pooling!r}"
        self.pool = AttentiveStatsPool(d_pool, att_dim) if pooling == "attentive" else StatsPool()
        self.head = nn.Sequential(nn.BatchNorm1d(2 * d_pool), nn.Linear(2 * d_pool, emb_dim), nn.BatchNorm1d(emb_dim))

    def forward(self, keys, cont, mask, mtm_mask=None, lat_mask=None, return_frames: bool = False):
        x = self.input(keys, cont, mtm_mask, lat_mask, mask)
        t = None
        if self.rope_time > 0:
            # elapsed time from the press-press latency column (slog, scaled; 0 at segment starts)
            pp = cont[..., 1].float()
            if mtm_mask is not None:
                pp = pp.masked_fill(mtm_mask | (lat_mask if lat_mask is not None else mtm_mask), 0.0)
            ms = torch.expm1(pp.abs() / FEATURE_SCALE) * SLOG_SCALE_MS
            t = torch.cumsum(ms * mask, dim=1) / self.rope_time
        outs = []
        for i, blk in enumerate(self.blocks):
            if self.training and i < self.grad_ckpt and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(blk, x, mask, t, use_reentrant=False)
            else:
                x = blk(x, mask, t)
            outs.append(x)
        pooled = self.pool(self.mfa_norm(torch.cat(outs, -1)) if self.mfa else x, mask)
        with torch.autocast(device_type=pooled.device.type, enabled=False):
            emb = self.head(pooled.float())
        return {"emb": emb, "frames": x if return_frames else None}
