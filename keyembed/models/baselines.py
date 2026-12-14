"""Baselines re-implemented from their papers' descriptions.

* TypeNet (Acien et al., IEEE TIFS 2022): 2-layer LSTM on 5 features
  (hold, press-press, release-release, release-press, keycode/256), output =
  final hidden state.
* Type2Branch (KVC-onGoing winner, arXiv 2405.01088): temporal attention, a
  bidirectional-GRU branch with self-attention between GRU layers, a 1D-conv
  branch with channel (SE) attention, concatenation and a 3-layer dense head.
  Our "temporal attention" is a per-timestep sigmoid gate; synthetic timing
  features are replaced by our TimingPrior residuals (same idea). These are
  faithful-in-spirit approximations, not bit-exact reproductions.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .common import KeystrokeInput, lengths_of, masked_mean, zero_pad


class TypeNet(nn.Module):
    supports_mtm = False

    def __init__(self, hidden: int = 128, dropout: float = 0.5, **_):
        super().__init__()
        self.d_model = self.emb_dim = hidden
        self.lstm1 = nn.LSTM(5, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden)
        self.lstm2 = nn.LSTM(hidden, hidden, batch_first=True)

    def forward(self, keys, cont, mask, return_frames: bool = False, **_):
        # TypeNet features: HT, PP (inter-press), RR (inter-release), RP (inter-key), keycode/256
        x = torch.stack([cont[..., 0], cont[..., 1], cont[..., 3], cont[..., 2], keys.float() / 256.0], dim=-1)
        lengths = lengths_of(mask)
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        y, _ = self.lstm1(packed)
        y, _ = pad_packed_sequence(y, batch_first=True, total_length=x.shape[1])
        y = self.norm(self.drop(y))
        packed = pack_padded_sequence(y, lengths, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm2(packed)
        return {"emb": h[-1].float(), "frames": None}


class TemporalGate(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, x):
        return x * torch.sigmoid(self.score(x))


class SqueezeExcite(nn.Module):
    def __init__(self, c: int, r: int = 8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(c, max(c // r, 8)), nn.ReLU(), nn.Linear(max(c // r, 8), c), nn.Sigmoid())

    def forward(self, x, mask):  # x [B, C, L]
        s = masked_mean(x.transpose(1, 2), mask)
        return x * self.net(s)[..., None]


class Type2Branch(nn.Module):
    supports_mtm = False

    def __init__(
        self,
        d_in: int = 64,
        key_dim: int = 16,
        gru_hidden: int = 512,
        conv_channels: tuple[int, ...] = (256, 512, 1024),
        conv_kernel: int = 6,
        dense: int = 512,
        emb_dim: int = 64,
        dropout: float = 0.5,
        n_heads: int = 4,
        use_residuals: bool = True,
    ):
        super().__init__()
        self.d_model, self.emb_dim = d_in, emb_dim
        self.input = KeystrokeInput(d_in, key_dim, 0.1, use_residuals)
        # recurrent branch
        self.r_gate = TemporalGate(d_in)
        self.gru1 = nn.GRU(d_in, gru_hidden, batch_first=True, bidirectional=True)
        self.attn = nn.MultiheadAttention(2 * gru_hidden, n_heads, dropout=0.1, batch_first=True)
        self.attn_norm = nn.LayerNorm(2 * gru_hidden)
        self.gru2 = nn.GRU(2 * gru_hidden, gru_hidden, batch_first=True, bidirectional=True)
        self.r_drop = nn.Dropout(dropout)
        # convolutional branch
        self.c_gate = TemporalGate(d_in)
        convs, ses = [], []
        c_prev = d_in
        for c in conv_channels:
            convs.append(nn.Sequential(nn.Conv1d(c_prev, c, conv_kernel, padding="same"), nn.BatchNorm1d(c), nn.ReLU()))
            ses.append(SqueezeExcite(c))
            c_prev = c
        self.convs, self.ses = nn.ModuleList(convs), nn.ModuleList(ses)
        self.c_drop = nn.Dropout(dropout)
        # fusion head
        fused = 2 * gru_hidden + conv_channels[-1]
        self.head = nn.Sequential(
            nn.Linear(fused, dense), nn.BatchNorm1d(dense), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(dense, dense), nn.BatchNorm1d(dense), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(dense, emb_dim),
        )

    def _gru(self, gru, x, lengths, L):
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        y, _ = gru(packed)
        y, _ = pad_packed_sequence(y, batch_first=True, total_length=L)
        return y

    def forward(self, keys, cont, mask, return_frames: bool = False, **_):
        x = self.input(keys, cont)
        L = x.shape[1]
        lengths = lengths_of(mask)
        # recurrent branch
        r = self._gru(self.gru1, self.r_gate(x), lengths, L)
        a, _ = self.attn(r, r, r, key_padding_mask=~mask, need_weights=False)
        r = self.attn_norm(r + a)
        r = self._gru(self.gru2, self.r_drop(r), lengths, L)
        r_vec = masked_mean(r, mask)
        # convolutional branch
        c = zero_pad(self.c_gate(x), mask).transpose(1, 2)
        for conv, se in zip(self.convs, self.ses):
            c = se(conv(c), mask)
            c = c.masked_fill(~mask[:, None, :], 0.0)
        c_vec = self.c_drop(masked_mean(c.transpose(1, 2), mask))
        with torch.autocast(device_type=x.device.type, enabled=False):
            emb = self.head(torch.cat([r_vec, c_vec], dim=-1).float())
        return {"emb": emb, "frames": None}


class MomeniTransformer(nn.Module):
    """Bi-encoder of Momeni & BabaAli ("Free-text keystroke authentication using transformers",
    arXiv 2310.11640; Soft Computing 2025), re-implemented from the paper's text:

    * 5 temporal features per keystroke pair, in ms, z-scored with fixed training-set statistics:
      HL hold, PL press-press, RL release-release, IL release-press (inner), OL press-release
      (outer: release_i - press_{i-1});
    * 5 "spatial" channels: a learned 16-d key embedding, then a 1D convolution (kernel 2,
      stride 1) over consecutive keys;
    * concatenated to 10 channels, linear projection to 256, learned positional embeddings,
      6 post-norm Transformer layers (8 heads, feed-forward 512, GELU, dropout 0.1), padding
      masked, mean pooling over valid keys, a linear layer to the 64-d embedding.

    Not stated in the paper, chosen here: the first key of a sentence gets zero latencies (as
    in the rest of typezed), the convolution is padded on the left so key i pairs with key
    i-1, and the z-score statistics are fixed: mean / sd of the five features over 20k random
    sentences of the Aalto training users (first 100 keys, first key excluded).
    """

    supports_mtm = False

    def __init__(self, d_model: int = 256, n_layers: int = 6, n_heads: int = 8, ff: int = 512,
                 dropout: float = 0.1, key_dim: int = 16, emb_dim: int = 64, max_len: int = 512,
                 feat_mean=(111.3, 242.6, 237.9, 126.6, 353.9), feat_std=(62.4, 265.3, 275.5, 266.8, 276.5), **_):
        super().__init__()
        from ..data.keyboard import VOCAB_SIZE
        self.d_model, self.emb_dim = d_model, emb_dim
        self.key_emb = nn.Embedding(VOCAB_SIZE, key_dim)
        self.key_conv = nn.Conv1d(key_dim, 5, kernel_size=2, stride=1)
        self.register_buffer("mu", torch.tensor(feat_mean, dtype=torch.float32), persistent=False)
        self.register_buffer("sd", torch.tensor(feat_std, dtype=torch.float32), persistent=False)
        self.proj = nn.Linear(10, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff, dropout, activation="gelu", batch_first=True,
                                           norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, emb_dim)

    @staticmethod
    def _ms(v: torch.Tensor) -> torch.Tensor:
        # inverse of features.py: v = FEATURE_SCALE * sign(x) * log1p(|x| / 10 ms)
        from ..data.features import FEATURE_SCALE, SLOG_SCALE_MS
        return torch.sign(v) * SLOG_SCALE_MS * torch.expm1(v.abs() / FEATURE_SCALE)

    def temporal(self, cont: torch.Tensor) -> torch.Tensor:
        ht, pp, rp, rr = (self._ms(cont[..., c].float()) for c in range(4))
        start = cont[..., 7] > 0.5
        ol = torch.where(start, torch.zeros_like(pp), pp + ht)       # release_i - press_{i-1}
        return torch.stack([ht, pp, rr, rp, ol], dim=-1)             # HL, PL, RL, IL, OL

    def forward(self, keys, cont, mask, return_frames: bool = False, **_):
        t = zero_pad((self.temporal(cont) - self.mu) / self.sd, mask)
        k = self.key_emb(keys).transpose(1, 2)                        # [B, 16, L]
        s = self.key_conv(nn.functional.pad(k, (1, 0))).transpose(1, 2)  # [B, L, 5]
        x = self.proj(torch.cat([t.to(s.dtype), s], dim=-1)) + self.pos[:, :keys.shape[1]]
        y = self.encoder(x, src_key_padding_mask=~mask)
        return {"emb": self.head(masked_mean(zero_pad(y, mask), mask)).float(), "frames": None}
