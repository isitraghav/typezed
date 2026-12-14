import pytest
import torch

from keyembed.data.features import N_CONT
from keyembed.models import build_model, count_parameters
from keyembed.train import span_masks

CONFIGS = {
    "conformer_lite": dict(type="conformer_lite", d_model=64, n_layers=2, n_heads=4, emb_dim=32),
    "type2branch": dict(type="type2branch", gru_hidden=32, conv_channels=[16, 32, 64], dense=64, emb_dim=16),
    "typenet": dict(type="typenet", hidden=32),
    "momeni_transformer": dict(type="momeni_transformer", d_model=32, n_layers=2, n_heads=4, ff=64, emb_dim=16),
}


def _batch(B=4, L=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    keys = torch.randint(1, 255, (B, L), generator=g)
    cont = torch.randn(B, L, N_CONT, generator=g)
    lengths = torch.tensor([L, L - 7, 13, 1])[:B]
    mask = torch.arange(L)[None, :] < lengths[:, None]
    keys = keys.masked_fill(~mask, 0)
    cont = cont.masked_fill(~mask[..., None], 0)
    return keys, cont, mask


@pytest.mark.parametrize("name", list(CONFIGS))
def test_forward_shapes_and_padding_invariance(name):
    torch.manual_seed(0)
    model = build_model(CONFIGS[name]).eval()
    keys, cont, mask = _batch()
    emb = model(keys, cont, mask)["emb"]
    assert emb.shape == (4, model.emb_dim) and torch.isfinite(emb).all()
    # extra padding must not change the embedding
    pad = 25
    keys2 = torch.cat([keys, torch.zeros(4, pad, dtype=torch.long)], 1)
    cont2 = torch.cat([cont, torch.randn(4, pad, N_CONT) * 10], 1)   # garbage in padded slots
    mask2 = torch.cat([mask, torch.zeros(4, pad, dtype=torch.bool)], 1)
    emb2 = model(keys2, cont2, mask2)["emb"]
    assert torch.allclose(emb, emb2, atol=1e-4), (emb - emb2).abs().max()
    assert count_parameters(model) > 0


def test_mtm_masking_hides_features():
    torch.manual_seed(0)
    model = build_model(CONFIGS["conformer_lite"]).eval()
    keys, cont, mask = _batch(B=2, L=50)
    mtm, lat = span_masks(mask, 0.3, (2, 4), torch.Generator().manual_seed(1))
    assert mtm.any() and not (mtm & ~mask).any() and not (lat & mtm).any()
    out_a = model(keys, cont, mask, mtm_mask=mtm, lat_mask=lat, return_frames=True)["frames"]
    cont_b = cont.clone()
    cont_b[mtm] = 99.0  # changing hidden features must not change the output
    out_b = model(keys, cont_b, mask, mtm_mask=mtm, lat_mask=lat, return_frames=True)["frames"]
    assert torch.allclose(out_a, out_b, atol=1e-5)


def test_momeni_transformer_trains_on_real_features():
    """Momeni & BabaAli bi-encoder: features recovered from typezed's slog timings match the raw
    intervals, and one batch-all triplet step (cosine, 64 users x 8 in the real config) is finite."""
    import numpy as np

    from keyembed.data.features import featurize
    from keyembed.losses import build_loss
    from keyembed.models.baselines import MomeniTransformer

    rng = np.random.default_rng(0)
    press = np.cumsum(rng.uniform(80, 300, 30))
    release = press + rng.uniform(60, 150, 30)
    keys = rng.integers(1, 60, 30)
    cont = torch.from_numpy(featurize(keys, press, release, np.zeros(30, dtype=np.int64), None))[None]
    t = MomeniTransformer.temporal(MomeniTransformer, cont)[0].numpy()
    i = np.arange(1, 30)
    want = np.stack([release[i] - press[i], press[i] - press[i - 1], release[i] - release[i - 1],
                     press[i] - release[i - 1], release[i] - press[i - 1]], -1)
    assert np.allclose(t[1:], want, rtol=1e-3, atol=0.05)
    assert np.allclose(t[0, 1:], 0.0)

    torch.manual_seed(0)
    model = build_model(CONFIGS["momeni_transformer"]).train()
    loss_fn = build_loss({"type": "triplet_all", "margin": 0.5, "distance": "cosine"}, model.emb_dim, 0)
    keys, cont, mask = (torch.cat(x) for x in zip(_batch(seed=0), _batch(seed=1)))
    labels = torch.arange(4).repeat_interleave(2)
    loss, _ = loss_fn(model(keys, cont.clamp(-3, 3), mask)["emb"], labels)
    loss.backward()
    assert torch.isfinite(loss) and loss > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
