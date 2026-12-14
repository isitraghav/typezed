import numpy as np
import torch

from keyembed.data.augment import AugmentConfig
from keyembed.data.dataset import Corpus, PKBatchSampler, TrainDataset, collate
from keyembed.data.forgery import SYNTHS, ForgeryConfig, TimingProfile, forge
from keyembed.losses import forgery_hard_negative


def _session(keys, holds, dds):
    press = np.r_[0.0, np.cumsum(dds)]
    return np.asarray(keys), press, press + np.asarray(holds, dtype=float)


def test_forge_shapes_and_average():
    prof = TimingProfile([_session([65, 66, 67], [100, 80, 120], [200, 150]),
                          _session([65, 66, 68], [100, 80, 90], [200, 300])])
    rng = np.random.default_rng(0)
    keys = np.array([65, 66, 67, 90])
    for synth in SYNTHS:
        p, r = forge(keys, prof, synth, rng)
        assert p.shape == r.shape == (4,) and np.all(np.diff(p) > 0) and np.all(r > p)
    p, r = forge(keys, prof, "average", rng)
    assert np.isclose(r[0] - p[0], 100.0)        # hold of key 65: both profile values are 100
    assert np.isclose(p[1] - p[0], 200.0)        # digraph 65->66: 200 both times
    assert np.isclose(p[2] - p[1], 150.0)        # digraph 66->67 seen once
    # 67->90 unseen: backs off to the global latency mean (geometric: log-domain average)
    assert np.isclose(p[3] - p[2], np.exp(np.mean(np.log([200, 150, 200, 300]))))


def test_empty_profile_still_forges():
    p, r = forge(np.array([65, 66]), TimingProfile([]), "histogram", np.random.default_rng(1))
    assert np.all(np.isfinite(p)) and np.all(r > p)


def test_dataset_forged_twins(synthetic_store):
    corpus = Corpus([{"path": str(synthetic_store)}], {"test_users": 10, "val_users": 5}, 2)
    fcfg = ForgeryConfig(enabled=True, frac=0.5)
    sampler = PKBatchSampler(corpus, 8, 2, (1, 2), 1, seed=0, forge_per_batch=4)
    ds = TrainDataset(corpus, None, (32, 64), 128, AugmentConfig(), forgery=fcfg)
    batch = next(iter(sampler))
    out = collate([ds[it] for it in batch], pad_multiple=32)
    assert out["keys"].shape[0] == 16 + 4 and int(out["is_forged"].sum()) == 4
    assert torch.all(out["is_forged"][16:]) and not torch.any(out["is_forged"][:16])
    # a forgery carries its victim's label and the same key sequence length (same crop)
    genuine_first = [i for i, it in enumerate(batch) if it[5]]
    assert out["label"][16:].tolist() == [batch[i][0] for i in genuine_first]


def test_forgery_hard_negative_direction():
    labels = torch.tensor([0, 0, 1, 1, 0])
    forged = torch.tensor([False, False, False, False, True])
    g = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    near = forgery_hard_negative(torch.cat([g, torch.tensor([[1.0, 0.05]])]), labels, forged, 0.05)
    far = forgery_hard_negative(torch.cat([g, torch.tensor([[0.0, 1.0]])]), labels, forged, 0.05)
    assert near > 0 and far == 0
