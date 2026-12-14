import numpy as np
import torch

from keyembed.eval.metrics import auc, eer, fnmr_at_fmr
from keyembed.losses import AAMSoftmax, BatchAllTriplet, BatchHardTriplet, SetMarginLoss


def test_eer_extremes():
    assert eer([0.9, 0.8, 0.95], [0.1, 0.2, 0.3]) == 0.0
    rng = np.random.default_rng(0)
    x = rng.normal(size=20000)
    y = rng.normal(size=20000)
    assert abs(eer(x, y) - 0.5) < 0.02
    assert abs(auc(x, y) - 0.5) < 0.02


def test_eer_gaussian_known_value():
    # genuine ~ N(2,1), impostor ~ N(0,1): EER = Phi(-1) ~ 0.1587
    rng = np.random.default_rng(1)
    g, i = rng.normal(2, 1, 200000), rng.normal(0, 1, 200000)
    assert abs(eer(g, i) - 0.1587) < 0.005
    f = fnmr_at_fmr(g, i)
    assert f[0.01] > f[0.1]


def test_aam_margin_increases_loss_and_trains():
    torch.manual_seed(0)
    emb = torch.randn(32, 16, requires_grad=True)
    labels = torch.arange(8).repeat(4)
    head = AAMSoftmax(16, 8, margin=0.0, scale=30.0, subcenters=2)
    l0, _ = head(emb, labels)
    head.margin = 0.3
    l1, _ = head(emb, labels)
    assert l1 > l0
    l1.backward()
    assert emb.grad is not None and torch.isfinite(emb.grad).all()
    assert head.centers().shape == (8, 16)


def test_angular_prototypical():
    from keyembed.losses import AngularPrototypical

    torch.manual_seed(0)
    labels = torch.arange(16).repeat_interleave(2)
    centers = torch.nn.functional.normalize(torch.randn(16, 32), dim=1)
    good = centers[labels] + 0.01 * torch.randn(32, 32)
    bad = torch.randn(32, 32, requires_grad=True)
    loss = AngularPrototypical(init_scale=10.0, init_bias=-5.0)
    l_good, st = loss(good, labels)
    l_bad, _ = loss(bad, labels)
    assert l_good < l_bad and float(st["acc"]) == 1.0
    l_bad.backward()
    assert torch.isfinite(bad.grad).all()


def test_metric_losses_zero_when_separated():
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    emb = torch.tensor([[1.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 1.0, 0], [0, 0, 1.0], [0, 0, 1.0]]) * 3
    for loss in (BatchHardTriplet(margin=0.2), BatchAllTriplet(margin=0.2), SetMarginLoss(margin=1.0, beta=0.0)):
        val, _ = loss(emb, labels)
        assert float(val) == 0.0, type(loss).__name__
    noisy = emb + torch.randn_like(emb) * 5
    val, _ = SetMarginLoss(margin=1.0, beta=0.05)(noisy, labels)
    assert float(val) > 0.0


def _reference_eerloss_area(x, sets, samples, beta=0.85, steps=16):
    """The official BiDAlab/EERLoss pytorch/eerArea_torch.py forward pass (commit 80b72ac),
    restated for a sets x samples batch layout, without its print."""
    n = sets * samples
    legit = torch.zeros(n, n)
    imp = torch.tril(torch.ones(n, n), diagonal=-1)
    for i in range(sets):
        for j in range(samples):
            for k in range(j):
                legit[samples * i + j, samples * i + k] = 1.0
                imp[samples * i + j, samples * i + k] = 0.0
    d = torch.nn.functional.pairwise_distance(x.unsqueeze(1), x.unsqueeze(0), p=2)
    ls, is_ = torch.masked_select(d, legit.bool()), torch.masked_select(d, imp.bool())
    lr = torch.stack([0.5 * ls.mean(), 1.5 * is_.mean()])
    K = torch.tensor(100.0)
    for _ in range(steps):
        m_ = torch.mean(lr)
        frr = 100.0 * torch.tanh(K * (torch.maximum(m_, ls) - m_)).mean()
        far = 100.0 * torch.tanh(K * (m_ - torch.minimum(m_, is_))).mean()
        m = torch.maximum(frr, far)
        cl, cr = torch.exp(K * (frr - m)), torch.exp(K * (far - m))
        lr = torch.stack([lr[0] * (1.0 - cl) + m_ * cl, lr[1] * (1.0 - cr) + m_ * cr])
    deer = torch.mean(lr)
    tl = torch.pow(torch.maximum(torch.tensor(1e-7), (ls - deer) / deer), beta).sum() / ls.shape[0]
    tr = torch.pow(torch.maximum(torch.tensor(1e-7), (deer - is_) / deer), beta).sum() / is_.shape[0]
    return 100.0 * torch.pow(tl, 1.0 / beta) + 100.0 * torch.pow(tr, 1.0 / beta)


def test_eerloss_matches_official_and_trains():
    from keyembed.losses import EERLoss

    torch.manual_seed(0)
    S, K = 12, 4
    labels = torch.arange(S).repeat_interleave(K)
    x = torch.randn(S, 16).repeat_interleave(K, 0) + torch.randn(S * K, 16)
    a, b = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    ref = _reference_eerloss_area(a, S, K)
    ours, st = EERLoss(beta=0.85, normalize=False)(b, labels)
    assert torch.allclose(ref, ours, rtol=1e-5, atol=1e-6)
    ref.backward()
    ours.backward()
    # gradients agree up to the 1e-6 offset F.pairwise_distance adds, which the search's
    # exp(100 * (FRR - FAR)) gates amplify near a tie: compare directions
    assert torch.nn.functional.cosine_similarity(a.grad.flatten(), b.grad.flatten(), 0) > 0.999
    # label order must not matter (masks come from the labels)
    perm = torch.randperm(S * K)
    shuffled, _ = EERLoss(beta=0.85, normalize=False)(x[perm], labels[perm])
    assert torch.allclose(shuffled, ours.detach(), rtol=1e-5)
    # well separated -> ~0; cosine variant is finite
    sep = torch.nn.functional.one_hot(labels, S).float() * 5
    assert float(EERLoss(normalize=False)(sep, labels)[0]) < 1e-3
    val, st = EERLoss()(x, labels)
    assert torch.isfinite(val) and 0.0 <= float(st["batch_eer"]) <= 1.0


def test_quality_calibration_learns_length_effect():
    """Genuine scores drop for short samples; a calibration with the length as a quality
    measure must lower the global EER, and the cross-fitted scores must be finite."""
    import numpy as np

    from keyembed.eval.kvc import KVCTrials, kvc_report, kvc_report_calibrated

    rng = np.random.default_rng(0)
    U, D = 400, 32
    centers = rng.normal(size=(U, D))
    keys = rng.integers(15, 120, size=(U, 15))
    noise = 0.8 * np.sqrt(60.0 / keys)[..., None]           # short sentences are noisier
    emb = centers[:, None, :] + noise * rng.normal(size=(U, 15, D))
    emb = torch.nn.functional.normalize(torch.tensor(emb, dtype=torch.float32), dim=-1)
    qual = np.stack([np.log(keys), np.ones_like(keys, dtype=float), np.zeros((U, 15)),
                     rng.normal(size=(U, 15)) * 0.01], -1)
    imp_users = np.stack([rng.choice(np.r_[0:u, u + 1:U], 20, replace=False) for u in range(U)])
    trials = KVCTrials("val", list(range(U)), [], imp_users, rng.integers(0, 10, size=(U, 20)))
    raw = kvc_report(emb, trials, gs=(1, 2))
    cal = kvc_report_calibrated(emb, qual, trials, gs=(1, 2))
    for G in (1, 2):
        assert cal[G]["global_eer"] < raw[G]["global_eer"]


def test_multi_shot_prototypes():
    import torch.nn.functional as F

    from keyembed.losses import AngularPrototypical

    torch.manual_seed(0)
    C, K, D = 6, 4, 8
    labels = torch.arange(C).repeat_interleave(K)
    x = torch.randn(C * K, D)
    # 1-shot against a brute-force restatement: own prototype = next sample of the user,
    # other users = their first sample
    xn = F.normalize(x, dim=1).view(C, K, D)
    tot = 0.0
    for c in range(C):
        for j in range(K):
            protos = xn[:, 0].clone()
            protos[c] = xn[c, (j + 1) % K]
            tot += F.cross_entropy((10 * (xn[c, j] @ protos.t()) - 5)[None], torch.tensor([c]))
    got, _ = AngularPrototypical(shots=[1])(x, labels)
    assert torch.allclose(got, tot / (C * K), atol=1e-5)
    # reordering whole users (each keeping its sample order) does not matter; unequal group
    # sizes fall back to plain AP
    perm = (torch.randperm(C)[:, None] * K + torch.arange(K)[None]).flatten()
    a, _ = AngularPrototypical(shots=[1, 2, 3])(x, labels)
    b, _ = AngularPrototypical(shots=[1, 2, 3])(x[perm], labels[perm])
    assert torch.allclose(a, b, atol=1e-5)
    x2, l2 = torch.cat([x, torch.randn(1, D)]), torch.cat([labels, torch.tensor([0])])
    assert torch.allclose(AngularPrototypical(shots=[1, 3])(x2, l2)[0], AngularPrototypical()(x2, l2)[0])


def test_pair_logistic_global_threshold():
    from keyembed.losses import PairLogistic
    torch.manual_seed(0)
    lab = torch.arange(20).repeat_interleave(3)
    centers = torch.nn.functional.normalize(torch.randn(20, 16), dim=1)
    emb = centers[lab] + 0.05 * torch.randn(60, 16)
    loss_fn = PairLogistic()
    good, _ = loss_fn(emb, lab)
    bad, _ = loss_fn(torch.randn(60, 16), lab)
    assert good < bad
    emb = emb.requires_grad_()
    loss, st = loss_fn(emb, lab)
    loss.backward()
    assert emb.grad.abs().sum() > 0 and loss_fn.b.grad is not None and "pair_thr" in st


def test_ap_cross_batch_memory():
    from keyembed.losses import AngularPrototypical
    torch.manual_seed(0)
    ap = AngularPrototypical(shots=[1, 2], memory=100, memory_start=1).train()
    plain = AngularPrototypical(shots=[1, 2])
    sizes = []
    for _ in range(4):
        lab = torch.randint(0, 1000, (10,)).repeat_interleave(3)
        emb = torch.randn(30, 8)
        loss, _ = ap(emb, lab)
        ref, _ = plain(emb, lab)
        sizes.append(ap.mem.shape[0])
        assert torch.isfinite(loss) and loss >= ref - 1e-5   # memory only adds negatives
    assert sizes == [30, 60, 90, 100]
    # the same users again: their memory entries are masked; loss and every gradient stay finite
    emb = emb.clone().requires_grad_()
    loss, _ = ap(emb, lab)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(g).all() for g in (emb.grad, ap.w.grad, ap.b.grad))
