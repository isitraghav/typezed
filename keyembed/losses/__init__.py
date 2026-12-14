"""Losses.

* ``ap``         angular prototypical (in-batch, no class weights). Default: it is
                 sample-efficient when each user has few samples (Aalto: 15 sentences).
* ``aam``        sub-center additive angular margin softmax (ArcFace). Needs many
                 samples per class; train its class matrix with SGD
                 (``optim.head_optimizer: sgd``), Adam moves every class vector by
                 ~lr per step and drowns the signal. Good as an auxiliary loss.
* ``triplet_hard`` / ``triplet_all``  batch-hard / batch-all triplet (TypeNet-era).
* ``set_margin`` symmetric batch-all triplet on squared Euclidean distances plus
                 a radius penalty that equalises class spread (Type2Branch-style).
* ``eerloss``    EERLoss (González et al. 2026), ported from the official code: smooth
                 binary search for the batch EER threshold, area-of-overlap loss.
* ``eer``        an earlier smooth-EER variant written from the paper's description
                 (exact threshold, sigmoid-smoothed FAR/FRR).
* ``pair_logistic`` class-balanced logistic loss on every pair in the batch with ONE
                 learnable scale and bias (SigLIP-style): trains a single global accept
                 threshold for all users. Meant as an auxiliary loss next to ``ap``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AAMSoftmax(nn.Module):
    needs_classes = True
    metric = "cosine"

    def __init__(self, emb_dim: int, n_classes: int, margin: float = 0.2, scale: float = 30.0, subcenters: int = 1):
        super().__init__()
        self.n_classes, self.k = int(n_classes), int(subcenters)
        self.weight = nn.Parameter(torch.empty(self.n_classes * self.k, emb_dim))
        nn.init.normal_(self.weight, std=0.01)
        self.margin = float(margin)
        self.scale = float(scale)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor):
        with torch.autocast(device_type=emb.device.type, enabled=False):
            x = F.normalize(emb.float(), dim=1)
            w = F.normalize(self.weight.float(), dim=1)
            cos = x @ w.t()
            if self.k > 1:
                cos = cos.view(x.shape[0], self.n_classes, self.k).amax(-1)
            cos = cos.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
            m = self.margin
            target = cos.gather(1, labels[:, None])
            phi = target * math.cos(m) - torch.sqrt(1.0 - target * target) * math.sin(m)
            # keep the target logit monotonic in theta beyond pi - m
            phi = torch.where(target > math.cos(math.pi - m), phi, target - math.sin(math.pi - m) * m)
            logits = cos.scatter(1, labels[:, None], phi) * self.scale
            loss = F.cross_entropy(logits, labels)
            acc = (cos.argmax(1) == labels).float().mean()
        return loss, {"acc": acc.detach()}

    @torch.no_grad()
    def centers(self) -> torch.Tensor:
        w = F.normalize(self.weight.float(), dim=1).view(self.n_classes, self.k, -1).mean(1)
        return F.normalize(w, dim=1)


def pairwise_distance(x: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "cosine":
        x = F.normalize(x, dim=1)
        return (1.0 - x @ x.t()).clamp_min(0.0)
    sq = (x * x).sum(1)
    d2 = (sq[:, None] + sq[None, :] - 2.0 * x @ x.t()).clamp_min(0.0)
    if kind == "sqeuclidean":
        return d2
    if kind == "euclidean":
        return (d2 + 1e-12).sqrt()
    raise ValueError(kind)


def _masks(labels: torch.Tensor):
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(labels.shape[0], dtype=torch.bool, device=labels.device)
    return same & ~eye, ~same


class BatchHardTriplet(nn.Module):
    needs_classes = False

    def __init__(self, margin: float = 0.2, distance: str = "cosine", **_):
        super().__init__()
        self.margin, self.distance = float(margin), distance
        self.metric = "cosine" if distance == "cosine" else "euclidean"

    def forward(self, emb, labels):
        with torch.autocast(device_type=emb.device.type, enabled=False):
            d = pairwise_distance(emb.float(), self.distance)
            pos, neg = _masks(labels)
            hardest_pos = (d * pos).amax(1)
            hardest_neg = d.masked_fill(~neg, float("inf")).amin(1)
            valid = pos.any(1) & neg.any(1)
            loss = F.relu(hardest_pos - hardest_neg + self.margin)[valid].mean()
        return loss, {"active": (hardest_pos > hardest_neg - self.margin)[valid].float().mean().detach()}


class BatchAllTriplet(nn.Module):
    needs_classes = False

    def __init__(self, margin: float = 0.2, distance: str = "cosine", **_):
        super().__init__()
        self.margin, self.distance = float(margin), distance
        self.metric = "cosine" if distance == "cosine" else "euclidean"

    def forward(self, emb, labels):
        with torch.autocast(device_type=emb.device.type, enabled=False):
            d = pairwise_distance(emb.float(), self.distance)
            pos, neg = _masks(labels)
            t = d[:, :, None] - d[:, None, :] + self.margin  # [a, p, n]
            valid = pos[:, :, None] & neg[:, None, :]
            t = F.relu(t) * valid
            active = (t > 1e-12).sum()
            loss = t.sum() / active.clamp_min(1)
        return loss, {"active": (active.float() / valid.sum().clamp_min(1)).detach()}


class SetMarginLoss(nn.Module):
    """Symmetric batch-all triplet on squared Euclidean distance + radius penalty.

    L = mean_active[ relu(d(a,p) - d(a,n) + alpha) + relu(d(a,p) - d(p,n) + alpha) ]
        + beta * mean_k | r_k / R - 1 |
    with r_k the mean distance of class-k samples to their batch centre and R the
    mean of r_k. Re-implemented from the Type2Branch description.
    """

    needs_classes = False
    metric = "euclidean"

    def __init__(self, margin: float = 1.0, beta: float = 0.05, **_):
        super().__init__()
        self.margin, self.beta = float(margin), float(beta)

    def forward(self, emb, labels):
        with torch.autocast(device_type=emb.device.type, enabled=False):
            x = emb.float()
            d = pairwise_distance(x, "sqeuclidean")
            pos, neg = _masks(labels)
            valid = pos[:, :, None] & neg[:, None, :]
            t1 = F.relu(d[:, :, None] - d[:, None, :] + self.margin)            # anchor a
            t2 = F.relu(d[:, :, None] - d[None, :, :] + self.margin)  # anchor p: [a,p,n] -> d(p, n)
            t = (t1 + t2) * valid
            active = (t > 1e-12).sum()
            trip = t.sum() / active.clamp_min(1)
            classes, inv = torch.unique(labels, return_inverse=True)
            centres = torch.zeros(len(classes), x.shape[1], device=x.device).index_add_(0, inv, x)
            counts = torch.zeros(len(classes), device=x.device).index_add_(0, inv, torch.ones_like(inv, dtype=x.dtype))
            centres = centres / counts[:, None]
            r_i = (x - centres[inv]).norm(dim=1)
            r_k = torch.zeros(len(classes), device=x.device).index_add_(0, inv, r_i) / counts
            R = r_k.mean().clamp_min(1e-6)
            radius = (r_k / R - 1.0).abs().mean()
            loss = trip + self.beta * radius
        return loss, {"radius": radius.detach()}


class AngularPrototypical(nn.Module):
    """Angular prototypical loss (Chung et al., "In defence of metric learning for
    speaker recognition", Interspeech 2020).

    Every sample is classified among the users present in the batch, by cosine
    similarity (learnable scale w and bias b) to each user's prototype, i.e. the
    mean embedding of that user's samples. A sample's own prototype leaves the
    sample out. No class-weight matrix, so it learns from pairs even when every
    user has only a handful of sentences (Aalto: 15). Needs >= 2 samples per user
    in the batch.
    """

    needs_classes = False
    metric = "cosine"

    def __init__(self, init_scale: float = 10.0, init_bias: float = -5.0, shots=None,
                 memory: int = 0, memory_start: int = 3000, ap_margin: float = 0.0, **_):
        super().__init__()
        # additive cosine margin on the sample's own prototype (AM-softmax / CosFace style, applied to
        # prototypes, so no class matrix): the own-user cosine must beat every other user's by ap_margin.
        # Named ap_margin because loss.margin belongs to AAM in configs/base.yaml.
        self.ap_margin = float(ap_margin)
        self.w = nn.Parameter(torch.tensor(float(init_scale)))
        self.b = nn.Parameter(torch.tensor(float(init_bias)))
        self.shots = [int(m) for m in shots] if shots else None
        # cross-batch memory (Wang et al., "Cross-Batch Memory for Embedding Learning", CVPR 2020):
        # the last `memory` training embeddings (detached) are extra negatives, i.e. extra users'
        # 1-sample templates, so each sample meets thousands of users per step instead of ~85.
        # Filled from step `memory_start` (counted in training calls), once embeddings drift slowly.
        self.mem_size, self.mem_start = int(memory), int(memory_start)
        if self.mem_size > 0:
            self.register_buffer("mem", torch.zeros(0), persistent=False)
            self.register_buffer("mem_lab", torch.zeros(0, dtype=torch.long), persistent=False)
            self.calls = 0

    def _memory_logits(self, x, lab):
        """Cosines of every row to the memory and the mask of the row's own user's entries;
        then push x. The mask is applied to the scaled logits: -inf in the cosines would make
        the scale's gradient -inf * 0 = NaN."""
        out = None
        if self.mem.numel():
            out = (x @ self.mem.t(), lab[:, None] == self.mem_lab[None, :])
        if self.calls >= self.mem_start:
            self.mem = torch.cat([x.detach(), self.mem])[: self.mem_size] if self.mem.numel() else x.detach()[: self.mem_size]
            self.mem_lab = torch.cat([lab, self.mem_lab])[: self.mem_size] if self.mem_lab.numel() else lab[: self.mem_size]
        return out

    def _multi_shot(self, x, inv, C, labels=None):
        """Multi-shot prototypes (``shots: [1, 2, 3]``): every sample is classified against
        prototypes built from m samples per user, for each m, and the losses are averaged.
        m = 1 trains the one-enrolment-sample comparison (G = 1), larger m the multi-sample
        templates. Needs the same number K > max(m) of samples for every user. A sample's own
        prototype is the mean of the m samples after it (cyclically) in its user's group;
        other users' prototypes are the mean of their first m samples."""
        K = x.shape[0] // C
        order = torch.argsort(inv, stable=True).view(C, K)               # [C, K] row indices per user
        xs = x[order]                                                   # [C, K, D]
        mem = None
        if self.mem_size > 0 and self.training:
            self.calls += 1
            mem = self._memory_logits(xs.reshape(C * K, -1), labels[order].reshape(-1))
        losses, accs = [], []
        for m in self.shots:
            if m >= K:
                continue
            protos = F.normalize(xs[:, :m].mean(1), dim=-1)            # [C, D]
            nxt = (torch.arange(K, device=x.device)[:, None] + torch.arange(1, m + 1, device=x.device)[None]) % K
            own = F.normalize(xs[:, nxt].mean(2), dim=-1)               # [C, K, D]
            cos = xs.reshape(C * K, -1) @ protos.t()                    # [C*K, C]
            tgt = torch.arange(C, device=x.device).repeat_interleave(K)
            cos = cos.scatter(1, tgt[:, None], (xs * own).sum(-1).reshape(-1, 1) - self.ap_margin)
            logits = self.w.clamp_min(1e-6) * cos + self.b
            if mem is not None:                                         # memory: extra negative columns
                mlog = (self.w.clamp_min(1e-6) * mem[0] + self.b).masked_fill(mem[1], float("-inf"))
                logits = torch.cat([logits, mlog], 1)
            losses.append(F.cross_entropy(logits, tgt))
            accs.append((logits.argmax(1) == tgt).float().mean())
        return torch.stack(losses).mean(), torch.stack(accs).mean()

    def forward(self, emb, labels):
        with torch.autocast(device_type=emb.device.type, enabled=False):
            if self.shots:
                x = F.normalize(emb.float(), dim=1)
                classes, inv, counts = torch.unique(labels, return_inverse=True, return_counts=True)
                if bool((counts == counts[0]).all()) and int(counts[0]) > 1:
                    loss, acc = self._multi_shot(x, inv, classes.shape[0], labels)
                    return loss, {"acc": acc.detach(), "scale": self.w.detach()}
            x = F.normalize(emb.float(), dim=1)
            classes, inv, counts = torch.unique(labels, return_inverse=True, return_counts=True)
            keep = counts[inv] >= 2
            x, inv = x[keep], inv[keep]
            C = classes.shape[0]
            sums = torch.zeros(C, x.shape[1], device=x.device).index_add_(0, inv, x)
            protos = F.normalize(sums / counts[:, None].clamp_min(1), dim=1)
            cos = x @ protos.t()                                                # [B, C]
            loo = F.normalize((sums[inv] - x) / (counts[inv] - 1).clamp_min(1)[:, None], dim=1)
            cos = cos.scatter(1, inv[:, None], (x * loo).sum(1, keepdim=True) - self.ap_margin)  # leave-one-out own
            logits = self.w.clamp_min(1e-6) * cos + self.b
            loss = F.cross_entropy(logits, inv)
            acc = (logits.argmax(1) == inv).float().mean()
        return loss, {"acc": acc.detach(), "scale": self.w.detach()}


class PairLogistic(nn.Module):
    """Class-balanced logistic loss on every pair of the batch, with one learnable scale w
    and bias b shared by all users (SigLIP-style sigmoid loss, Zhai et al. 2023, here on
    1-vs-1 verification pairs):
        0.5 * mean_genuine softplus(-(w s + b)) + 0.5 * mean_impostor softplus(w s + b).
    -b / w is a global accept threshold: every genuine pair should score above it and every
    impostor pair below it, whatever the user. AP only asks each sample to be closer to its
    own user than to the other users in the batch, a per-user ranking, while global EER needs
    scores that are comparable across users (per-subject EER at G = 1 is ~40% below global).
    Unlike the smooth-EER losses, every pair gets a gradient, not only those near the
    threshold, and the weighting is the one the post-hoc calibration found best. Auxiliary
    loss: ``loss.aux: {type: pair_logistic}``."""

    needs_classes = False
    metric = "cosine"

    def __init__(self, init_scale: float = 10.0, init_bias: float = -5.0, **_):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(float(init_scale)))
        self.b = nn.Parameter(torch.tensor(float(init_bias)))

    def forward(self, emb, labels):
        with torch.autocast(device_type=emb.device.type, enabled=False):
            x = F.normalize(emb.float(), dim=1)
            iu = torch.triu_indices(x.shape[0], x.shape[0], offset=1, device=x.device)
            z = self.w.clamp_min(1e-6) * (x @ x.t())[iu[0], iu[1]] + self.b
            same = labels[iu[0]] == labels[iu[1]]
            if not bool(same.any()) or bool(same.all()):
                return x.sum() * 0.0, {}
            loss = 0.5 * (F.softplus(-z[same]).mean() + F.softplus(z[~same]).mean())
        return loss, {"pair_thr": (-self.b / self.w.clamp_min(1e-6)).detach()}


class SmoothEER(nn.Module):
    """Differentiable global EER over all pairs in the batch (idea from González et al.,
    "EERLoss", arXiv 2606.24586; written from the paper's description, not their code).

    Every genuine pair (same user) and impostor pair (different users) is scored by
    cosine similarity. The threshold t where FAR = FRR is found exactly on the batch
    (no gradient). The loss is the smooth EER at t:
        0.5 * (mean sigmoid((t - s_gen) / tau) + mean sigmoid((s_imp - t) / tau)),
    which pushes the pairs near the shared threshold to the right side of it. One
    threshold for every user calibrates scores across users, which global EER needs
    and per-user losses (like AP) do not ask for. Meant as an auxiliary loss
    (``loss.aux: {type: eer}``).
    """

    needs_classes = False
    metric = "cosine"

    def __init__(self, tau: float = 0.03, max_impostors: int = 65536, **_):
        super().__init__()
        self.tau, self.max_imp = float(tau), int(max_impostors)

    @staticmethod
    @torch.no_grad()
    def eer_threshold(gen: torch.Tensor, imp: torch.Tensor) -> torch.Tensor:
        """Threshold where FRR (genuine < t) equals FAR (impostor >= t)."""
        cand = torch.cat([gen, imp]).sort().values
        frr = torch.searchsorted(gen.sort().values, cand).float() / gen.numel()
        far = 1.0 - torch.searchsorted(imp.sort().values, cand).float() / imp.numel()
        return cand[(frr - far).abs().argmin()]

    def forward(self, emb, labels):
        with torch.autocast(device_type=emb.device.type, enabled=False):
            x = F.normalize(emb.float(), dim=1)
            s = x @ x.t()
            iu = torch.triu_indices(x.shape[0], x.shape[0], offset=1, device=x.device)
            sim = s[iu[0], iu[1]]
            same = labels[iu[0]] == labels[iu[1]]
            gen, imp = sim[same], sim[~same]
            if gen.numel() == 0 or imp.numel() == 0:
                return x.sum() * 0.0, {}
            if imp.numel() > self.max_imp:
                imp = imp[torch.randperm(imp.numel(), device=x.device)[: self.max_imp]]
            t = self.eer_threshold(gen.detach(), imp.detach())
            frr = torch.sigmoid((t - gen) / self.tau).mean()
            far = torch.sigmoid((imp - t) / self.tau).mean()
            loss = 0.5 * (frr + far)
            with torch.no_grad():
                hard = 0.5 * ((gen < t).float().mean() + (imp >= t).float().mean())
        return loss, {"batch_eer": hard}


class EERLoss(nn.Module):
    """EERLoss (González et al., arXiv 2606.24586), ported from the official code
    (github.com/BiDAlab/EERLoss, ``pytorch/eerArea_torch.py`` and
    ``tensorflow/eer-binary-area-alphabeta.py``, commit 80b72ac).

    Every genuine pair (L: same label) and impostor pair (I: different labels) of the
    batch is scored by Euclidean distance, counted once (i > j). A smooth binary search
    (tanh-smoothed FAR/FRR with sharpness K = 100, in percent, ``search_steps``
    halvings of the interval [0.5 mean(L), 1.5 mean(I)]) finds the EER distance d_EER.
    The default loss is the area-based form (their Alg. 7 with beta and alpha):

        100 * ( mean_L max(eps, (l - (1 - alpha) d_EER) / d_EER)^beta )^(1/beta)
      + 100 * ( mean_I max(eps, ((1 + alpha) d_EER - i) / d_EER)^beta )^(1/beta)

    i.e. the scaled overlap of genuine pairs beyond the threshold and impostor pairs
    inside it. ``area: false`` gives their direct EER loss (Alg. 5): the mean of the
    smooth FAR and FRR at d_EER. Gradients reach d_EER through the search, as in the
    original. Differences from the original, all forced by our setup:
    * masks come from the labels, not from a fixed sets x samples layout;
    * ``normalize: true`` (default) L2-normalises the embeddings first, so the loss
      optimises the cosine scores we evaluate (Euclidean distance on unit vectors is
      monotone in cosine); ``normalize: false`` uses the raw embeddings, as Type2Branch;
    * computed in float32 under bf16 autocast.
    Their README uses beta = 0.85, 16 search steps and batches of 40 users x 8 samples.
    """

    needs_classes = False
    metric = "cosine"

    def __init__(self, beta: float = 0.85, alpha: float = 0.0, search_steps: int = 16, sharpness: float = 100.0,
                 area: bool = True, normalize: bool = True, **_):
        super().__init__()
        self.beta, self.alpha = float(beta), float(alpha)
        self.steps, self.K = int(search_steps), float(sharpness)
        self.area, self.normalize = bool(area), bool(normalize)
        if not self.normalize:
            self.metric = "euclidean"

    def _smooth_rates(self, d, gen, imp):
        frr = 100.0 * torch.tanh(self.K * (torch.maximum(d, gen) - d)).mean()
        far = 100.0 * torch.tanh(self.K * (d - torch.minimum(d, imp))).mean()
        return frr, far

    def forward(self, emb, labels):
        with torch.autocast(device_type=emb.device.type, enabled=False):
            x = emb.float()
            if self.normalize:
                x = F.normalize(x, dim=1)
            n = x.shape[0]
            il = torch.tril_indices(n, n, offset=-1, device=x.device)
            dist = (x[il[0]] - x[il[1]]).pow(2).sum(1).clamp_min(1e-12).sqrt()
            same = labels[il[0]] == labels[il[1]]
            gen, imp = dist[same], dist[~same]
            if gen.numel() == 0 or imp.numel() == 0:
                return x.sum() * 0.0, {}
            lr = torch.stack([0.5 * gen.mean(), 1.5 * imp.mean()])
            for _ in range(self.steps):
                d = lr.mean()
                frr, far = self._smooth_rates(d, gen, imp)
                m = torch.maximum(frr, far)
                cl, cr = torch.exp(self.K * (frr - m)), torch.exp(self.K * (far - m))
                lr = torch.stack([lr[0] * (1.0 - cl) + d * cl, lr[1] * (1.0 - cr) + d * cr])
            deer = lr.mean()
            if self.area:
                eps = 1e-7
                tl = torch.clamp_min((gen - (1.0 - self.alpha) * deer) / deer, eps).pow(self.beta).mean()
                tr = torch.clamp_min(((1.0 + self.alpha) * deer - imp) / deer, eps).pow(self.beta).mean()
                loss = 100.0 * (tl.pow(1.0 / self.beta) + tr.pow(1.0 / self.beta))
            else:
                frr, far = self._smooth_rates(deer, gen, imp)
                loss = 0.5 * (frr + far)
            with torch.no_grad():
                t = deer.detach()
                hard = 0.5 * ((gen > t).float().mean() + (imp < t).float().mean())
        return loss, {"batch_eer": hard, "d_eer": deer.detach()}


class SupCon(nn.Module):
    """Supervised contrastive loss (Khosla et al., "Supervised Contrastive Learning", NeurIPS 2020,
    the L_out form). Every sample is an anchor; all other samples of its user in the batch are its
    positives, and the softmax runs over every other sample in the batch, under one temperature:
        -1/|P(i)| sum_{p in P(i)} log( exp(s_ip / t) / sum_{a != i} exp(s_ia / t) ),  s = cosine.
    With many single-sentence samples per user (BehavLabs' KVC note: "a supervised contrastive loss
    that sees many sessions per person in each batch") every term is a 1-vs-1 session comparison on
    one shared scale, which is what single-pair global EER scores. The temperature is learnable
    (log-parametrised, as CLIP) unless ``learn_temperature: false``."""

    needs_classes = False
    metric = "cosine"

    def __init__(self, temperature: float = 0.1, learn_temperature: bool = True, **_):
        super().__init__()
        t = torch.tensor(math.log(1.0 / float(temperature)))
        if learn_temperature:
            self.log_scale = nn.Parameter(t)
        else:
            self.register_buffer("log_scale", t)

    def forward(self, emb, labels):
        with torch.autocast(device_type=emb.device.type, enabled=False):
            x = F.normalize(emb.float(), dim=1)
            scale = self.log_scale.clamp(max=math.log(100.0)).exp()
            n = x.shape[0]
            eye = torch.eye(n, dtype=torch.bool, device=x.device)
            logits = (scale * (x @ x.t())).masked_fill(eye, float("-inf"))
            pos = (labels[:, None] == labels[None, :]) & ~eye
            has = pos.any(1)
            if not bool(has.any()):
                return x.sum() * 0.0, {}
            log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
            loss = -(log_prob.masked_fill(~pos, 0.0).sum(1) / pos.sum(1).clamp_min(1))[has].mean()
            with torch.no_grad():
                nn_same = pos.gather(1, logits.argmax(1, keepdim=True)).squeeze(1)
        return loss, {"acc": nn_same[has].float().mean(), "scale": scale.detach()}


LOSSES = {
    "supcon": SupCon,
    "eerloss": EERLoss,
    "eer": SmoothEER,
    "pair_logistic": PairLogistic,
    "ap": AngularPrototypical,
    "aam": AAMSoftmax,
    "triplet_hard": BatchHardTriplet,
    "triplet_all": BatchAllTriplet,
    "set_margin": SetMarginLoss,
}


def build_loss(cfg: dict, emb_dim: int, n_classes: int) -> nn.Module:
    cfg = dict(cfg)
    kind = cfg.pop("type")
    for k in ("aux", "aux_weight", "domain_adv_weight", "margin_warmup_steps"):
        cfg.pop(k, None)
    cls = LOSSES[kind]
    if cls.needs_classes:
        return cls(emb_dim=emb_dim, n_classes=n_classes, **cfg)
    return cls(**cfg)


def forgery_hard_negative(emb: torch.Tensor, labels: torch.Tensor, forged: torch.Tensor, margin: float = 0.05):
    """Treat each forgery as an impostor that must look no more like its victim than the
    most similar stranger in the batch: hinge on
        cos(forgery, proto_victim) - max_{other users' genuine x} cos(x, proto_victim) + margin.
    The victim prototype and the stranger level are detached, so only forgeries move.
    (A first version compared against the victim's own genuine similarity instead; that
    target sits far above the accept threshold, so the hinge was inactive from step 300.)"""
    x = F.normalize(emb.float(), dim=1)
    g = ~forged
    classes, inv = torch.unique(labels[g], return_inverse=True)
    C = classes.numel()
    with torch.no_grad():
        protos = F.normalize(torch.zeros(C, x.shape[1], device=x.device).index_add_(0, inv, x[g]), dim=1)
        sim = protos @ x[g].t()                                        # [C, genuine rows]
        sim = sim.masked_fill(inv[None, :] == torch.arange(C, device=x.device)[:, None], float("-inf"))
        stranger = sim.max(1).values                                   # hardest zero-effort impostor per user
    fl = labels[forged]
    idx = torch.searchsorted(classes, fl).clamp(max=C - 1)
    ok = (classes[idx] == fl) & torch.isfinite(stranger[idx])
    if not ok.any():
        return x.sum() * 0.0
    s_f = (x[forged][ok] * protos[idx[ok]]).sum(1)
    return F.relu(s_f - stranger[idx[ok]] + margin).mean()
