"""Corpus (several stores + user-disjoint splits), batch samplers and datasets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..utils import resolve
from .augment import AugmentConfig, augment_segment
from .features import N_CONT, TimingPrior, concat_segments, featurize
from .forgery import ForgeryConfig, TimingProfile, forge
from .keyboard import MASK_ID
from .store import SessionStore


@dataclass
class UserRef:
    store: int
    user: int


class Corpus:
    """Several keystroke stores with deterministic, user-disjoint splits.

    Store config keys:
      path    processed store directory
      domain  integer domain id (dataset / device) - used by the adversarial head
      role    'train' (split into train/val/test) or 'heldout' (all users -> test,
              for cross-dataset generalisation)
      test_users / val_users  per-store override of the split sizes (int or fraction)
    """

    def __init__(self, store_cfgs: list[dict], split_cfg: dict | None = None, min_train_sessions: int = 2):
        split_cfg = split_cfg or {}
        self.stores: list[SessionStore] = []
        self.domains: list[int] = []
        self.names: list[str] = []
        splits: dict[str, list[tuple[int, int]]] = {"train": [], "val": [], "test": []}
        seed = int(split_cfg.get("seed", 1234))
        for si, sc in enumerate(store_cfgs):
            store = SessionStore(resolve(sc["path"]))
            self.stores.append(store)
            self.domains.append(int(sc.get("domain", si)))
            self.names.append(sc.get("name", store.name))
            n = store.n_users
            perm = np.random.default_rng(seed + si).permutation(n)
            if sc.get("role", "train") == "heldout":
                splits["test"] += [(si, int(u)) for u in perm]
                continue
            n_test = _count(sc.get("test_users", split_cfg.get("test_users", 0.1)), n)
            n_val = _count(sc.get("val_users", split_cfg.get("val_users", 0.05)), n)
            if n_test + n_val >= n:
                raise ValueError(f"store {store.name}: test+val ({n_test}+{n_val}) >= users ({n})")
            spu = store.sessions_per_user()
            splits["test"] += [(si, int(u)) for u in perm[:n_test]]
            splits["val"] += [(si, int(u)) for u in perm[n_test:n_test + n_val]]
            splits["train"] += [(si, int(u)) for u in perm[n_test + n_val:] if spu[u] >= min_train_sessions]
        # exclude_train: hold the LAST n training users out of training (split "heldout_train") without
        # moving anyone else: validation users and every other training user keep their split and label
        # order. Used to fine-tune a model while keeping decoys it was not fine-tuned on.
        n_ex = int(split_cfg.get("exclude_train", 0))
        splits["heldout_train"] = splits["train"][len(splits["train"]) - n_ex:] if n_ex > 0 else []
        if n_ex > 0:
            splits["train"] = splits["train"][:len(splits["train"]) - n_ex]
        self.splits = {k: np.asarray(v, dtype=np.int64).reshape(-1, 2) for k, v in splits.items()}

    @property
    def n_train(self) -> int:
        return len(self.splits["train"])

    @property
    def n_domains(self) -> int:
        return max(self.domains) + 1 if self.domains else 1

    def user_sessions(self, si: int, u: int) -> np.ndarray:
        return self.stores[si].user_sessions(u)

    def iter_train_sessions(self, max_sessions: int, seed: int = 0):
        """Random sessions of training users (for fitting the TimingPrior)."""
        rng = np.random.default_rng(seed)
        users = self.splits["train"]
        if len(users) == 0:
            return
        picks = rng.integers(0, len(users), size=max_sessions)
        for idx in picks:
            si, u = users[idx]
            sess = self.user_sessions(si, u)
            yield self.stores[si].session(int(rng.choice(sess)))

    def summary(self) -> dict:
        return {
            "stores": self.names,
            "train_users": int(len(self.splits["train"])),
            "val_users": int(len(self.splits["val"])),
            "test_users": int(len(self.splits["test"])),
        }


def _count(spec, n: int) -> int:
    if isinstance(spec, float) and spec < 1.0:
        return int(round(spec * n))
    return min(int(spec), n)


# ----------------------------------------------------------------------------
# samplers
# ----------------------------------------------------------------------------


class PKBatchSampler(Sampler):
    """Yields batches of P users x K samples; each sample = S sentences of a user.

    The K samples of a user use disjoint sentences when the user has enough.
    With ``hard_frac > 0`` and a neighbour table, that fraction of each batch is
    a seed user plus its nearest neighbours (hard-negative curriculum).
    Items are tuples (label, store, user, sessions, seed, forge) consumed by
    TrainDataset. ``forge_per_batch`` users get a forged twin of their first sample
    (a fixed count, so batch shapes stay static for torch.compile).
    """

    def __init__(
        self,
        corpus: Corpus,
        users_per_batch: int,
        samples_per_user: int,
        sentences: tuple[int, int],
        steps_per_epoch: int,
        seed: int = 0,
        hard_frac: float = 0.0,
        forge_per_batch: int = 0,
    ):
        self.corpus = corpus
        self.forge_per_batch = int(forge_per_batch)
        self.P, self.K = int(users_per_batch), int(samples_per_user)
        self.s_lo, self.s_hi = int(sentences[0]), int(sentences[1])
        self.steps = int(steps_per_epoch)
        self.seed = int(seed)
        self.hard_frac = float(hard_frac)
        self.neighbors: np.ndarray | None = None
        self.epoch = 0
        self.n_users = corpus.n_train
        if self.n_users < self.P:
            raise ValueError(f"users_per_batch={self.P} > number of training users {self.n_users}")
        tr = corpus.splits["train"]
        self._sessions = [corpus.user_sessions(int(si), int(u)) for si, u in tr]

    def set_neighbors(self, neighbors: np.ndarray | None) -> None:
        self.neighbors = neighbors

    def __len__(self) -> int:
        return self.steps

    def _pick_users(self, rng: np.random.Generator) -> np.ndarray:
        n_hard = int(self.P * self.hard_frac) if self.neighbors is not None else 0
        chosen: list[int] = []
        seen: set[int] = set()
        if n_hard > 0:
            m = self.neighbors.shape[1]
            group = min(m + 1, max(2, n_hard))
            while len(chosen) < n_hard:
                seed_user = int(rng.integers(self.n_users))
                cand = [seed_user] + [int(v) for v in self.neighbors[seed_user, : group - 1]]
                for c in cand:
                    if c not in seen and len(chosen) < n_hard:
                        seen.add(c)
                        chosen.append(c)
        while len(chosen) < self.P:
            c = int(rng.integers(self.n_users))
            if c not in seen:
                seen.add(c)
                chosen.append(c)
        return np.asarray(chosen)

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        self.epoch += 1
        tr = self.corpus.splits["train"]
        for _ in range(self.steps):
            batch = []
            for j, label in enumerate(self._pick_users(rng)):
                sess = self._sessions[label]
                si, u = tr[label]
                order = rng.permutation(sess)
                pos = 0
                for _k in range(self.K):
                    S = int(rng.integers(self.s_lo, self.s_hi + 1))
                    if pos + S <= len(order):
                        chosen = order[pos:pos + S]
                        pos += S
                    else:  # not enough distinct sentences: sample with replacement
                        chosen = rng.choice(sess, size=S, replace=True)
                    chosen = np.sort(chosen)  # keep chronological order inside a sample
                    forge = int(_k == 0 and j < self.forge_per_batch)
                    batch.append((int(label), int(si), int(u), tuple(int(s) for s in chosen),
                                  int(rng.integers(2**31)), forge))
            yield batch


# ----------------------------------------------------------------------------
# datasets
# ----------------------------------------------------------------------------


class TrainDataset(Dataset):
    def __init__(
        self,
        corpus: Corpus,
        prior: TimingPrior | None,
        crop: tuple[int, int],
        max_len: int,
        augment: AugmentConfig,
        forgery: ForgeryConfig | None = None,
    ):
        self.corpus = corpus
        self.prior = prior
        self.crop_lo, self.crop_hi = int(crop[0]), int(crop[1])
        self.max_len = int(max_len)
        self.aug = augment
        self.forgery = forgery or ForgeryConfig()

    def __len__(self) -> int:  # only used by DataLoader for bookkeeping
        return 1 << 30

    def __getitem__(self, item):
        label, si, u, sessions, seed = item[:5]
        forge_it = len(item) > 5 and bool(item[5]) and self.forgery.enabled
        rng = np.random.default_rng(seed)
        store = self.corpus.stores[si]
        raw = [store.session(s) for s in sessions]
        segs = [augment_segment(*x, rng, self.aug) for x in raw]
        keys, press, release, seg_id = concat_segments(segs)
        n = keys.shape[0]
        L = min(int(rng.integers(self.crop_lo, self.crop_hi + 1)), self.max_len)
        a = int(rng.integers(0, n - L + 1)) if n > L else 0
        out = self._finish(keys, press, release, seg_id, L, a, rng)
        out.update({"label": label, "domain": self.corpus.domains[si]})
        if forge_it:
            # same keys, same crop, same augmentations; only the timing is synthetic
            profile = self._attacker_profile(si, u, sessions, rng)
            synth = str(rng.choice(list(self.forgery.synths)))
            fsegs = []
            for k, _, _ in raw:
                fp, fr = forge(k, profile, synth, rng)
                fsegs.append(augment_segment(k, fp, fr, rng, self.aug))
            fk, fp, fr, fs = concat_segments(fsegs)
            fa = min(a, max(fk.shape[0] - L, 0))
            out["forged"] = self._finish(fk, fp, fr, fs, L, fa, rng)
        return out

    def _finish(self, keys, press, release, seg_id, L, a, rng):
        if keys.shape[0] > L:
            keys, press, release, seg_id = keys[a:a + L], press[a:a + L], release[a:a + L], seg_id[a:a + L]
        cont = featurize(keys, press, release, seg_id, self.prior)
        if self.aug.enabled and self.aug.key_dropout > 0:
            keys = keys.copy()
            keys[rng.random(keys.shape[0]) < self.aug.key_dropout] = MASK_ID
        return {"keys": keys, "cont": cont}

    def _attacker_profile(self, si, u, sessions, rng) -> TimingProfile:
        levels = list(self.forgery.knowledge.keys())
        w = np.asarray([self.forgery.knowledge[k] for k in levels], dtype=np.float64)
        level = levels[int(rng.choice(len(levels), p=w / w.sum()))]
        if level == "between":   # population-level attacker: someone else's typing
            tr = self.corpus.splits["train"]
            si2, u2 = (int(x) for x in tr[int(rng.integers(len(tr)))])
            if (si2, u2) == (si, u):
                si2, u2 = (int(x) for x in tr[int(rng.integers(len(tr)))])
            st = self.corpus.stores[si2]
            prof = [st.session(int(s)) for s in st.user_sessions(u2)]
        else:                    # the victim's other sentences (never the target ones)
            st = self.corpus.stores[si]
            prof = [st.session(int(s)) for s in st.user_sessions(u) if int(s) not in sessions]
            if level != "all":
                prof = TimingProfile.truncate(prof, int(level), rng)
        return TimingProfile(prof)


class EvalDataset(Dataset):
    """Deterministic samples: items are (store, user, sessions).

    ``quantize_ms`` floors all timestamps to a timer resolution (e.g. 16.67 ms) to
    measure robustness to coarse browser clocks.
    """

    def __init__(self, corpus: Corpus, items: list[tuple[int, int, tuple[int, ...]]], prior: TimingPrior | None,
                 max_len: int, quantize_ms: float | None = None):
        self.corpus = corpus
        self.items = items
        self.prior = prior
        self.max_len = int(max_len)
        self.quantize_ms = quantize_ms

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        si, u, sessions = self.items[i]
        store = self.corpus.stores[si]
        segs = [store.session(s) for s in sessions]
        q = getattr(self, "quantize_ms", None)
        if q:
            segs = [quantize_segment(k, p, r, float(q)) for k, p, r in segs]
        return make_sample(segs, self.prior, self.max_len, domain=self.corpus.domains[si])


def quantize_segment(keys, press, release, q: float):
    """Floor timestamps to a timer of resolution q ms (deterministic phase per sentence)."""
    off = (keys.size * 7.919) % q  # deterministic, varies between sentences (times start at 0)
    p = np.floor((press + off) / q) * q
    r = np.maximum(np.floor((release + off) / q) * q, p)
    order = np.argsort(p, kind="stable")
    return keys[order], p[order], r[order]


def make_sample(segments, prior: TimingPrior | None, max_len: int, domain: int = 0) -> dict:
    """Featurise raw segments (list of (key_ids, press_ms, release_ms)) without augmentation."""
    keys, press, release, seg_id = concat_segments(segments)
    if keys.shape[0] > max_len:
        keys, press, release, seg_id = keys[:max_len], press[:max_len], release[:max_len], seg_id[:max_len]
    cont = featurize(keys, press, release, seg_id, prior)
    return {"keys": keys, "cont": cont, "label": -1, "domain": domain}


def collate(batch: list[dict], pad_multiple: int = 1) -> dict[str, torch.Tensor]:
    """Pad to the longest sample (rounded up to ``pad_multiple`` to bound torch.compile shapes).
    Forged twins (TrainDataset with forgery enabled) are appended after the genuine rows,
    labelled with their victim, and flagged in ``is_forged``."""
    forged = [dict(b["forged"], label=b["label"], domain=b["domain"]) for b in batch if "forged" in b]
    n_gen = len(batch)
    batch = list(batch) + forged
    B = len(batch)
    L = max(1, max(b["keys"].shape[0] for b in batch))
    L = -(-L // pad_multiple) * pad_multiple
    keys = torch.zeros(B, L, dtype=torch.long)
    cont = torch.zeros(B, L, N_CONT, dtype=torch.float32)
    mask = torch.zeros(B, L, dtype=torch.bool)
    for i, b in enumerate(batch):
        n = b["keys"].shape[0]
        keys[i, :n] = torch.from_numpy(np.asarray(b["keys"], dtype=np.int64))
        cont[i, :n] = torch.from_numpy(b["cont"])
        mask[i, :n] = True
    mask[:, 0] = True  # an empty sample still gets one (zero) token, so attention/pooling stay finite
    return {
        "keys": keys,
        "cont": cont,
        "mask": mask,
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.long),
        "domain": torch.tensor([b["domain"] for b in batch], dtype=torch.long),
        "is_forged": torch.arange(B) >= n_gen,
    }
