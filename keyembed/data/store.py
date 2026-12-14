"""On-disk keystroke store: compact, memory-mapped, one directory per dataset.

Layout of ``data/processed/<name>/``::

    keycode.bin       uint8   [n_events]   normalised key ids (see keyboard.py)
    press.bin         float32 [n_events]   press time, ms since session start
    release.bin       float32 [n_events]   release time, ms since session start
    offsets.npy       int64   [n_sessions+1]  event range of each session
    user_offsets.npy  int64   [n_users+1]     session range of each user
    users.json        original user ids
    user_meta.jsonl   optional per-user metadata (demographics, keyboard ...)
    meta.json         dataset name, device, counts

Sessions of a user are contiguous and in chronological order; events inside
a session are sorted by press time. A "session" is one typed sentence for
Aalto/KVC-style data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np


class StoreWriter:
    def __init__(self, path: str | Path, name: str, device: str = "desktop", extra_meta: dict | None = None):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.name, self.device = name, device
        self.extra_meta = extra_meta or {}
        self._fk = open(self.path / "keycode.bin", "wb")
        self._fp = open(self.path / "press.bin", "wb")
        self._fr = open(self.path / "release.bin", "wb")
        self.offsets: list[int] = [0]
        self.user_offsets: list[int] = [0]
        self.users: list[str] = []
        self.user_meta: list[dict] = []
        self.n_events = 0

    def add_user(
        self,
        user_id: str,
        sessions: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]],
        meta: dict | None = None,
    ) -> bool:
        """Append one user. ``sessions`` are (key_ids, press_ms, release_ms) in time order."""
        added = 0
        for kc, pr, rl in sessions:
            kc = np.asarray(kc)
            if kc.size == 0:
                continue
            pr = np.asarray(pr, dtype=np.float64)
            rl = np.asarray(rl, dtype=np.float64)
            t0 = pr.min()
            self._fk.write(np.clip(kc, 0, 255).astype(np.uint8).tobytes())
            self._fp.write((pr - t0).astype(np.float32).tobytes())
            self._fr.write((rl - t0).astype(np.float32).tobytes())
            self.n_events += kc.size
            self.offsets.append(self.n_events)
            added += 1
        if added == 0:
            return False
        self.users.append(str(user_id))
        self.user_meta.append(meta or {})
        self.user_offsets.append(len(self.offsets) - 1)
        return True

    def close(self) -> dict:
        for f in (self._fk, self._fp, self._fr):
            f.close()
        np.save(self.path / "offsets.npy", np.asarray(self.offsets, dtype=np.int64))
        np.save(self.path / "user_offsets.npy", np.asarray(self.user_offsets, dtype=np.int64))
        with open(self.path / "users.json", "w", encoding="utf-8") as f:
            json.dump(self.users, f)
        with open(self.path / "user_meta.jsonl", "w", encoding="utf-8") as f:
            for m in self.user_meta:
                f.write(json.dumps(m) + "\n")
        meta = {
            "name": self.name,
            "device": self.device,
            "n_users": len(self.users),
            "n_sessions": len(self.offsets) - 1,
            "n_events": self.n_events,
            **self.extra_meta,
        }
        with open(self.path / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return meta


class SessionStore:
    """Read-only view of a store. Memory maps open lazily so the object pickles
    cheaply into DataLoader worker processes (Windows uses spawn)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not (self.path / "meta.json").exists():
            raise FileNotFoundError(f"no keystroke store at {self.path} (run a scripts/prepare_*.py first)")
        with open(self.path / "meta.json", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.offsets = np.load(self.path / "offsets.npy")
        self.user_offsets = np.load(self.path / "user_offsets.npy")
        self._mm: tuple[np.memmap, np.memmap, np.memmap] | None = None
        self._users: list[str] | None = None
        self._user_meta: list[dict] | None = None

    # -- pickling: never ship the memmaps --------------------------------
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_mm"] = None
        state["_users"] = None
        state["_user_meta"] = None
        return state

    @property
    def name(self) -> str:
        return self.meta["name"]

    @property
    def n_users(self) -> int:
        return len(self.user_offsets) - 1

    @property
    def n_sessions(self) -> int:
        return len(self.offsets) - 1

    @property
    def users(self) -> list[str]:
        if self._users is None:
            with open(self.path / "users.json", encoding="utf-8") as f:
                self._users = json.load(f)
        return self._users

    @property
    def user_meta(self) -> list[dict]:
        if self._user_meta is None:
            p = self.path / "user_meta.jsonl"
            if p.exists():
                with open(p, encoding="utf-8") as f:
                    self._user_meta = [json.loads(line) for line in f]
            else:
                self._user_meta = [{} for _ in range(self.n_users)]
        return self._user_meta

    def sessions_per_user(self) -> np.ndarray:
        return np.diff(self.user_offsets)

    def user_sessions(self, u: int) -> np.ndarray:
        return np.arange(self.user_offsets[u], self.user_offsets[u + 1])

    def _maps(self):
        if self._mm is None:
            n = int(self.offsets[-1])
            self._mm = (
                np.memmap(self.path / "keycode.bin", dtype=np.uint8, mode="r", shape=(n,)),
                np.memmap(self.path / "press.bin", dtype=np.float32, mode="r", shape=(n,)),
                np.memmap(self.path / "release.bin", dtype=np.float32, mode="r", shape=(n,)),
            )
        return self._mm

    def session(self, s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(key_ids int64, press float64 ms, release float64 ms) of session ``s``."""
        a, b = int(self.offsets[s]), int(self.offsets[s + 1])
        kc, pr, rl = self._maps()
        return (
            np.asarray(kc[a:b], dtype=np.int64),
            np.asarray(pr[a:b], dtype=np.float64),
            np.asarray(rl[a:b], dtype=np.float64),
        )
