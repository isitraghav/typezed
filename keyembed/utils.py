"""Project-wide helpers: paths, temp-dir policy, seeding, logging."""

from __future__ import annotations

import json
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TMP_DIR = ROOT / "tmp"


def setup_tmp() -> Path:
    """Route every temporary file (Python, PyTorch, child processes) into <project>/tmp."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    for key in ("TMP", "TEMP", "TMPDIR"):
        os.environ[key] = str(TMP_DIR)
    os.environ.setdefault("TORCH_HOME", str(TMP_DIR / "torch"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(TMP_DIR / "inductor"))
    os.environ.setdefault("TRITON_HOME", str(TMP_DIR / "triton"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(TMP_DIR / "triton" / "cache"))
    tempfile.tempdir = str(TMP_DIR)
    return TMP_DIR


def resolve(path: str | os.PathLike) -> Path:
    """Resolve a path relative to the project root (absolute paths pass through)."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


class JsonlLogger:
    """Prints a compact line and appends the full record to a .jsonl file."""

    def __init__(self, path: Path | None):
        self.path = path
        self.t0 = time.time()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict[str, Any], echo: bool = True) -> None:
        record = {"time_s": round(time.time() - self.t0, 1), **record}
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=_json_default) + "\n")
        if echo:
            parts = []
            for k, v in record.items():
                if isinstance(v, float):
                    parts.append(f"{k}={v:.4g}")
                elif isinstance(v, (int, str)):
                    parts.append(f"{k}={v}")
            print(" ".join(parts), flush=True)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def dump_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)
