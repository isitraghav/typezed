"""Imported first by every script: puts the project on sys.path and routes temp files to ./tmp."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from keyembed.utils import setup_tmp  # noqa: E402

setup_tmp()

# Sharing the GPU with a training run (6 GB laptop GPU): KEYEMBED_VRAM_FRACTION=0.2 caps this process's
# PyTorch memory, so it fails fast instead of spilling into system RAM (which slows both processes ~8x),
# and KEYEMBED_TOKEN_BUDGET bounds the keys per embedding batch (keyembed/eval/protocol.py).
import os  # noqa: E402

if os.environ.get("KEYEMBED_VRAM_FRACTION"):
    import torch  # noqa: E402

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(os.environ["KEYEMBED_VRAM_FRACTION"]), 0)
