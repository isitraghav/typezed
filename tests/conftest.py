import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from keyembed.utils import setup_tmp  # noqa: E402

setup_tmp()


@pytest.fixture(scope="session")
def synthetic_store(tmp_path_factory):
    from keyembed.data.sources.synthetic import generate
    from keyembed.data.store import StoreWriter

    path = tmp_path_factory.mktemp("store") / "syn"
    w = StoreWriter(path, name="syn_test")
    for uid, sessions in generate(80, 15, seed=3):
        w.add_user(uid, sessions)
    w.close()
    return path
