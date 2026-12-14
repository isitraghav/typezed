"""Tiny end-to-end run on synthetic typists: data -> train -> verify -> identify -> infer."""

import numpy as np

from keyembed.data.store import SessionStore
from keyembed.infer import TypingEncoder
from keyembed.train import train


def test_end_to_end(synthetic_store, tmp_path):
    cfg = {
        "name": "pytest_run",
        "run_dir": str(tmp_path / "run"),
        "seed": 0,
        "device": "cpu",
        "log_every": 1000,
        "data": {
            "stores": [{"path": str(synthetic_store)}],
            "split": {"test_users": 20, "val_users": 10, "seed": 1},
            "sentences_per_sample": [1, 2],
            "crop": [24, 96],
            "max_len": 128,
            "steps_per_epoch": 40,
            "num_workers": 0,
            "batch": {"users_per_batch": 16, "samples_per_user": 2},
            "prior": {"fit_sessions": 300},
        },
        "model": {"type": "conformer_lite", "d_model": 48, "n_layers": 2, "n_heads": 4, "emb_dim": 32},
        "loss": {"type": "aam", "margin": 0.2, "scale": 30.0, "subcenters": 1, "margin_warmup_steps": 20},
        "curriculum": {"hard_frac": 0.5, "neighbors": 4, "start_step": 40},
        "optim": {"lr": 3e-3, "warmup_steps": 10, "total_steps": 80},
        "eval": {"val": {"name": "kvc_like", "rank1_gallery": ["all"]},
                 "test": [{"name": "kvc_like", "rank1_gallery": ["all"]},
                          {"name": "three_sentence", "rank1_gallery": ["all"]}]},
    }
    res = train(cfg)
    kvc, three = res["test"]
    assert kvc["n_users"] == 20 and 0.0 <= kvc["eer"] < 0.45      # clearly better than chance
    assert three["rank1@all"] > 1.0 / 20
    run = tmp_path / "run"
    assert (run / "best.pt").exists() and (run / "prior.npz").exists() and (run / "results.json").exists()

    enc = TypingEncoder.from_run(run, device="cpu")
    st = SessionStore(synthetic_store)
    sample = [st.session(int(s)) for s in st.user_sessions(0)[:2]]
    e = enc.embed([sample, sample])
    assert e.shape == (2, 32)
    assert np.allclose(np.linalg.norm(e, axis=1), 1.0, atol=1e-4)
    assert enc.similarity(e[0], e[1])[0, 0] > 0.999


def test_resume_continues_from_checkpoint(synthetic_store, tmp_path):
    """resume_from: weights, step, LR schedule and sampler epoch continue; best.pt is not overwritten by worse."""
    import json

    cfg = {
        "name": "pytest_resume", "run_dir": str(tmp_path / "run"), "seed": 0, "device": "cpu", "log_every": 1000,
        "data": {"stores": [{"path": str(synthetic_store)}], "split": {"test_users": 20, "val_users": 10, "seed": 1},
                 "sentences_per_sample": [1, 1], "crop": [24, 64], "max_len": 64, "steps_per_epoch": 20,
                 "num_workers": 0, "batch": {"users_per_batch": 8, "samples_per_user": 2}, "prior": False},
        "model": {"type": "conformer_lite", "d_model": 32, "n_layers": 1, "n_heads": 4, "emb_dim": 16},
        "loss": {"type": "triplet_all", "margin": 0.5, "distance": "cosine"},
        "optim": {"lr": 1e-3, "schedule": "step", "step_size": 20, "gamma": 0.1, "total_steps": 20},
        "eval": {"val": {"name": "kvc_like"}, "test": []},
    }
    first = train(cfg)
    assert first["steps"] == 20
    run = tmp_path / "run"
    cfg2 = {**cfg, "resume_from": str(run / "last.pt"), "optim": {**cfg["optim"], "total_steps": 40}}
    second = train(cfg2)
    assert second["steps"] == 40
    recs = [json.loads(line) for line in open(run / "log.jsonl", encoding="utf-8")]
    res = [r for r in recs if r.get("event") == "resume"]
    assert len(res) == 1 and res[0]["step"] == 20 and res[0]["epoch"] == 1
    vals = [r["step"] for r in recs if r.get("event") == "val"]
    assert vals == [20, 40]                       # one epoch before, one after the resume
    assert second["best"]["val_eer"] <= first["best"]["val_eer"]


def test_kvc_loader_reads_arrays_and_refuses_code(tmp_path):
    """KVC files are pickles; the loader must read numpy dicts and refuse anything executable."""
    import pickle

    import pytest

    from keyembed.data.sources.kvc import load_pickled_dict

    good = {"s1": np.array([[1, 2, 65]], dtype=np.int64), "s2": np.zeros((3, 3))}
    np.save(tmp_path / "good.npy", np.array(good, dtype=object), allow_pickle=True)
    back = load_pickled_dict(tmp_path / "good.npy")
    assert set(back) == {"s1", "s2"} and back["s1"].tolist() == [[1, 2, 65]]

    class Evil:
        def __reduce__(self):
            import os
            return (os.system, ("echo pwned",))

    arr = np.empty((), dtype=object)
    arr[()] = {"x": Evil()}
    with open(tmp_path / "evil.npy", "wb") as f:
        np.lib.format.write_array_header_1_0(f, {"descr": "|O", "fortran_order": False, "shape": ()})
        pickle.dump(arr, f, protocol=4)
    with pytest.raises(pickle.UnpicklingError):
        load_pickled_dict(tmp_path / "evil.npy")
