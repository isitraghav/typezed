import numpy as np

from keyembed.data.features import CONT_COLS, FEATURE_SCALE, N_CONT, TimingPrior, concat_segments, featurize, slog
from keyembed.data.keyboard import MASK_ID, VOCAB_SIZE, detect_scheme, layout_table, normalize_keycodes
from keyembed.data.store import SessionStore, StoreWriter


def _seg(keys, press, hold):
    press = np.asarray(press, float)
    return np.asarray(keys), press, press + np.asarray(hold, float)


def test_intervals_and_flags():
    # H(72) then I(73) with rollover: I pressed before H released
    keys, press, release = _seg([72, 73], [0.0, 50.0], [80.0, 60.0])
    cont = featurize(keys, press, release, np.zeros(2, dtype=np.int64), prior=None)
    assert cont.shape == (2, N_CONT)
    c = dict(zip(CONT_COLS, cont[1]))
    assert np.isclose(c["ht"], slog(np.array(60.0)) * FEATURE_SCALE)
    assert np.isclose(c["pp"], slog(np.array(50.0)) * FEATURE_SCALE)
    assert c["rp"] < 0 and c["rollover"] == 1.0          # press_1 - release_0 = -30 ms
    first = dict(zip(CONT_COLS, cont[0]))
    assert first["seg_start"] == 1.0 and first["pp"] == 0.0 and first["rp"] == 0.0


def test_segment_boundaries_reset_latencies():
    a = _seg([65, 66], [0, 100], [50, 50])
    b = _seg([67, 68], [0, 120], [50, 50])
    keys, press, release, seg = concat_segments([a, b])
    cont = featurize(keys, press, release, seg, None)
    assert cont[2, CONT_COLS.index("seg_start")] == 1.0
    assert cont[2, CONT_COLS.index("pp")] == 0.0          # no latency across sentences


def test_modifier_down():
    # Shift held over 'A'
    keys = np.array([16, 65])
    press = np.array([0.0, 40.0])
    release = np.array([150.0, 120.0])
    cont = featurize(keys, press, release, np.zeros(2, dtype=np.int64), None)
    assert cont[1, CONT_COLS.index("mod_down")] == 1.0
    assert cont[0, CONT_COLS.index("mod_down")] == 0.0


def test_prior_residuals_are_centred():
    rng = np.random.default_rng(0)
    sessions = []
    for _ in range(200):
        keys = rng.integers(65, 91, size=30)
        press = np.cumsum(rng.uniform(80, 200, size=30))
        sessions.append((keys, press, press + rng.uniform(60, 120, size=30)))
    prior = TimingPrior.fit(sessions, k=5.0)
    r = [featurize(k, p, rl, np.zeros(len(k), dtype=np.int64), prior)[:, CONT_COLS.index("r_ht")] for k, p, rl in sessions]
    assert abs(float(np.mean(np.concatenate(r)))) < 0.05


def test_keyboard_maps():
    assert detect_scheme(np.array([104, 101, 108, 108, 111])) == "ascii"   # "hello" as chars
    assert detect_scheme(np.array([72, 69, 76, 76, 79])) == "js"
    ids = normalize_keycodes(np.array([104, 44, 33]), "ascii")              # h , !
    assert list(ids) == [72, 188, 49]
    assert list(normalize_keycodes(np.array([173, 0, 300]), "js")) == [189, 255, 255]
    tab = layout_table()
    assert tab.shape == (VOCAB_SIZE, 4)
    assert tab[65, 3] == 1.0 and tab[65, 2] == -1.0     # A: left hand
    assert tab[74, 2] == 1.0                            # J: right hand
    assert tab[MASK_ID].sum() == 0.0


def test_quantize_segment():
    from keyembed.data.dataset import quantize_segment

    k, p, r = _seg([65, 66, 67], [0.0, 23.0, 41.0], [9.0, 30.0, 30.0])
    k2, p2, r2 = quantize_segment(k, p, r, 16.67)
    off = (3 * 7.919) % 16.67
    assert np.allclose((p2 / 16.67), np.round(p2 / 16.67))                 # on the timer grid
    assert np.all(r2 >= p2) and np.allclose(p2, np.floor((p + off) / 16.67) * 16.67)


def test_store_roundtrip(tmp_path):
    w = StoreWriter(tmp_path / "s", name="t")
    s1 = _seg([65, 66, 67], [1000.0, 1100.0, 1250.0], [80, 90, 70])
    s2 = _seg([68, 69], [5000.0, 5200.0], [60, 60])
    w.add_user("u1", [s1, s2])
    w.add_user("u2", [s2])
    meta = w.close()
    assert meta["n_users"] == 2 and meta["n_sessions"] == 3
    st = SessionStore(tmp_path / "s")
    k, p, r = st.session(0)
    assert list(k) == [65, 66, 67] and p[0] == 0.0 and np.isclose(r[1] - p[1], 90.0)
    assert list(st.user_sessions(1)) == [2]
    import pickle
    st2 = pickle.loads(pickle.dumps(st))
    assert list(st2.session(1)[0]) == [68, 69]
