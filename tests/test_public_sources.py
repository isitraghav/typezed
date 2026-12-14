import numpy as np

from keyembed.data.keyboard import UNK_ID
from keyembed.data.sources.public import (keyname_to_js, read_cmu_laser, read_keyrecs,
                                          window_recordings)


def test_keyname_mapping():
    assert keyname_to_js("e") == 69 and keyname_to_js("E") == 69
    assert keyname_to_js("Shift.t") == 84            # CMU: t typed with Shift held
    assert keyname_to_js("Caps_Lock.space") == 32
    assert keyname_to_js("space") == keyname_to_js("Space") == 32
    assert keyname_to_js("BackSpace") == keyname_to_js("Backspace") == 8
    assert keyname_to_js("Delete") == 46 and keyname_to_js("Delete", delete_is_backspace=True) == 8
    assert keyname_to_js("period") == keyname_to_js(".") == 190
    assert keyname_to_js("Shift_L") == keyname_to_js("Shift") == 16
    assert keyname_to_js("ArrowLeft") == keyname_to_js("Left") == 37
    assert keyname_to_js("ntilde") == 186 and keyname_to_js("[65105]") == 222
    assert keyname_to_js("MediaTrackNext") == UNK_ID


def test_keyrecs_reconstruction(tmp_path):
    rows = [
        "participant,session,key1,key2,DU.key1.key1,DD.key1.key2,DU.key1.key2,UD.key1.key2,UU.key1.key2 ,",
        # Shift pressed 0.2 s before W (negative DD), then e, then space
        "p001,1,W,Shift,0.10,-0.200,0.200,-0.300,0.100,",
        "p001,1,Shift,e,0.400,0.300,0.380,-0.100,-0.020,",
        "p001,1,e,Space,0.080,0.150,0.230,0.070,0.150,",
    ] + [f"p001,1,Space,Space,0.080,0.150,0.230,0.070,0.150," for _ in range(30)]
    (tmp_path / "free-text.csv").write_text("\n".join(rows) + "\n")
    (uid, recs, _), = list(read_keyrecs(tmp_path))
    keys, press, rel = recs[0]["pieces"][0]
    assert uid == "p001"
    assert list(keys[:3]) == [16, 87, 69]          # sorted by press: Shift, W, e
    assert np.allclose(press[:3], [-200.0, 0.0, 100.0])
    assert np.allclose((rel - press)[:3], [400.0, 100.0, 80.0])
    assert np.all(np.diff(press) >= 0)


def test_cmu_reconstruction(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    hold = ["subject   sessionIndex screenIndex index     key time"]
    dd = ["subject   sessionIndex screenIndex index    key1    key2 time"]
    names = ["Shift", "Shift.t", "h", "e"] * 10
    for i, k in enumerate(names, 1):
        hold.append(f"s001 1 1 {i} {k} 0.1000")
        if i < len(names):
            dd.append(f"s001 1 1 {i} {k} {names[i]} 0.2000")
    (d / "TimingFeatures-Hold.txt").write_text("\n".join(hold) + "\n")
    (d / "TimingFeatures-DD.txt").write_text("\n".join(dd) + "\n")
    (d / "SessionMap.txt").write_text('user  sessionIndex key value\n s001  1 session.id "Free vs Transcribed - Sea - Free"\n')
    (uid, recs, _), = list(read_cmu_laser(tmp_path))
    keys, press, rel = recs[0]["pieces"][0]
    assert recs[0]["task"] == "free"
    assert list(keys[:4]) == [16, 84, 72, 69]
    assert np.allclose(np.diff(press), 200.0) and np.allclose(rel - press, 100.0)


def test_windows_merge_short_tail():
    k = np.arange(120)
    rec = [{"pieces": [(k, k * 100.0, k * 100.0 + 50)]}, {"pieces": [(k[:10], k[:10] * 1.0, k[:10] + 1.0)]}]
    sessions, rec_of = window_recordings(rec, window=50)
    # 120 keys -> 50 + 70 (tail of 20 < 25 merged); the 10-key piece is dropped
    assert [len(s[0]) for s in sessions] == [50, 70] and rec_of == [0, 0]


def test_liveness_vk_ht_ft():
    from keyembed.data.sources.public import parse_vk_ht_ft
    # Shift (left, VK 160) held 344 ms; T pressed 233 ms after it; h 311 ms after T
    (keys, press, rel), = parse_vk_ht_ft("VK,HT,FT\n160,344,-1\n84,151,233\n72,84,311\n")
    assert list(keys) == [16, 84, 72]
    assert np.allclose(press, [0, 233, 544]) and np.allclose(rel - press, [344, 151, 84])
    # FT == -1 mid-sample is a logging gap -> two pieces; HT == 0 keys are dropped
    pieces = parse_vk_ht_ft("VK,HT,FT\n65,100,-1\n66,90,150\n67,0,120\n68,80,-1\n69,70,200\n")
    assert [list(p[0]) for p in pieces] == [[65, 66], [68, 69]]
    assert np.allclose(pieces[0][1], [0, 150]) and np.allclose(pieces[1][1], [0, 200])
