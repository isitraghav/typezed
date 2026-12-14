"""Convert a KVC development set (requires enrolment in the challenge) into a store.

    python scripts/prepare_kvc.py --dev data/raw/kvc/desktop/desktop_dev_set.npy --device desktop \
        --out data/processed/kvc_desktop
"""

import argparse
import json

import _bootstrap  # noqa: F401

from keyembed.data.sources.kvc import detect, iter_dev_users, load_pickled_dict
from keyembed.data.store import StoreWriter
from keyembed.utils import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True, help="*_dev_set.npy from the KVC Public Data")
    ap.add_argument("--device", choices=["desktop", "mobile"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keycode-scheme", choices=["auto", "js", "ascii"], default="auto")
    ap.add_argument("--min-sessions", type=int, default=2)
    ap.add_argument("--labels", default=None, help="*_dev_set_demographic_labels.json (AGE, GENDER per user); "
                    "default: next to --dev")
    a = ap.parse_args()
    dev = load_pickled_dict(resolve(a.dev))
    lab_path = resolve(a.labels) if a.labels else resolve(a.dev).with_name(resolve(a.dev).stem + "_demographic_labels.json")
    labels = json.loads(lab_path.read_text(encoding="utf-8")) if lab_path.exists() else {}
    print(f"demographic labels: {len(labels)} users from {lab_path}" if labels else "no demographic labels found")
    scheme, scale = detect(dev)
    if a.keycode_scheme != "auto":
        scheme = a.keycode_scheme
    print(f"{len(dev)} users; key codes look like '{scheme}', time scale x{scale} -> ms")
    w = StoreWriter(resolve(a.out), name=f"kvc_{a.device}", device=a.device,
                    extra_meta={"source": "KVC", "keycode_scheme": scheme, "time_scale_to_ms": scale})
    kept = 0
    for uid, sessions in iter_dev_users(dev, scheme, scale):
        if len(sessions) >= a.min_sessions and w.add_user(uid, sessions, meta=labels.get(uid)):
            kept += 1
    print(w.close())


if __name__ == "__main__":
    main()
