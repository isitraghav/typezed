"""Convert Aalto 136M Keystrokes.zip into a store (parallel, straight from the zip).

    python scripts/prepare_aalto.py                       # defaults below
    python scripts/prepare_aalto.py --limit 2000          # quick partial conversion
Download (1.4 GB): https://userinterfaces.aalto.fi/136Mkeystrokes/data/Keystrokes.zip
-> data/raw/aalto/Keystrokes.zip . Research / non-commercial use, cite Dhakal et al. CHI'18.
"""

import argparse
import os
import time
from multiprocessing import Pool

import _bootstrap  # noqa: F401
from tqdm import tqdm

from keyembed.data.sources.aalto import list_members, parse_chunk, read_metadata
from keyembed.data.store import StoreWriter
from keyembed.utils import resolve

KEEP_META = ("AGE", "GENDER", "HAS_TAKEN_TYPING_COURSE", "COUNTRY", "LAYOUT", "NATIVE_LANGUAGE", "FINGERS",
             "TIME_SPENT_TYPING", "KEYBOARD_TYPE", "AVG_WPM_15", "ERROR_RATE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="data/raw/aalto/Keystrokes.zip")
    ap.add_argument("--out", default="data/processed/aalto_desktop")
    ap.add_argument("--min-sessions", type=int, default=5, help="drop participants with fewer valid sentences")
    ap.add_argument("--min-events", type=int, default=10, help="drop sentences with fewer valid keystrokes")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0, help="only the first N participant files (0 = all)")
    a = ap.parse_args()

    zip_path = str(resolve(a.zip))
    t0 = time.time()
    files, meta_member = list_members(zip_path)
    if a.limit:
        files = files[: a.limit]
    print(f"{len(files)} participant files; metadata: {meta_member}")
    meta = read_metadata(zip_path, meta_member)
    print(f"metadata rows: {len(meta)}")

    chunks = [(zip_path, files[i:i + a.chunk], a.min_events) for i in range(0, len(files), a.chunk)]
    w = StoreWriter(resolve(a.out), name="aalto_desktop", device="desktop",
                    extra_meta={"source": "Aalto 136M Keystrokes (Dhakal et al., CHI 2018)",
                                "keycode_scheme": "js", "min_sessions": a.min_sessions, "min_events": a.min_events})
    kept = dropped = 0
    with Pool(a.workers) as pool, tqdm(total=len(files), unit="file", mininterval=5) as bar:
        for result in pool.imap(parse_chunk, chunks):
            for pid, sessions in result:
                if len(sessions) >= a.min_sessions:
                    m = meta.get(pid, {})
                    w.add_user(pid, sessions, {k: m[k] for k in KEEP_META if k in m})
                    kept += 1
                else:
                    dropped += 1
            bar.update(len(result))
    info = w.close()
    print(info)
    print(f"kept {kept} participants, dropped {dropped}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
