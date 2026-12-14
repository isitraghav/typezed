"""Download (or resume) a large file with parallel HTTP range requests (default: Aalto 136M).

    python scripts/download_aalto.py              # -> data/raw/aalto/Keystrokes.zip
    python scripts/download_aalto.py --url <url> --out data/raw/x/file.zip --parts 12
Partial downloads are resumed. Parts are staged in tmp/download_<out name>/.
"""

import argparse
import shutil
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import _bootstrap  # noqa: F401

from keyembed.utils import TMP_DIR, resolve

URL = "https://userinterfaces.aalto.fi/136Mkeystrokes/data/Keystrokes.zip"
UA = {"User-Agent": "keyembed-downloader/0.1"}


def remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def fetch_range(url: str, start: int, end: int, path, progress, lock, retries: int = 50):
    """Download bytes [start, end] into `path`, resuming whatever is already there."""
    last = None
    for attempt in range(retries):
        have = path.stat().st_size if path.exists() else 0
        if start + have > end:
            return
        req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start + have}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(path, "ab") as f:
                while True:
                    buf = r.read(1 << 20)
                    if not buf:
                        break
                    f.write(buf)
                    with lock:
                        progress[0] += len(buf)
        except Exception as e:  # network hiccup: back off and resume
            time.sleep(min(30, 2 + attempt * 2))
            last = e
            continue
    if (path.stat().st_size if path.exists() else 0) < end - start + 1:
        raise RuntimeError(f"range {start}-{end} incomplete: {last}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=URL)
    ap.add_argument("--out", default="data/raw/aalto/Keystrokes.zip")
    ap.add_argument("--parts", type=int, default=6)
    a = ap.parse_args()
    url = a.url
    out = resolve(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = remote_size(url)
    have = out.stat().st_size if out.exists() else 0
    print(f"remote {total/2**20:.1f} MiB, local {have/2**20:.1f} MiB")
    if have < total:
        stage = TMP_DIR / ("aalto_download" if url == URL else f"download_{out.name}")
        stage.mkdir(parents=True, exist_ok=True)
        remaining = total - have
        step = -(-remaining // a.parts)
        ranges = [(have + i * step, min(total - 1, have + (i + 1) * step - 1)) for i in range(a.parts)]
        ranges = [r for r in ranges if r[0] <= r[1]]
        meta = stage / "ranges.txt"
        if meta.exists() and meta.read_text() != repr(ranges):  # base file changed: restart staging
            shutil.rmtree(stage)
            stage.mkdir(parents=True)
        meta.write_text(repr(ranges))
        paths = [stage / f"part{i:02d}" for i in range(len(ranges))]
        progress, lock = [sum(p.stat().st_size for p in paths if p.exists())], threading.Lock()
        done = threading.Event()

        def report():
            t0, b0 = time.time(), progress[0]
            while not done.wait(15):
                rate = (progress[0] - b0) / max(time.time() - t0, 1e-6)
                print(f"  {progress[0]/2**20:.0f}/{remaining/2**20:.0f} MiB  {rate/2**20:.2f} MiB/s", flush=True)

        threading.Thread(target=report, daemon=True).start()
        with ThreadPoolExecutor(len(ranges)) as ex:
            for fut in [ex.submit(fetch_range, url, s, e, p, progress, lock) for (s, e), p in zip(ranges, paths)]:
                fut.result()
        done.set()
        with open(out, "ab") as f:
            for p in paths:
                with open(p, "rb") as src:
                    shutil.copyfileobj(src, f, 1 << 24)
        shutil.rmtree(stage)
    size = out.stat().st_size
    if size != total:
        raise SystemExit(f"size mismatch: {size} != {total}")
    with zipfile.ZipFile(out) as z:
        n = len(z.namelist())
    print(f"OK: {out} ({size/2**20:.1f} MiB, {n} archive members)")


if __name__ == "__main__":
    main()
