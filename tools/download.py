"""Parallel, resumable downloader using HTTP Range requests.

    python tools/download.py --url <URL> --out data/raw/file.zip --conns 32
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import shutil
import sys
import threading
import time
import urllib.request
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (dataset-download)"}


def content_length(url: str) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        cr = r.headers.get("Content-Range")  # bytes 0-0/12345
        final = r.geturl()
        if cr and "/" in cr:
            return int(cr.split("/")[-1]), final
        return int(r.headers.get("Content-Length", 0)), final


def fetch_part(url, path: Path, start: int, end: int, progress, lock, retries=50):
    expected = end - start + 1
    for attempt in range(retries):
        have = path.stat().st_size if path.exists() else 0
        if have >= expected:
            return
        req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start + have}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(path, "ab") as f:
                while True:
                    b = r.read(1 << 16)
                    if not b:
                        break
                    f.write(b)
                    with lock:
                        progress[0] += len(b)
        except Exception:
            time.sleep(min(30, 2 + attempt))
    if (path.stat().st_size if path.exists() else 0) < expected:
        raise RuntimeError(f"part {path.name} incomplete after {retries} retries")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conns", type=int, default=32)
    ap.add_argument("--part-mb", type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        print(f"exists, skip: {out}")
        return
    total, url = content_length(a.url)
    if total <= 0:
        raise SystemExit("server did not report a size")
    parts_dir = Path(str(out) + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    psize = a.part_mb << 20
    ranges = [(i, s, min(s + psize, total) - 1) for i, s in enumerate(range(0, total, psize))]
    done0 = sum((parts_dir / f"{i:05d}").stat().st_size for i, _, _ in ranges if (parts_dir / f"{i:05d}").exists())
    progress, lock = [done0], threading.Lock()
    print(f"{out.name}: {total/1e9:.2f} GB, {len(ranges)} parts, {a.conns} connections, resume from {done0/1e6:.0f} MB",
          flush=True)
    t0, last = time.time(), done0
    with cf.ThreadPoolExecutor(a.conns) as ex:
        futs = [ex.submit(fetch_part, url, parts_dir / f"{i:05d}", s, e, progress, lock) for i, s, e in ranges]
        while not all(f.done() for f in futs):
            time.sleep(30)
            p = progress[0]
            rate = (p - done0) / max(1e-9, time.time() - t0)
            eta = (total - p) / max(rate, 1) / 60
            print(f"  {out.name}: {p/1e9:.2f}/{total/1e9:.2f} GB  {rate/1024:.0f} KB/s  ETA {eta:.0f} min", flush=True)
        for f in futs:
            f.result()
    tmp = Path(str(out) + ".tmp")
    with open(tmp, "wb") as w:
        for i, _, _ in ranges:
            with open(parts_dir / f"{i:05d}", "rb") as r:
                shutil.copyfileobj(r, w, 1 << 22)
    if tmp.stat().st_size != total:
        raise SystemExit(f"size mismatch {tmp.stat().st_size} != {total}")
    os.replace(tmp, out)
    shutil.rmtree(parts_dir)
    print(f"DONE {out} ({total/1e9:.2f} GB in {(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
