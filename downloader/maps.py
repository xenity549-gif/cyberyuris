import io
import json
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cyberyuri.maps import MapFiles, open_folder

CDN = "https://r2cdn.beatsaver.com/"


def get(url, rng=None, tries=5):
    for k in range(tries):
        try:
            hd = {"User-Agent": "replay-research/0.1", **({"Range": f"bytes={rng}"} if rng else {})}
            with urllib.request.urlopen(urllib.request.Request(url, headers=hd), timeout=60) as r:
                if rng and r.status == 200 and k < 2:
                    time.sleep(1.5 * (k + 1))
                    continue
                total = int(r.headers["Content-Range"].split("/")[1]) if r.status == 206 else None
                return r.read(), total
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise
            time.sleep(5 * 2 ** k if e.code == 429 else 2 ** k)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            time.sleep(2 ** k)
    raise RuntimeError("gave up after retries")


class RemoteZip(io.RawIOBase):

    def __init__(self, url):
        self.url, self.pos = url, 0
        data, total = get(url, "-65536")
        self.size = total or len(data)
        self.parts = [(self.size - len(data), data)]

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        for start, data in self.parts:
            if start <= self.pos and self.pos + n <= start + len(data):
                break
        else:
            end = min(self.size, self.pos + max(n, 1 << 17)) - 1
            data, total = get(self.url, f"{self.pos}-{end}")
            start = self.pos if total else 0
            self.parts.append((start, data))
        out = data[self.pos - start:self.pos - start + n]
        self.pos += len(out)
        return out


def open_remote(h):
    z = zipfile.ZipFile(RemoteZip(f"{CDN}{h.lower()}.zip"))
    names = {n.lower(): n for n in z.namelist()}
    if "info.dat" not in names:
        raise ValueError("no Info.dat")
    return MapFiles(lambda name: z.read(names[name.lower()]), names["info.dat"])


def download(data="data", local_folders=(), workers=6):
    root = Path(data)
    out = root / "maps"
    out.mkdir(exist_ok=True)
    bad_path = root / "maps_unavailable.txt"
    bad = set(bad_path.read_text().split()) if bad_path.exists() else set()
    local = {}
    for folder in local_folders:
        for d in Path(folder).iterdir():
            try:
                local[open_folder(d).hash()] = d
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                pass
    print(f"{len(local)} local maps", flush=True)
    lock, why, n_done = threading.Lock(), Counter(), [0]

    def work(job):
        h, diffs = job
        try:
            files = open_folder(local[h]) if h in local else open_remote(h[:40])
            for d in files.diffs:
                if d["mode"] == "Standard" and d["name"] in diffs:
                    c = files.chart(d)
                    tmp = out / f"{h}_{d['name']}.tmp"
                    with open(tmp, "wb") as f:
                        np.savez(f, **{k: c[k] for k in ("notes", "walls", "arcs", "chains", "links")})
                    for _ in range(20):
                        try:
                            tmp.replace(out / f"{h}_{d['name']}.npz")
                            done.add(f"{h}_{d['name']}")
                            break
                        except PermissionError:
                            time.sleep(0.1)
        except Exception as e:
            with lock:
                why[f"{type(e).__name__} {e}"[:50]] += 1
        with lock:
            n_done[0] += 1
            for d in diffs:
                if not (out / f"{h}_{d}.npz").exists():
                    bad.add(f"{h}_{d}")
            if n_done[0] % 200 == 0:
                print(f"{n_done[0]} songs | {len(list(out.glob('*.npz')))} charts | problems {dict(why.most_common(4))}", flush=True)
                bad_path.write_text("\n".join(sorted(bad)))

    def complete(path):
        try:
            with np.load(path) as z:
                return "chains" in z.files
        except (OSError, ValueError):
            return False

    done = {p.stem for p in out.glob("*.npz") if complete(p)}
    have = {p.stem for p in (root / "replays").glob("*.npz")}
    need = {}
    for f in (root / "scores").glob("*.json"):
        for r in json.loads(f.read_text()):
            key = f"{r['hash']}_{r['difficulty']}"
            if str(r["id"]) in have and len(r["hash"]) >= 40 and key not in bad and key not in done:
                need.setdefault(r["hash"], set()).add(r["difficulty"])
    print(f"{len(have)} replays, {len(need)} songs to fetch", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, need.items()))
    bad_path.write_text("\n".join(sorted(bad)))
    print(f"{len(list(out.glob('*.npz')))} charts, {len(bad)} unavailable, problems {dict(why)}", flush=True)
