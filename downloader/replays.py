import json
import random
import shutil
import struct
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cyberyuri import bsor

API = "https://api.beatleader.com"
CDN = "https://cdn.replays.beatleader.com/"
SKIP_MODS = {"SS", "FS", "SF", "NF", "NA", "NB", "NO", "OP", "SC", "SA", "EZ"}
HZ = 60
FRAME = np.dtype([("t", "<f4"), ("fps", "<i4"), ("pose", "<f4", (21,))])


def fetch(url, tries=6):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "replay-research/0.1"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise
            if k == 1:
                print(f"BeatLeader answered {e.code}, waiting and trying again", flush=True)
            wait = float(e.headers.get("Retry-After") or 0) if (e.headers.get("Retry-After") or "").isdigit() else 0
            time.sleep(max(wait, 5 * 2 ** k if e.code == 429 else 2 ** k))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            print(f"Can't reach {url.split('/')[2]} ({getattr(e, 'reason', e)}), try {k + 1} of {tries}", flush=True)
            time.sleep(2 ** k)
    raise RuntimeError(f"can't reach {url.split('/')[2]}")


class Rejected(Exception):
    pass


def convert(buf):
    pos = 5
    if len(buf) < 100 or struct.unpack_from("<iB", buf) != (bsor.MAGIC, 1) or buf[pos] != 0:
        raise Rejected("not a bsor")
    pos += 1
    info = {}
    for key, kind in bsor.INFO:
        if kind == "s":
            n = struct.unpack_from("<i", buf, pos)[0]
            if key in ("hmd", "controller", "playerName", "songName", "mapper"):
                while not 0 <= struct.unpack_from("<i", buf, pos + 4 + n)[0] <= 300:
                    n += 1
                    if n > 2000:
                        raise Rejected("bad header")
            info[key] = buf[pos + 4:pos + 4 + n]
            pos += 4 + n
        else:
            info[key] = struct.unpack_from("<" + kind, buf, pos)[0]
            pos += struct.calcsize("<" + kind)
    if info["leftHanded"]:
        raise Rejected("left handed")
    if info["failTime"] > 0 or info["speed"] > 0 or info["startTime"] > 0:
        raise Rejected("failed or practice")
    if buf[pos] != 1:
        raise Rejected("bad frame section")
    n = struct.unpack_from("<i", buf, pos + 1)[0]
    pos += 5
    fr = np.frombuffer(buf, FRAME, n, pos)
    pos += n * FRAME.itemsize
    if buf[pos] != 2:
        raise Rejected("bad note section")
    m = struct.unpack_from("<i", buf, pos + 1)[0]
    pos += 5
    raw = []
    for _ in range(m):
        nid, et, st, kind = struct.unpack_from("<iffi", buf, pos)
        pos += 16
        dev = None
        if kind in (0, 1):
            dev = struct.unpack_from(bsor.CUT, buf, pos)[9]
            pos += struct.calcsize(bsor.CUT)
        if kind == 3 or nid // 10000 == 7:
            continue
        x, y, c, d = nid // 1000 % 10, nid // 100 % 10, nid // 10 % 10, nid % 10
        if nid < 0 or nid >= 200000 or x > 3 or y > 2 or c > 1 or d > 8:
            raise Rejected("modded note placement")
        raw.append((et + dev if kind == 0 else np.nan, st, x, y, c, d, kind))
    if len(raw) < 80:
        raise Rejected("too few notes")
    raw = np.array(raw, np.float64)
    lead = np.nanmedian(raw[:, 0] - raw[:, 1])
    raw[:, 0] = np.where(np.isnan(raw[:, 0]), raw[:, 1] + lead, raw[:, 0])
    notes = raw[np.argsort(raw[:, 0], kind="stable")][:, [0, 2, 3, 4, 5, 6]].astype(np.float32)

    t = fr["t"].astype(np.float64)
    p = fr["pose"].astype(np.float64)
    tracked = (np.linalg.norm(p.reshape(-1, 3, 7)[:, :, 3:], axis=2) > 0.5).all(1)
    t, p = t[tracked], p[tracked]
    if len(t) < 600 or len(t) < 0.98 * n:
        raise Rejected("tracking lost")
    keep = np.concatenate([[True], t[1:] > np.maximum.accumulate(t)[:-1]])
    t, p = t[keep], p[keep]
    if len(t) < 600 or not np.isfinite(p).all():
        raise Rejected("bad frames")
    if len(t) / (t[-1] - t[0]) < 55:
        raise Rejected("low frame rate")
    grid = np.arange(t[0], t[-1], 1 / HZ)
    j = np.clip(np.searchsorted(t, grid, "right"), 1, len(t) - 1)
    w = ((grid - t[j - 1]) / (t[j] - t[j - 1])).clip(0, 1)[:, None]
    out = np.empty((len(grid), 21))
    for o in (0, 7, 14):
        out[:, o:o + 3] = p[j - 1, o:o + 3] * (1 - w) + p[j, o:o + 3] * w
        a, b = p[j - 1, o + 3:o + 7], p[j, o + 3:o + 7]
        b = np.where((a * b).sum(1, keepdims=True) < 0, -b, b)
        q = a * (1 - w) + b * w
        norm = np.linalg.norm(q, axis=1, keepdims=True)
        if (norm < 1e-3).any():
            raise Rejected("bad rotations")
        out[:, o + 3:o + 7] = q / norm
    for o in (0, 7, 14):
        out[:, o:o + 3] *= 1e4
        out[:, o + 3:o + 7] *= 32767
    pose = np.rint(out).clip(-32767, 32767).astype(np.int16)
    return pose, notes, (float(t[0]), info["jumpDistance"], info["height"])


def download(out="data", players=500, total=30000, workers=4, per_map=40, min_free_gb=5):
    root = Path(out)
    folder = root / "replays"
    folder.mkdir(parents=True, exist_ok=True)
    lists = root / "scores"
    lists.mkdir(exist_ok=True)
    for p in folder.glob("*.tmp"):
        p.unlink()
    have = {p.stem for p in folder.glob("*.npz")}
    bad_path = root / "rejected.txt"
    bad = set(bad_path.read_text().split()) if bad_path.exists() else set()
    print(f"{len(have)} replays already here", flush=True)
    per_player = int(np.ceil(total / players))
    lock, why, stop = threading.Lock(), Counter(), threading.Event()
    state = dict(n=len(have), bytes=0, t=time.time())
    last_call = [0.0]

    def api(path):
        time.sleep(max(0, last_call[0] + 1.1 - time.time()))
        last_call[0] = time.time()
        return json.loads(fetch(API + path))

    def grab(s):
        if stop.is_set():
            return False
        sid = str(s["id"])
        if sid in have:
            return True
        try:
            buf = fetch(s["url"])
            pose, notes, (t0, jd, height) = convert(buf)
            tmp = folder / f"{sid}.tmp"
            with open(tmp, "wb") as f:
                np.savez(f, pose=pose, notes=notes, hash=s["hash"], difficulty=s["difficulty"], player=s["rank"],
                         meta=np.array([t0, s["njs"], jd, height, s["acc"]], np.float32))
            tmp.replace(folder / f"{sid}.npz")
        except (Rejected, urllib.error.HTTPError, RuntimeError, struct.error, IndexError, ValueError) as e:
            with lock:
                why[str(e)[:40]] += 1
                if not isinstance(e, RuntimeError):
                    with open(bad_path, "a") as f:
                        f.write(sid + "\n")
            return False
        with lock:
            have.add(sid)
            state["n"] += 1
            state["bytes"] += len(buf)
            if state["n"] % 20 == 0:
                free = shutil.disk_usage(root).free / 1e9
                mb = state["bytes"] / 1e6 / (time.time() - state["t"])
                print(f"{state['n']} / {total} replays | {mb:.1f} MB/s | {free:.0f} GB free | rejected {dict(why.most_common(4))}",
                      flush=True)
                if free < min_free_gb:
                    print("disk nearly full, stopping", flush=True)
                    stop.set()
        return True

    ladder = root / "players.json"
    ids = json.loads(ladder.read_text()) if ladder.exists() else []
    if len(ids) < players:
        ids = []
        print("Getting the player list", flush=True)
        for page in range(1, -(-players // 50) + 1):
            ids += [p["id"] for p in api(f"/players?sortBy=pp&order=desc&page={page}&count=50")["data"]]
        ladder.write_text(json.dumps(ids))
    ids = ids[:players]

    def candidates(rank, pid):
        f = lists / f"{rank}.json"
        if f.exists():
            return json.loads(f.read_text())
        rows = {}
        for sort in ("pp", "date"):
            for s in api(f"/player/{pid}/scores?sortBy={sort}&order=desc&page=1&count=100")["data"]:
                lb = s["leaderboard"]
                d = lb["difficulty"]
                if (d["modeName"] == "Standard" and s["replay"] and s["replay"].startswith(CDN) and s["accuracy"] > 0.88
                        and not SKIP_MODS & set((s["modifiers"] or "").split(","))):
                    rows[s["id"]] = dict(id=s["id"], url=s["replay"], hash=lb["song"]["hash"].upper(), acc=s["accuracy"],
                                         difficulty=d["difficultyName"], njs=d.get("njs") or 0, rank=rank, lb=lb["id"])
        rows = list(rows.values())
        random.Random(rank).shuffle(rows)
        f.write_text(json.dumps(rows))
        return rows

    seen = Counter()
    try:
        with ThreadPoolExecutor(workers) as ex:
            for spare in (0, 1):
                for rank, pid in enumerate(ids, 1):
                    if stop.is_set() or state["n"] >= total:
                        break
                    print(f"Player {rank} of {len(ids)}", flush=True)
                    try:
                        rows = candidates(rank, pid)
                    except (urllib.error.HTTPError, RuntimeError, KeyError, ValueError) as e:
                        print(f"player #{rank}: {e}", flush=True)
                        continue
                    if spare:
                        rows = [r for r in rows if str(r["id"]) not in have and str(r["id"]) not in bad]
                        quota = min(per_player, total - state["n"])
                    else:
                        quota = per_player
                    got = i = 0
                    while got < quota and i < len(rows) and not stop.is_set():
                        batch = []
                        while len(batch) < quota - got and i < len(rows):
                            r = rows[i]
                            i += 1
                            if str(r["id"]) in bad or seen[r["lb"]] >= per_map:
                                continue
                            seen[r["lb"]] += 1
                            batch.append(r)
                        got += sum(ex.map(grab, batch))
    except KeyboardInterrupt:
        stop.set()
    print(f"{state['n']} replays, rejected {dict(why)}", flush=True)
    return not stop.is_set()
