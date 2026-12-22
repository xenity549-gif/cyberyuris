from pathlib import Path

import numpy as np
import torch

from cyberyuri.maps import DIR_VEC, arc_points, chain_point, free_dir

HZ, WIN, PREFIX = 60, 256, 64
NOTE_Z = 0.90
PAST, FUTURE = 2, 5
NOTE_DIM = 2 * (PAST + FUTURE) * 9 + 3
HAZARD_DIM = 12 * 3 + 8 * 4 + 1
ARC_DIM, CHAIN_DIM = 7, 9
CURVE_DIM = 2 * (ARC_DIM + CHAIN_DIM) + 1
COND_DIM = NOTE_DIM + HAZARD_DIM + CURVE_DIM
MOTION_DIM = 27
MIRROR_DIR = np.array([0, 1, 3, 2, 5, 4, 7, 6, 8] + [free_dir(-k / 10) for k in range(3600)])


def pose_to_motion(pose):
    p = pose.reshape(-1, 3, 7).astype(np.float32)
    x, y, z, w = np.moveaxis(p[..., 3:] / 32767, -1, 0)
    fwd = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
    up = np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1)
    return np.concatenate([p[..., :3] / 1e4, fwd, up], -1).reshape(-1, MOTION_DIM)


def tidy(n):
    n = n[np.argsort(n[:, 0], kind="stable")]
    if len(n) < 2:
        return n
    group = np.concatenate([[0], np.cumsum(np.diff(n[:, 0]) > 0.004)])
    n[:, 0] = n[np.searchsorted(group, group), 0]
    return n[np.lexsort((n[:, 2], n[:, 1], group))]


def notes_around(notes, times, hand):
    n = tidy(notes[notes[:, 3] == hand])
    pad = np.zeros((PAST + FUTURE, n.shape[1]), np.float32)
    pad[:, 0], pad[:, 3], pad[:, 4] = [-1e3] * PAST + [1e6] * FUTURE, hand, 8
    n = np.concatenate([pad[:PAST], n, pad[PAST:]])
    i = np.clip(np.searchsorted(n[:, 0], times, "right"), PAST, len(n) - FUTURE)
    near = n[i[:, None] + np.arange(-PAST, FUTURE)]
    return near, near[..., 0] - times[:, None]


def note_features(notes, times, njs, height, acc):
    parts = []
    for hand in (0, 1):
        near, dt = notes_around(notes[:, :5], times, hand)
        ok = (dt > -1) & (dt < 3)
        d = near[..., 4].astype(int)
        f = np.stack([dt, np.tanh(dt * 10), np.exp(-np.abs(dt) * 3), near[..., 1] * 0.6 - 0.9, near[..., 2] - 1,
                      DIR_VEC[d, 0], DIR_VEC[d, 1], d == 8, np.ones_like(dt)], -1) * ok[..., None]
        parts.append(f.reshape(len(times), -1))
    extra = np.tile(np.array([[njs / 20, height - 1.7, (acc - 0.95) * 10]], np.float32), (len(times), 1))
    return np.concatenate(parts + [extra], 1).astype(np.float32)


def faster(notes, hazards, speed):
    notes = notes.copy()
    notes[:, 0] /= speed
    if hazards is None:
        return notes, None
    bombs, walls, curves = hazards[0].copy(), hazards[1].copy(), hazards[2] if len(hazards) > 2 else None
    bombs[:, 0] /= speed
    walls[:, :2] /= speed
    if curves is not None:
        curves = tuple(c.copy() for c in curves)
        for c in curves:
            c[:, [0, 5]] /= speed
    return notes, (bombs, walls, curves)


def _next_prev(sorted_times, times):
    s = np.concatenate([[-1e3], sorted_times, [1e6]])
    i = np.searchsorted(s, times, "right").clip(1, len(s) - 1)
    return s[i] - times, times - s[i - 1]


def hazard_features(hazards, times):
    out = np.zeros((len(times), HAZARD_DIM), np.float32)
    if hazards is None:
        return out
    bombs, walls = hazards[:2]
    near = (bombs[:, 0] > times[0] - 2) & (bombs[:, 0] < times[-1] + 3)
    bombs = bombs[near]
    k = 0
    for lane in range(4):
        for layer in range(3):
            t = np.sort(bombs[(bombs[:, 1] == lane) & (bombs[:, 2] == layer), 0])
            if len(t):
                ahead, ago = _next_prev(t, times)
                out[:, k], out[:, k + 1], out[:, k + 2] = np.exp(-3 * ahead), np.exp(-12 * ahead), np.exp(-12 * ago)
            k += 3
    walls = walls[(walls[:, 0] + walls[:, 1] > times[0] - 2) & (walls[:, 0] < times[-1] + 3)]
    for lane in range(4):
        left = lane * 0.6 - 1.2
        over = (walls[:, 2] < left + 0.59) & (walls[:, 2] + walls[:, 3] > left + 0.01)
        for high in (False, True):
            w = walls[over & ((walls[:, 4] >= 1.0) == high)]
            if len(w):
                start, stop = np.sort(w[:, 0]), np.sort(w[:, 0] + w[:, 1])
                ahead, ago = _next_prev(start, times)[0], _next_prev(stop, times)[1]
                inside = np.searchsorted(start, times, "right") > np.searchsorted(stop, times, "right")
                out[:, k:k + 4] = np.stack([inside, np.exp(-3 * ahead), np.exp(-12 * ahead), np.exp(-12 * ago)], 1)
            k += 4
    out[:, -1] = 1
    return out


def curve_features(hazards, times):
    out = np.zeros((len(times), CURVE_DIM), np.float32)
    if hazards is None or len(hazards) < 3 or hazards[2] is None:
        return out
    arcs, chains = hazards[2]
    out[:, -1] = 1
    for hand in (0, 1):
        k = hand * (ARC_DIM + CHAIN_DIM)
        a = arcs[(arcs[:, 3] == hand) & (arcs[:, 5] > times[0]) & (arcs[:, 0] < times[-1] + 3)]
        for r in a[::-1]:
            on = np.flatnonzero((times < r[5]) & (times > r[0] - 3))
            if len(on):
                t, span = times[on], r[5] - r[0]
                now, soon = (arc_points(r, ((t + s - r[0]) / span).clip(0, 1)) for s in (0, 0.15))
                out[on, k:k + ARC_DIM] = np.column_stack([t >= r[0], now - [0, 1.4], soon - [0, 1.4],
                                                          np.exp(-3 * np.abs(r[0] - t)), np.exp(-3 * (r[5] - t))])
        k += ARC_DIM
        c = chains[(chains[:, 3] == hand) & (chains[:, 5] > times[0] - 0.15) & (chains[:, 0] < times[-1] + 3)]
        for r in c[::-1]:
            on = np.flatnonzero((times < r[5] + 0.15) & (times > r[0] - 3))
            if len(on):
                mid = (int(r[8]) // 2) / (r[8] - 1)
                cols = []
                for f in (mid, 1.0):
                    dt = r[0] + (r[5] - r[0]) * f - times[on]
                    x, y = chain_point(r, f)
                    cols += [np.exp(-3 * np.abs(dt)), np.tanh(10 * dt), np.full(len(on), x), np.full(len(on), y - 1.4)]
                out[on, k:k + CHAIN_DIM] = np.column_stack(cols + [np.full(len(on), r[8] / 10)])
    return out


def map_features(hazards, times):
    return np.concatenate([hazard_features(hazards, times), curve_features(hazards, times)], 1)


def dodge_times(hazards):
    if hazards is None:
        return np.zeros(0, np.float32)
    w = hazards[1]
    return w[(w[:, 2] < 0.59) & (w[:, 2] + w[:, 3] > -0.59), 0]


def burst_times(notes):
    out = []
    for hand in (0, 1):
        t = np.sort(notes[notes[:, 3] == hand, 0])
        out.append(t[1:][np.diff(t) < 0.055])
    return np.concatenate(out)


def mirror_hazards(hazards):
    if hazards is None:
        return None
    bombs, walls = hazards[0].copy(), hazards[1].copy()
    bombs[:, 1] = 3 - bombs[:, 1]
    walls[:, 2] = -(walls[:, 2] + walls[:, 3])
    if len(hazards) < 3 or hazards[2] is None:
        return bombs, walls, None
    arcs, chains = hazards[2][0].copy(), hazards[2][1].copy()
    for c in (arcs, chains):
        c[:, 1], c[:, 6], c[:, 3] = 3 - c[:, 1], 3 - c[:, 6], 1 - c[:, 3]
        c[:, 4] = MIRROR_DIR[c[:, 4].astype(int)]
    arcs[:, 8] = MIRROR_DIR[arcs[:, 8].astype(int)]
    return bombs, walls, (arcs, chains)


def chart_hazards(notes, walls, curves=None):
    reach = (walls[:, 4] < 1.6) & (walls[:, 4] + walls[:, 5] > 1.1)
    return notes[notes[:, 3] == 2][:, :3], walls[reach], curves


def load_hazards(folder, replay):
    path = Path(folder) / f"{replay['hash']}_{replay['difficulty']}.npz"
    try:
        with np.load(path) as z:
            notes, walls = z["notes"], z["walls"]
            curves = (z["arcs"], z["chains"]) if "chains" in z.files else None
    except (OSError, ValueError, KeyError):
        return None
    ours = np.sort(notes[notes[:, 3] < 2, 0])
    if len(ours) < 20:
        return None
    ahead, ago = _next_prev(ours, replay["notes"][:, 0])
    if np.mean(np.minimum(ahead, ago) < 0.02) < 0.95:
        return None
    return chart_hazards(notes, walls, curves)


def mirror(motion, notes):
    m = motion.reshape(-1, 3, 3, 3).copy()
    m = m[:, [0, 2, 1]]
    m[..., 0] *= -1
    n = notes.copy()
    n[:, 1], n[:, 3], n[:, 4] = 3 - n[:, 1], 1 - n[:, 3], MIRROR_DIR[n[:, 4].astype(int)]
    return m.reshape(-1, MOTION_DIM), n


def load_replay(path):
    with np.load(path) as z:
        t0, njs, _, height, acc = z["meta"].tolist()
        pose = z["pose"].copy()
        pose[:, [2, 9, 16]] -= np.int16(np.median(pose[:, 2]))
        return dict(pose=pose, notes=z["notes"], hash=str(z["hash"]), difficulty=str(z["difficulty"]),
                    player=int(z["player"]), t0=t0, njs=njs or 17.0, height=height if 1.2 < height < 2.2 else 1.7, acc=max(acc, 0.85))


def clip(pose, frames):
    frames = frames.clip(0, len(pose) - 1)
    a = np.floor(frames).astype(int)
    f = (frames - a)[:, None].astype(np.float32)
    lo, hi = a[0], min(a[-1] + 2, len(pose))
    m = pose_to_motion(pose[lo:hi])
    if not f.any():
        return m[a - lo]
    m = (m[a - lo] * (1 - f) + m[np.minimum(a + 1, hi - 1) - lo] * f).reshape(-1, 3, 3, 3)
    m[:, :, 1:] /= np.linalg.norm(m[:, :, 1:], axis=-1, keepdims=True).clip(1e-6)
    return m.reshape(-1, MOTION_DIM)


def quickest(r, s):
    t0, gaps = r["t0"] + s / HZ, [np.ones(1)]
    for hand in (0, 1):
        t = r["notes"][(r["notes"][:, 3] == hand) & (r["notes"][:, 0] > t0) & (r["notes"][:, 0] < t0 + 2 * WIN / HZ), 0]
        g = np.diff(t)
        gaps.append(g[g > 0.03])
    return float(np.percentile(np.concatenate(gaps), 5))


def conditions(notes, hazards, times, njs, height, acc):
    return np.concatenate([note_features(notes, times, njs, height, acc), map_features(hazards, times)], 1)


class Batches:
    def __init__(self, folder, batch, per_file=4):
        self.folder, self.batch, self.per_file = str(folder), batch, per_file
        self.maps = str(Path(folder).parent / "maps")

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([info.id, info.seed] if info else None)
        X, C = [], []
        while True:
            files = sorted(Path(self.folder).glob("*.npz"))
            if not files:
                raise FileNotFoundError(f"no replays in {self.folder}; run python -m downloader first")
            for i in rng.permutation(len(files))[:2000]:
                try:
                    r = load_replay(files[i])
                except (OSError, ValueError, KeyError):
                    continue
                if not np.isfinite(r["notes"][:, :5]).all() or len(r["pose"]) < WIN + 2:
                    continue
                hazards = load_hazards(self.maps, r)
                walls = dodge_times(hazards)
                bombs = hazards[0][:, 0] if hazards is not None else walls[:0]
                chains = hazards[2][1][:, 0] if hazards is not None and hazards[2] is not None else walls[:0]
                hard = [t for t in (walls, bombs, chains, burst_times(r["notes"])) if len(t)]
                dirty = r["notes"][r["notes"][:, 5] != 0, 0]
                for _ in range(self.per_file):
                    s, speed = int(rng.integers(0, len(r["pose"]) - WIN)), 1.0
                    if hard and rng.random() < 0.4:
                        when = rng.choice(hard[rng.integers(len(hard))])
                        s = int((when - r["t0"]) * HZ) - int(rng.integers(PREFIX // 2, WIN - 20))
                        s = min(max(s, 0), len(r["pose"]) - WIN - 1)
                    if rng.random() < 0.4:
                        speed = rng.uniform(1.0, max(1.0, min(2.0, quickest(r, s) / 0.06, (len(r["pose"]) - s - 2) / WIN)))
                    frames = s + np.arange(WIN) * speed
                    times = (r["t0"] + frames / HZ).astype(np.float32)
                    if ((dirty > times[0]) & (dirty < times[-1])).any():
                        continue
                    m, n, h = clip(r["pose"], frames), r["notes"], hazards
                    if speed > 1:
                        times = times / np.float32(speed)
                        n, h = faster(n, h, speed)
                    if rng.random() < 0.5:
                        (m, n), h = mirror(m, n), mirror_hazards(h)
                    X.append(m.astype(np.float32))
                    C.append(conditions(n, h, times, r["njs"] * speed, r["height"], r["acc"]).astype(np.float32))
                    if len(X) == self.batch:
                        yield torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(C))
                        X, C = [], []
