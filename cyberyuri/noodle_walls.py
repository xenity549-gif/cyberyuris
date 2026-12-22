import math

import numpy as np

SLICE, STEP = 0.05, 1 / 20
XS = np.arange(-1.2 + SLICE / 2, 1.2, SLICE)
TURNS, SHIFTS = ("localRotation", "_localRotation"), ("offsetPosition", "_position")
WORLD, SIZES = ("offsetWorldRotation", "_rotation"), ("scale", "_scale")
TOUCH = ("interactable", "_interactable")


def ease(name, x):
    if not isinstance(name, str) or not name.startswith("ease") or name == "easeLinear":
        return x
    way = "InOut" if "InOut" in name else "Out" if "Out" in name else "In"
    kind = name[4 + len(way):]
    if kind == "Step" or name == "easeStep":
        return float(x >= 1)
    def bounce(t):
        t = 1 - t
        n = 7.5625
        v = n * t * t if t < 1 / 2.75 else n * (t - 1.5 / 2.75) ** 2 + .75 if t < 2 / 2.75 else n * (t - 2.25 / 2.75) ** 2 + .9375 if t < 2.5 / 2.75 else n * (t - 2.625 / 2.75) ** 2 + .984375
        return 1 - v
    f = {"Sine": lambda t: 1 - math.cos(t * math.pi / 2), "Quad": lambda t: t ** 2, "Cubic": lambda t: t ** 3, "Quart": lambda t: t ** 4,
         "Quint": lambda t: t ** 5, "Expo": lambda t: 2 ** (10 * (t - 1)) if t > 0 else 0.0, "Circ": lambda t: 1 - math.sqrt(max(0, 1 - t * t)),
         "Back": lambda t: 2.70158 * t ** 3 - 1.70158 * t ** 2, "Bounce": bounce,
         "Elastic": lambda t: t if t in (0, 1) else -2 ** (10 * t - 10) * math.sin((t * 10 - 10.75) * 2 * math.pi / 3)}.get(kind, lambda t: t)
    if way == "In":
        return f(x)
    if way == "Out":
        return 1 - f(1 - x)
    return f(2 * x) / 2 if x < .5 else 1 - f(2 - 2 * x) / 2


def value(points, t, size=3):
    if isinstance(points, (int, float)):
        return np.full(size, float(points))
    if not isinstance(points, list) or not points:
        return None
    if not isinstance(points[0], list):
        return np.array(points[:size], float) if all(isinstance(v, (int, float)) for v in points[:size]) and len(points) >= size else None
    rows = []
    for p in points:
        n = [v for v in p if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if any(isinstance(v, list) for v in p) or len(n) < size:
            return None
        rows.append((np.array(n[:size], float), n[size] if len(n) > size else 0.0, next((v for v in p if isinstance(v, str) and v.startswith("ease")), None)))
    if t <= rows[0][1]:
        return rows[0][0]
    for (a, ta, _), (b, tb, e) in zip(rows[:-1], rows[1:]):
        if t < tb:
            return a + (b - a) * ease(e, (t - ta) / (tb - ta))
    return rows[-1][0]


def turn(v):
    (a, b, c), (d, e, f) = np.cos(np.radians(v)), np.sin(np.radians(v))
    return np.array([[b, 0, e], [0, 1, 0], [-e, 0, b]]) @ np.array([[1, 0, 0], [0, a, -d], [0, d, a]]) @ np.array([[c, -f, 0], [f, c, 0], [0, 0, 1]])


def pick(o, keys):
    return next((o[k] for k in keys if o.get(k) is not None), None)


class Tracks:
    def __init__(self, top, clock):
        self.live, self.path, self.child = {}, {}, set()
        names = lambda t: [t] if isinstance(t, str) else [x for x in t if isinstance(x, str)] if isinstance(t, list) else []
        defs = top.get("pointDefinitions") or top.get("_pointDefinitions") or {}
        if isinstance(defs, list):
            defs = {d.get("_name"): d.get("_points") for d in defs}
        self.defs = defs
        for e in sorted(top.get("customEvents") or top.get("_customEvents") or [], key=lambda e: float(e.get("b", e.get("_time")) or 0)):
            kind, d = e.get("t", e.get("_type")), e.get("d", e.get("_data")) or {}
            b, long = float(e.get("b", e.get("_time")) or 0), float(d.get("duration", d.get("_duration")) or 0)
            if kind == "AssignTrackParent":
                self.child |= set(names(d.get("childrenTracks", d.get("_childrenTracks"))))
            to = {"AnimateTrack": self.live, "AssignPathAnimation": self.path}.get(kind)
            if to is not None:
                for n in names(d.get("track", d.get("_track"))):
                    to.setdefault(n, []).append((clock(b), clock(b + long) - clock(b), d.get("easing", d.get("_easing")), int(d.get("repeat") or 0), d))

    def read(self, points, t, size):
        return value(self.defs.get(points, None) if isinstance(points, str) else points, t, size)

    def at(self, tracks, own, keys, t, life, size=3):
        out = []
        for n in tracks:
            for rows, moving in ((self.live.get(n, ()), True), (self.path.get(n, ()), False)):
                now = None
                for t0, long, e, again, d in rows:
                    if t0 > t:
                        break
                    p = pick(d, keys)
                    if p is not None:
                        x = (t - t0) / long if long > 0 else 1e9
                        x = 1.0 if x >= again + 1 else x % 1
                        now = self.read(p, ease(e, x) if moving else life, size)
                if now is not None:
                    out.append(now)
        p = pick(own, keys)
        if p is not None and (p := self.read(p, life, size)) is not None:
            out.append(p)
        return out

    def moves(self, tracks, own):
        keys = {*TURNS, *SHIFTS, *WORLD, *SIZES, *TOUCH}
        return any(keys & set(own)) or any(keys & set(d) for n in tracks for rows in (self.live.get(n, ()), self.path.get(n, ())) for *_, d in rows)


def crossing(origin, R, size, world):
    M = world @ R
    p, up = (np.stack([XS, 0 * XS, 0 * XS], 1) - world @ origin) @ M, M[1]
    lo, hi = np.full(len(XS), -9.0), np.full(len(XS), 9.0)
    for k, (a, b) in enumerate(((-size[0] / 2, size[0] / 2), (0, size[1]), (0, size[2]))):
        if abs(up[k]) < 1e-6:
            out = (p[:, k] < a) | (p[:, k] > b)
            lo[out], hi[out] = 9, -9
        else:
            u, v = (a - p[:, k]) / up[k], (b - p[:, k]) / up[k]
            lo, hi = np.maximum(lo, np.minimum(u, v)), np.minimum(hi, np.maximum(u, v))
    return lo, hi


def boxes(lo, hi):
    out, keep = [], (hi - lo > 0.01) & (hi > 0.9) & (lo < 2.4)
    for i in np.flatnonzero(keep):
        left, a, b = XS[i] - SLICE / 2, round(float(max(lo[i], 0)), 2), round(float(min(hi[i], 5)), 2)
        if out and abs(out[-1][0] + out[-1][1] - left) < 1e-6 and abs(out[-1][2] - a) < 0.06 and abs(out[-1][2] + out[-1][3] - b) < 0.06:
            x, w, y, h = out[-1]
            out[-1] = (x, w + SLICE, y, h)
        else:
            out.append((left, SLICE, a, b - a))
    return [(round(float(x), 3), round(float(w), 3), y, h) for x, w, y, h in out]


def follow(tracks_of, names, own, start, long, x, w, y, h, deep, njs, half, local, around):
    base = turn(local) if local is not None else np.eye(3)
    spin = turn(around) if around is not None else np.eye(3)
    moves = tracks_of.moves(names, own)
    depth = deep if deep is not None else long * njs
    def shape(t):
        life = min(max((t - start + half) / (2 * half + long), 0), 1)
        get = lambda keys, size=3: tracks_of.at(names, own, keys, t, life, size) if moves else []
        if any(v[0] < 1 for v in get(TOUCH, 1)):
            return []
        at = np.array([(x + w / 2) * 0.6, y * 0.6 + 0.1, (start - t) * njs])
        for v in get(SHIFTS):
            at = at + v * 0.6
        R, W, size = base, spin, np.array([w * 0.6 * 0.98, h * 0.6, depth])
        for v in get(TURNS):
            R = R @ turn(v)
        for v in get(WORLD):
            W = W @ turn(v)
        for v in get(SIZES):
            size = size * v
        return boxes(*crossing(at, R, size, W)) if (size > 0).all() else []
    tilted = any(abs(r[2, 2] - 1) > 1e-6 for r in (base, spin))
    if not moves and not tilted:
        return [(start, long, *b) for b in shape(start + min(1e-4, long / 2))]
    spare = min((abs(w) + abs(h)) * 0.6 / njs, 0.5) if tilted or any(set(TURNS + WORLD) & set(d) for n in names for rows in (tracks_of.live.get(n, ()), tracks_of.path.get(n, ())) for *_, d in rows) or set(TURNS + WORLD) & set(own) else 0
    out, now = [], {}
    for t in np.arange(start - spare, start + long + spare, STEP):
        still = {}
        for b in shape(t + STEP / 2 if STEP < long else t + min(STEP, long) / 2):
            still[b] = now[b] if b in now else t
        out += [(a, t - a, *b) for b, a in now.items() if b not in still]
        now = still
    return out + [(a, start + long + spare - a, *b) for b, a in now.items()]


SPOTS = np.round(np.arange(-0.6, 0.61, 0.05), 2)
STAND, DUCK, DEEP = (1.45, 1.75), (1.2, 1.4), (1.0, 1.2)


FAR_LEAN, KEEP = 0.25, 6


def path(pieces):
    p = np.array(pieces, float)
    p = p[(p[:, 4] < STAND[1]) & (p[:, 4] + p[:, 5] > DEEP[0])]
    if not len(p):
        return None
    t0 = p[:, 0].min() - 0.5
    n, m = int(np.ceil(((p[:, 0] + p[:, 1]).max() - t0) / STEP)) + 10, len(SPOTS)
    hit = np.zeros((n, 3, m))
    for t, long, x, w, y, h in p:
        a, b = int((t - t0) / STEP), int(np.ceil((t + long - t0) / STEP))
        near = (SPOTS > x - 0.12) & (SPOTS < x + w + 0.12)
        for k, (lo, hi) in enumerate((STAND, DUCK, DEEP)):
            if y < hi and y + h > lo:
                hit[a:b, k, near] = 1
    wide = hit.copy()
    for k in (1, 2):
        wide[:-k], wide[k:] = np.maximum(wide[:-k], hit[k:]), np.maximum(wide[k:], hit[:-k])
    here = np.concatenate([SPOTS ** 2, SPOTS ** 2 + 0.2, SPOTS ** 2 + 0.3]) + 3 * hit.reshape(n, -1) + wide.reshape(n, -1)
    lean, low = np.tile(SPOTS, 3), np.repeat([0, 1, 2], m)
    step = 4 * np.abs(lean[:, None] - lean) ** 2 + 0.15 * np.abs(low[:, None] - low) + 5 * (np.abs(lean[:, None] - lean) > 0.16)
    cost, came = here[0].copy(), np.zeros((n, 3 * m), int)
    for i in range(1, n):
        total = cost[:, None] + step
        came[i] = total.argmin(0)
        cost = total.min(0) + here[i]
    at = np.zeros(n, int)
    at[-1] = cost.argmin()
    for i in range(n - 1, 0, -1):
        at[i - 1] = came[i, at[i]]
    middle = np.abs(SPOTS) < 0.03
    return t0, lean[at], low[at] > 0, wide[:, 0, middle].max(1) > 0


def lanes(pieces):
    way = path(pieces) if pieces else None
    if way is None:
        return []
    t0, lean, low, blocked = way
    out = []
    far = np.abs(lean) > FAR_LEAN
    late = lambda on: np.convolve(on, np.ones(2 * KEEP + 1), "same") > 0
    for on, left, w, y, h in ((blocked & (lean > 0.07) & ~far, -1.2, 1.2, 0.1, 3.0), (blocked & (lean < -0.07) & ~far, 0.0, 1.2, 0.1, 3.0),
                              (blocked & (lean > 0.07) & far, -1.2, 1.8, 0.1, 3.0), (blocked & (lean < -0.07) & far, -0.6, 1.8, 0.1, 3.0),
                              (late(blocked & low), -0.6, 1.2, 1.2, 1.9)):
        e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        new = []
        for a, b in zip(e[::2], e[1::2]):
            if new and t0 + a * STEP - new[-1][0] - new[-1][1] < 0.15:
                new[-1] = (new[-1][0], t0 + b * STEP - new[-1][0], left, w, y, h)
            else:
                new.append((t0 + a * STEP, (b - a) * STEP, left, w, y, h))
        out += new
    return out
