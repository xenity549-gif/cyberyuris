import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from cyberyuri.noodle_walls import Tracks, follow, lanes

S = 0.70710678
DIR_VEC = np.array([[0, 1], [0, -1], [-1, 0], [1, 0], [-S, S], [S, S], [-S, -S], [S, -S], [0, 0]], np.float32)
ROTATION = (180.0, 0.0, -90.0, 90.0, -135.0, 135.0, -45.0, 45.0)
FREE = 9
_r = np.radians(np.arange(3600) / 10)
DIR_VEC = np.concatenate([DIR_VEC, np.stack([np.sin(_r), -np.cos(_r)], 1).astype(np.float32)])


def free_dir(rotation):
    r = float(rotation) % 360
    for d, a in enumerate(ROTATION):
        if abs((r - a + 180) % 360 - 180) < 0.05:
            return d
    return FREE + int(round(r * 10)) % 3600


def rotation_of(d):
    d = int(d)
    return ROTATION[d] if d < 8 else (d - FREE) / 10 if d >= FREE else 0.0

NORMAL, ARC_HEAD, ARC_TAIL, CHAIN_HEAD, CHAIN_LINK, ARC_BOTH, CHAIN_HEAD_ARC_TAIL = range(1, 8)
CHAIN_HEAD_ARC_HEAD, CHAIN_HEAD_ARC_BOTH = 9, 10
LAYER_Y = (0.85, 1.4, 1.9)


def row_height(layer):
    layer = np.asarray(layer, np.float32)
    return np.where(layer < 1, 0.85 + 0.55 * layer, 1.4 + 0.5 * (layer - 1)).astype(np.float32)


def scoring_types(rows, arcs, chains):
    kinds = [NORMAL if r[3] < 2 else 0 for r in rows]
    cells = {}
    for i, r in enumerate(rows):
        if r[3] < 2:
            cells.setdefault((round(r[1], 3), round(r[2], 3)), []).append(i)

    def change(beat, x, y, table):
        i = next((i for i in cells.get((round(x, 3), round(y, 3)), ()) if abs(rows[i][0] - beat) < 0.005), None)
        if i is not None:
            kinds[i] = table.get(kinds[i], kinds[i])

    for a in arcs:
        change(a[0], a[1], a[2], {NORMAL: ARC_HEAD, ARC_TAIL: ARC_BOTH})
        if a[5] != a[0]:
            change(a[5], a[6], a[7], {NORMAL: ARC_TAIL, ARC_HEAD: ARC_BOTH})
    for c in chains:
        change(c[0], c[1], c[2], {NORMAL: CHAIN_HEAD, ARC_TAIL: CHAIN_HEAD_ARC_TAIL, ARC_HEAD: CHAIN_HEAD_ARC_HEAD,
                                  ARC_BOTH: CHAIN_HEAD_ARC_BOTH})
    for c in chains:
        change(c[5], c[6], c[7], {NORMAL: ARC_TAIL, ARC_HEAD: ARC_BOTH, CHAIN_HEAD: CHAIN_HEAD_ARC_TAIL})
    return kinds


def on_grid(c):
    return c[1] in (0, 1, 2, 3) and c[2] in (0, 1, 2) and c[6] in (0, 1, 2, 3) and c[7] in (0, 1, 2) and 0 <= c[4] <= 8


def spot(lane, layer):
    return np.array([lane * 0.6 - 0.9, float(row_height(layer))])


def chain_point(c, f):
    p0, p2 = spot(c[1], c[2]), spot(c[6], c[7])
    p1 = p0 + DIR_VEC[int(c[4])] * np.linalg.norm(p2 - p0) / 2
    u = f * (c[9] or 1.0)
    return p0 * (1 - u) ** 2 + 2 * p1 * u * (1 - u) + p2 * u * u


def arc_points(a, f):
    p0, p3 = spot(a[1], a[2]), spot(a[6], a[7])
    p1, p2 = p0 + DIR_VEC[int(a[4])] * 2.5 * a[9], p3 - DIR_VEC[int(a[8])] * 2.5 * a[10]
    f = np.asarray(f)[:, None]
    return p0 * (1 - f) ** 3 + 3 * p1 * f * (1 - f) ** 2 + 3 * p2 * f * f * (1 - f) + p3 * f ** 3


def chain_links(chains, clock, njs):
    out = []
    for ch in filter(on_grid, chains):
        b, x, y, c, d, tb, tx, ty, n, _ = ch
        for i in range(1, int(n)):
            f = i / (n - 1)
            last = i == n - 1
            out.append((clock(b + (tb - b) * f), *chain_point(ch, f), c, njs, tx if last else x, ty if last else y))
    return out


class Clock:

    def __init__(self, bpm, changes=()):
        self.pts = [(0.0, 0.0, bpm)]
        for beat, new in sorted(changes):
            if new > 0:
                self.pts.append((beat, self(beat), new))

    def __call__(self, beat):
        b0, s0, bpm = next(p for p in reversed(self.pts) if p[0] <= beat or p is self.pts[0])
        return s0 + (beat - b0) * 60.0 / bpm


class RegionClock:

    def __init__(self, audio):
        f = audio["songFrequency"]
        self.regions = [(r["sb"], r["eb"], r["si"] / f, r["ei"] / f) for r in audio["bpmData"] if r["eb"] > r["sb"]]

    def __call__(self, beat):
        r = next((r for r in self.regions if beat < r[1]), self.regions[-1])
        return r[2] + (beat - r[0]) * (r[3] - r[2]) / (r[1] - r[0])


class MapFiles:

    def __init__(self, read, info_name):
        self.read = read
        self.info_raw = read(info_name)
        self.info = self._json(self.info_raw)
        i = self.info
        if "_difficultyBeatmapSets" in i:
            self.diffs = [dict(mode=s["_beatmapCharacteristicName"], name=d["_difficulty"], file=d["_beatmapFilename"],
                               njs=d.get("_noteJumpMovementSpeed"), offset=d.get("_noteJumpStartBeatOffset"))
                          for s in i["_difficultyBeatmapSets"] for d in s["_difficultyBeatmaps"]]
            self.bpm, self.song, self.mapper = i["_beatsPerMinute"], i.get("_songName", ""), i.get("_levelAuthorName", "")
            self.environment, self.audio = i.get("_environmentName", ""), None
        elif "difficultyBeatmaps" in i:
            self.diffs = [dict(mode=d["characteristic"], name=d["difficulty"], file=d["beatmapDataFilename"],
                               light=d.get("lightshowDataFilename"), njs=d.get("noteJumpMovementSpeed"),
                               offset=d.get("noteJumpStartBeatOffset")) for d in i["difficultyBeatmaps"]]
            self.bpm, self.song = i["audio"]["bpm"], i["song"].get("title", "")
            self.mapper = ", ".join(i["difficultyBeatmaps"][0].get("beatmapAuthors", {}).get("mappers", []))
            self.environment, self.audio = (i.get("environmentNames") or [""])[0], i["audio"].get("audioDataFilename")
        else:
            raise ValueError("unknown Info.dat format")

    @staticmethod
    def _json(raw):
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return json.loads(raw.decode("utf-8-sig"))

    def hash(self):
        sha = hashlib.sha1(self.info_raw)
        if self.audio:
            sha.update(self.read(self.audio))
        for d in self.diffs:
            sha.update(self.read(d["file"]))
            if d.get("light"):
                sha.update(self.read(d["light"]))
        return sha.hexdigest().upper()

    def chart(self, diff, noodle=True):
        data, bpm = self._json(self.read(diff["file"])), float(self.bpm)
        njs = float(diff["njs"] or 0) or 10.0
        get = lambda o, *keys: [float(o.get(k) or 0) for k in keys]
        def moved(o):
            c = (o.get("customData") or o.get("_customData") or {}) if noodle else {}
            looks = lambda v: isinstance(v, dict) and not {k.lstrip("_") for k in v} - LOOKS
            if any(c.get(k) not in (None, False, [], {}) and not looks(c[k]) for k in ODD_NOTE) or c.get("_interactable") is False:
                return (99.0, 99.0, None)
            at = c.get("coordinates", c.get("_position"))
            turn = c.get("_cutDirection") if noodle else None
            if not (isinstance(at, list) and len(at) >= 2) and turn is None:
                return None
            return (float(at[0]) + 2 if isinstance(at, list) and len(at) >= 2 else None,
                    float(at[1]) if isinstance(at, list) and len(at) >= 2 else None, turn)
        bent = []
        def wall(o, t, d, x, w, y, h):
            c = (o.get("customData") or o.get("_customData") or {}) if noodle else {}
            if c.get("uninteractable") or c.get("_fake") or c.get("_interactable") is False:
                return (t, 0, x, w, y, h)
            at, size = c.get("coordinates", c.get("_position")), c.get("size", c.get("_scale"))
            number = lambda v, i: isinstance(v, list) and len(v) > i and isinstance(v[i], (int, float))
            x, y = float(at[0]) + 2 if number(at, 0) else x, float(at[1]) if number(at, 1) else y
            w, h = float(size[0]) if number(size, 0) else w, float(size[1]) if number(size, 1) else h
            if any(c.get(k) for k in ("localRotation", "_localRotation", "worldRotation", "_rotation", "animation", "_animation", "track", "_track")):
                bent.append((c, t, d, x, w, y, h, float(size[2]) * 0.6 if number(size, 2) else None))
                return (t, 0, x, w, y, h)
            return (t, d, x, w, y, h)
        def curve_ends(o):
            c = (o.get("customData") or {}) if noodle else {}
            at = [c.get(k) if isinstance(c.get(k), list) and len(c[k]) >= 2 and None not in c[k][:2] else None for k in ("coordinates", "tailCoordinates")]
            return [(float(p[0]) + 2, float(p[1])) if p else None for p in at]
        ends = None
        arcs, chains = [], []
        notes, walls = [], []

        if "colorNotesData" in data:
            clock = Clock(bpm)
            if self.audio:
                audio = self._json(self.read(self.audio))
                if audio.get("bpmData"):
                    clock = RegionClock(audio)
            for n in data.get("colorNotes", []):
                o = data["colorNotesData"][n.get("i", 0)]
                notes.append((n.get("b", 0), *get(o, "x", "y", "c", "d"), moved(o), float(o.get("a") or 0)))
            for n in data.get("bombNotes", []):
                o = data["bombNotesData"][n.get("i", 0)]
                notes.append((n.get("b", 0), *get(o, "x", "y"), 2, 8, moved(o)))
            head = lambda i: get(data["colorNotesData"][i or 0], "x", "y", "c", "d")
            for a in data.get("arcs", []):
                tail = head(a.get("ti"))
                bend = data["arcsData"][a.get("ai", 0)] if data.get("arcsData") else {}
                arcs.append((*get(a, "hb"), *head(a.get("hi")), *get(a, "tb"), *tail[:2], tail[3], *get(bend, "m", "tm")))
            for c in data.get("chains", []):
                chains.append((*get(c, "hb"), *head(c.get("i")), *get(c, "tb"),
                               *get(data["chainsData"][c.get("ci", 0)], "tx", "ty", "c", "s")))
            for o in data.get("obstacles", []):
                walls.append((o.get("b", 0), *get(data["obstaclesData"][o.get("i", 0)], "d", "x", "w", "y", "h")))
        elif "colorNotes" in data:
            clock = Clock(bpm, [get(e, "b", "m") for e in data.get("bpmEvents", [])])
            notes = [(*get(n, "b", "x", "y", "c", "d"), moved(n), float(n.get("a") or 0)) for n in data["colorNotes"]]
            notes += [(*get(n, "b", "x", "y"), 2, 8, moved(n)) for n in data.get("bombNotes", [])]
            arcs = [get(a, "b", "x", "y", "c", "d", "tb", "tx", "ty", "tc", "mu", "tmu") for a in data.get("sliders", [])]
            chains = [get(c, "b", "x", "y", "c", "d", "tb", "tx", "ty", "sc", "s") for c in data.get("burstSliders", [])]
            ends = [curve_ends(a) for a in data.get("sliders", [])]
            walls = [wall(o, *get(o, "b", "d", "x", "w", "y", "h")) for o in data.get("obstacles", [])]
        elif "_notes" in data:
            clock = Clock(bpm, [get(e, "_time", "_floatValue") for e in data.get("_events", []) if e.get("_type") == 100])
            for n in data["_notes"]:
                t, x, y, kind, d = get(n, "_time", "_lineIndex", "_lineLayer", "_type", "_cutDirection")
                if kind in (0, 1, 3):
                    notes.append((t, x, y, min(kind, 2), 8 if kind == 3 else d, moved(n)))
            for o in data.get("_obstacles", []):
                crouch = o.get("_type") == 1
                t, d, x, w = get(o, "_time", "_duration", "_lineIndex", "_width")
                walls.append(wall(o, t, d, x, w, 2 if crouch else 0, 3 if crouch else 5))
        else:
            raise ValueError("unknown beatmap format")

        precise = lambda v: v / 1000 - 1 if v >= 1000 else v / 1000 + 1 if v <= -1000 else v
        raw = {}
        shown = []
        for note in notes:
            b, x, y, k, d, at = note[:6]
            offset = note[6] if len(note) > 6 else 0.0
            px, py, turn = at if at else (None, None, None)
            px = precise(x) if px is None else px
            py = precise(y) if py is None else py
            fd = d
            if k < 2 and d != 8:
                if turn is not None:
                    fd = free_dir(turn)
                elif 1000 <= d <= 1360:
                    fd = free_dir(1000 - d)
                elif offset and d < 8:
                    fd = free_dir(ROTATION[int(d)] + offset)
            raw[(b, px, py, k, fd)] = (int(x), int(y), 1 if turn is not None and k < 2 and d != 8 else int(d))
            shown.append((b, px, py, k, fd))
        notes = shown
        joined = arcs if ends is None else [(a[0], *(e[0] or a[1:3]), *a[3:6], *(e[1] or a[6:8]), *a[8:]) for a, e in zip(arcs, ends)]
        kinds = scoring_types(notes, joined, chains)
        on = lambda x, y, d: -2 <= x <= 5 and -1.05 <= y <= 4.3 and (d in (0, 1, 2, 3, 4, 5, 6, 7, 8) or FREE <= d < FREE + 3600)
        off_grid = sum(k < 2 and not on(x, y, d) for b, x, y, k, d in notes)
        extra_lanes = sum(k < 2 and on(x, y, d) and (x not in (0, 1, 2, 3) or y not in (0, 1, 2)) for b, x, y, k, d in notes)
        colour = sum(k < 2 for b, x, y, k, d in notes)
        ids = {(clock(b), x, y, k, d): raw[(b, x, y, k, d)] for b, x, y, k, d in notes if raw[(b, x, y, k, d)] != (x, y, d)}
        notes = [(clock(b), x, y, k, d, njs, s, *raw[(b, x, y, k, d)]) for (b, x, y, k, d), s in zip(notes, kinds) if on(x, y, d)]
        walls = [(clock(b), clock(b + d) - clock(b), x * 0.6 - 1.2, w * 0.6, y * 0.6 + 0.1, h * 0.6)
                 for b, d, x, w, y, h in walls if d > 0 and w > 0 and h > 0 and abs(x) < 100 and x < 4 and x + w > 0]
        notes = np.array(sorted(notes), np.float32).reshape(-1, 10)
        links = np.array(sorted(chain_links(chains, clock, njs)), np.float32).reshape(-1, 7)
        timed = lambda rows, width: np.array(sorted((clock(r[0]), *r[1:5], clock(r[5]), *r[6:]) for r in rows if on_grid(r)),
                                             np.float32).reshape(-1, width)
        arcs = timed([a for a in arcs if 0 <= a[8] <= 8 and a[5] > a[0]], 11)
        chains = timed([c for c in chains if c[8] >= 2], 10)
        top = data.get("customData") or data.get("_customData") or {}
        tracks, pieces = Tracks(top, clock), []
        for c, b, d, x, w, y, h, deep in bent:
            on, own = sorted(names(c.get("track", c.get("_track")))), c.get("animation") or c.get("_animation") or {}
            local, around = c.get("localRotation", c.get("_localRotation")), c.get("worldRotation", c.get("_rotation"))
            around = [0, around, 0] if isinstance(around, (int, float)) else around
            plain = not local and not around and not tracks.moves(on, own)
            if d <= 0 or w <= 0 or h <= 0 or set(on) & tracks.child or (plain and not (x < 4 and x + w > 0)):
                continue
            if plain and deep is None:
                walls.append((clock(b), clock(b + d) - clock(b), x * 0.6 - 1.2, w * 0.6, y * 0.6 + 0.1, h * 0.6))
                continue
            speed = float(c.get("noteJumpMovementSpeed", c.get("_noteJumpMovementSpeed")) or njs)
            pieces += follow(tracks, on, own, clock(b), clock(b + d) - clock(b), x - 2, w, y, h, deep, speed, 0.6, local or None, around or None)
        table = lambda rows: np.array(sorted(rows), np.float32).reshape(-1, 6)
        return dict(animated=moves_notes(data, top), seen=table(walls + lanes(pieces)), arcs=arcs, chains=chains, notes=notes[:, :6].copy(), scoring=notes[:, 6].astype(int), file_ids=notes[:, 7:10].astype(int), links=links, walls=table(walls + pieces),
                    song=self.song, mapper=self.mapper, difficulty=diff["name"], mode=diff["mode"], njs=njs, bpm=bpm,
                    jump_offset=float(diff["offset"] or 0), environment=self.environment or "DefaultEnvironment",
                    off_grid=off_grid, colour_notes=colour, extra_lanes=extra_lanes,
                    ids={(round(float(t), 3), float(x), float(y), int(k), int(d)): v for (t, x, y, k, d), v in ids.items()})


def open_folder(folder):
    folder = Path(folder)
    info = next((p.name for p in folder.iterdir() if p.name.lower() == "info.dat"), None)
    if info is None:
        raise FileNotFoundError(f"no Info.dat in {folder}")
    return MapFiles(lambda name: (folder / name).read_bytes(), info)


ODD_NOTE = ("animation", "_animation", "worldRotation", "_rotation", "localRotation", "_localRotation",
            "_fake", "uninteractable")
LOOKS = {"track", "duration", "easing", "repeat", "color", "dissolve", "dissolveArrow"}


def names(t):
    return {t} if isinstance(t, str) else {x for x in t if isinstance(x, str)} if isinstance(t, list) else set()


def moving_tracks(top):
    out = set()
    for e in top.get("customEvents") or top.get("_customEvents") or []:
        kind, d = e.get("t", e.get("_type")), e.get("d", e.get("_data")) or {}
        if kind == "AssignTrackParent":
            out |= names(d.get("childrenTracks", d.get("_childrenTracks")))
        if kind in ("AnimateTrack", "AssignPathAnimation") and {k.lstrip("_") for k in d} - LOOKS:
            out |= names(d.get("track", d.get("_track")))
    return out


def moves_notes(data, top):
    field = lambda o, k: o.get(k, o.get("_" + k))
    used = set()
    for kind in ("colorNotes", "bombNotes", "sliders", "burstSliders", "arcs", "chains",
                 "colorNotesData", "bombNotesData", "arcsData", "chainsData", "_notes", "_sliders"):
        for o in data.get(kind) or []:
            used |= names(field(o.get("customData") or o.get("_customData") or {}, "track"))
    player = any(e.get("t", e.get("_type")) == "AssignPlayerToTrack" for e in top.get("customEvents") or top.get("_customEvents") or [])
    return player or bool(moving_tracks(top) & used)


MODES = ("Standard", "Lawless")


def load_map(folder, difficulty=None, mode="Standard", noodle=True):
    files = open_folder(folder)
    diffs = [d for d in files.diffs if d["mode"] == mode]
    if difficulty:
        diffs = [d for d in diffs if d["name"].lower() == difficulty.lower()]
    if not diffs:
        raise ValueError(f"not found; this map has {[(d['mode'], d['name']) for d in files.diffs]}")
    return dict(files.chart(diffs[-1], noodle), hash=files.hash())


def jump_distance(chart):
    half, beat = 4.0, 60.0 / chart["bpm"]
    while chart["njs"] * beat * half > 17.999:
        half /= 2
    half = max(half + chart["jump_offset"], 0.25)
    return chart["njs"] * beat * half * 2
