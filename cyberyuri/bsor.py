import struct

MAGIC = 0x442D3D69
GOOD, BAD, MISS, BOMB = 0, 1, 2, 3
INFO = [("version", "s"), ("gameVersion", "s"), ("timestamp", "s"), ("playerID", "s"), ("playerName", "s"),
        ("platform", "s"), ("trackingSystem", "s"), ("hmd", "s"), ("controller", "s"), ("hash", "s"),
        ("songName", "s"), ("mapper", "s"), ("difficulty", "s"), ("score", "i"), ("mode", "s"),
        ("environment", "s"), ("modifiers", "s"), ("jumpDistance", "f"), ("leftHanded", "?"), ("height", "f"),
        ("startTime", "f"), ("failTime", "f"), ("speed", "f")]
CUT = "<????f3fiff3f3fffff"


def write(path, info, frames, notes, walls=(), heights=()):
    if len(info["platform"].encode("utf-8")) not in (5, 6, 8):
        raise ValueError("platform must be 5, 6 or 8 bytes long, or BeatLeader cannot open the replay")
    out = bytearray(struct.pack("<iB", MAGIC, 1))

    out.append(0)
    for key, kind in INFO:
        if kind == "s":
            raw = str(info[key]).encode("utf-8")
            out += struct.pack("<i", len(raw)) + raw
        else:
            out += struct.pack("<" + kind, info[key])
    out.append(1)
    out += struct.pack("<i", len(frames))
    for t, fps, pose in frames:
        out += struct.pack("<fi21f", t, fps, *pose)
    out.append(2)
    out += struct.pack("<i", len(notes))
    for nid, et, st, kind, cut in notes:
        out += struct.pack("<iffi", nid, et, st, kind)
        if kind in (GOOD, BAD):
            out += struct.pack(CUT, *cut)
    out.append(3)
    out += struct.pack("<i", len(walls))
    for w in walls:
        out += struct.pack("<ifff", *w)
    out.append(4)
    out += struct.pack("<i", len(heights))
    for h in heights:
        out += struct.pack("<ff", *h)
    out.append(5)
    out += struct.pack("<i", 0)
    with open(path, "wb") as f:
        f.write(out)


def read(path):
    with open(path, "rb") as f:
        buf = f.read()
    pos = 0

    def take(fmt):
        nonlocal pos
        vals = struct.unpack_from(fmt, buf, pos)
        pos += struct.calcsize(fmt)
        return vals

    def section(n):
        got = take("<B")[0]
        if got != n:
            raise ValueError(f"expected section {n}, got {got}")

    magic, version = take("<iB")
    if magic != MAGIC or version != 1:
        raise ValueError("not a version 1 bsor file")
    section(0)
    info = {}
    for key, kind in INFO:
        if kind == "s":
            n = take("<i")[0]
            info[key] = buf[pos:pos + n].decode("utf-8", "replace")
            pos += n
        else:
            info[key] = take("<" + kind)[0]
    section(1)
    frames = []
    for _ in range(take("<i")[0]):
        v = take("<fi21f")
        frames.append((v[0], v[1], v[2:]))
    section(2)
    notes = []
    for _ in range(take("<i")[0]):
        v = take("<iffi")
        notes.append((*v, take(CUT) if v[3] in (GOOD, BAD) else None))
    section(3)
    walls = [take("<ifff") for _ in range(take("<i")[0])]
    section(4)
    heights = [take("<ff") for _ in range(take("<i")[0])]
    section(5)
    for _ in range(take("<i")[0]):
        take("<qf")
    return dict(info=info, frames=frames, notes=notes, walls=walls, heights=heights)
