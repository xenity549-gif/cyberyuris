import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cyberyuri import bsor
from cyberyuri.maps import jump_distance, load_map
from cyberyuri.model import load_model
from cyberyuri.motion import HZ, chart_hazards, conditions

SPEED = {"": 1.0, "SS": 0.85, "FS": 1.2, "SF": 1.5}
HEIGHT = 1.75


def look_quats(fwd, up):
    length = lambda v: np.sqrt((v * v).sum(-1, keepdims=True))
    f = fwd / length(fwd)
    r = np.cross(up, f)
    r /= length(r)
    u = np.cross(f, r)
    m = np.stack([r, u, f], -1)
    half = lambda a, b, c, up, down: np.sqrt(np.maximum(0, 1 + a * m[..., 0, 0] + b * m[..., 1, 1] + c * m[..., 2, 2])) / 2 * np.where(up >= down, 1, -1)
    q = np.stack([half(1, -1, -1, m[..., 2, 1], m[..., 1, 2]), half(-1, 1, -1, m[..., 0, 2], m[..., 2, 0]),
                  half(-1, -1, 1, m[..., 1, 0], m[..., 0, 1]), half(1, 1, 1, 0, 0)], -1)
    return q / length(q)


def speed_up(chart, speed):
    c = dict(chart, speed=speed, njs=chart["njs"] * speed)
    for key, when in (("notes", [0]), ("links", [0]), ("walls", [0, 1]), ("seen", [0, 1]), ("arcs", [0, 5]), ("chains", [0, 5])):
        c[key] = chart[key].copy()
        c[key][:, when] /= speed
    c["notes"][:, 5] *= speed
    c["links"][:, 4] *= speed
    return c


def play(model, chart, device, steps, temperature, seed, acc, speed):
    chart = speed_up(chart, speed)
    notes = chart["notes"][chart["notes"][:, 3] < 2]
    end = max([notes[-1, 0], *chart["links"][-1:, 0]])
    times = np.arange(int((end + 1.5) * HZ), dtype=np.float32) / HZ
    hazards = chart_hazards(chart["notes"], chart["seen"], (chart["arcs"], chart["chains"]))
    cond = torch.from_numpy(conditions(notes, hazards, times, chart["njs"], HEIGHT, acc)).float()[None].to(device)
    m = model.generate(cond, steps, temperature, seed)[0].cpu().numpy().astype(float).reshape(-1, 3, 3, 3)
    pose = np.concatenate([m[:, :, 0], look_quats(m[:, :, 1], m[:, :, 2])], -1).reshape(len(m), 21).tolist()
    return [(float(t) * speed, HZ, p) for t, p in zip(times, pose)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map", help="map folder")
    ap.add_argument("--difficulty", help="default: hardest")
    ap.add_argument("--mode", default="Standard", choices=["Standard", "Lawless"])
    ap.add_argument("--checkpoint", default="runs/main/latest.pt")
    ap.add_argument("--name", default="Replay Bot")
    ap.add_argument("--out")
    ap.add_argument("--steps", type=int, default=10, help="flow steps per window")
    ap.add_argument("--temperature", type=float, default=0.2, help="0 = same run every time, 1 = most variety")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--modifier", choices=list(SPEED), default="")
    ap.add_argument("--acc", type=float, default=0.98, help="accuracy the bot is told to play at")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.checkpoint, dev)
    chart = load_map(args.map, args.difficulty, args.mode)
    if chart["animated"]:
        sys.exit("this difficulty moves notes with Noodle Extensions animations, which is not supported")
    if chart["off_grid"] > 0.02 * chart["colour_notes"] or not len(chart["notes"]):
        sys.exit(f"{chart['off_grid']} of {chart['colour_notes']} notes are somewhere the bot can't play them")
    frames = play(model, chart, dev, args.steps, args.temperature, args.seed, args.acc, SPEED[args.modifier])
    info = dict(version="0.3.0", gameVersion="1.40.8", timestamp=int(time.time()), playerID="0", playerName=args.name,
                platform="ai-bot", trackingSystem="simulated", hmd="simulated", controller="simulated", hash=chart["hash"],
                songName=chart["song"], mapper=chart["mapper"], difficulty=chart["difficulty"], score=0, mode=chart["mode"],
                environment=chart["environment"], modifiers=args.modifier, jumpDistance=jump_distance(chart), leftHanded=False,
                height=HEIGHT, startTime=0.0, failTime=0.0, speed=0.0)
    safe = re.sub(r"[^\w\- ]", "", chart["song"]).strip() or "replay"
    out = Path(args.out or f"replays/{safe}-{chart['difficulty']}.bsor")
    out.parent.mkdir(parents=True, exist_ok=True)
    bsor.write(out, info, frames, [])
    print(f"saved {out}: {len(frames)} frames of movement")


if __name__ == "__main__":
    main()
