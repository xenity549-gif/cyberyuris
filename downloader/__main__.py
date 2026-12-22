import argparse
import shutil
import sys
from pathlib import Path

from downloader import maps, replays

MB_PER_REPLAY = 0.55
KEEP_FREE_GB = 5


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    have = len(list((out / "replays").glob("*.npz")))
    need = max(0, args.total - have) * MB_PER_REPLAY / 1000
    free = shutil.disk_usage(out).free / 1e9
    print(f"Getting {args.total} replays from the top {args.players} BeatLeader players, then their maps.")
    print(f"Folder: {out.resolve()}")
    print(f"Already here: {have}. Still needs about {need:.1f} GB; {free:.0f} GB free.")
    print("You can stop any time with Ctrl+C and run it again later. It continues where it stopped.\n", flush=True)
    if free < need + KEEP_FREE_GB:
        print(f"Not enough space. Free up some, or pick another drive with --out (it keeps {KEEP_FREE_GB} GB free).")
        return 1
    print("Step 1 of 2: replays", flush=True)
    if not replays.download(out, args.players, args.total, args.workers, min_free_gb=KEEP_FREE_GB):
        print("Stopped. Run it again to continue.")
        return 1
    print("\nStep 2 of 2: maps", flush=True)
    maps.download(out, args.local)
    print("\nAll done. Next: python train.py")
    return 0


def main():
    ap = argparse.ArgumentParser(prog="python -m downloader")
    ap.add_argument("--players", type=int, default=500)
    ap.add_argument("--total", type=int, default=30000)
    ap.add_argument("--out", default="data")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--local", nargs="*", default=[], help="CustomLevels folders to use before downloading maps")
    args = ap.parse_args()
    try:
        code = run(args)
    except KeyboardInterrupt:
        print("\nStopped. Run it again to continue.")
        code = 1
    except Exception as e:
        print(f"\nSomething went wrong: {type(e).__name__}: {e}\nCheck your internet connection and run it again to continue.")
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()
