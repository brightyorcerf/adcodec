"""Warm the embedding cache while ingest is still running: embed any completed
frame dirs (no video.mp4 in progress) that aren't cached yet. Safe to re-run."""
import time
from pathlib import Path

import encode
import ingest


def sweep() -> int:
    done = 0
    for d in sorted(ingest.FRAMES.iterdir()):
        if not d.is_dir() or (d / "video.mp4").exists():
            continue
        frames = sorted(str(p) for p in d.glob("*.jpg"))
        if frames and not (encode.CACHE_DIR / f"{d.name}.npy").exists():
            encode.embed_item(d.name, frames)
            done += 1
    return done


if __name__ == "__main__":
    idle = 0
    while idle < 5:
        n = sweep()
        print(f"embedded {n} items", flush=True)
        idle = idle + 1 if n == 0 else 0
        time.sleep(30)
    print("cache warm")
