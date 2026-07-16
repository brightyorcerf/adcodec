"""Ingest: media + labels -> frames on disk. Tiered fallback, degrades never fails.

T1: yt-dlp video -> frames at 1 fps (cap 30) + view/like counts
T2: yt-dlp thumbnail only (single frame) + view/like counts
T3: local static ad images (Pitt-style corpus) with zero labels

Downstream sees only the Ad dataclass; it never knows the tier.
"""
import csv
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
DATA = ROOT / "data"
FRAMES = DATA / "frames"
LABELS_CSV = DATA / "labels.csv"
FRAMES.mkdir(parents=True, exist_ok=True)

MAX_FRAMES = 30


@dataclass
class Ad:
    id: str
    brand: str                       # = channel/source. LOBO group key.
    frames: np.ndarray | None = None  # (N,512) after encode; N may be 1
    frame_paths: list[str] = field(default_factory=list)
    views: int = 0
    likes: int = 0                   # -1 = like count hidden (distinct from a real 0)

    @property
    def y(self) -> float:
        return max(self.likes, 0) / max(self.views, 1)


# ---------- tier 1/2: yt-dlp ----------

def _ytdlp_meta(url: str) -> dict | None:
    try:
        out = subprocess.run(
            [sys.executable, "-m", "yt_dlp", "--no-warnings", "--skip-download", "-J", url],
            capture_output=True, text=True, timeout=60,
        )
        if out.returncode != 0:
            return None
        return json.loads(out.stdout)
    except Exception:
        return None


def _sample_frames(video_path: Path, out_dir: Path) -> list[str]:
    """1 fps, cap MAX_FRAMES."""
    import math

    import cv2
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not math.isfinite(fps):
        fps = 25
    step = max(int(round(fps)), 1)
    paths, i, kept = [], 0, 0
    while kept < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            p = out_dir / f"{kept:03d}.jpg"
            cv2.imwrite(str(p), frame)
            paths.append(str(p))
            kept += 1
        i += 1
    cap.release()
    return paths


def ingest_video(item_id: str, brand: str, url: str, thumbnail_only: bool = False) -> Ad | None:
    """T1 (video frames) with T2 (thumbnail) fallback. Returns None only if both fail."""
    out_dir = FRAMES / item_id
    stale = out_dir / "video.mp4"
    if stale.exists():  # interrupted run: partial frames are untrustworthy
        stale.unlink()
        for p in out_dir.glob("*.jpg"):
            p.unlink()
    existing = sorted(out_dir.glob("*.jpg"))
    meta = _ytdlp_meta(url)
    views = int((meta or {}).get("view_count") or 0)
    raw_likes = (meta or {}).get("like_count")
    likes = int(raw_likes) if raw_likes is not None else -1  # -1 = hidden, not zero

    if existing:
        return Ad(item_id, brand, frame_paths=[str(p) for p in existing], views=views, likes=likes)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not thumbnail_only:
        try:
            video_path = out_dir / "video.mp4"
            r = subprocess.run(
                [sys.executable, "-m", "yt_dlp", "--no-warnings", "-f", "worst[ext=mp4]/worst",
                 "-o", str(video_path), url],
                capture_output=True, text=True, timeout=180,
            )
            if r.returncode == 0 and video_path.exists():
                try:
                    paths = _sample_frames(video_path, out_dir)
                finally:
                    video_path.unlink(missing_ok=True)  # keep only frames
                if paths:
                    return Ad(item_id, brand, frame_paths=paths, views=views, likes=likes)
        except Exception:
            pass

    # T2: thumbnail only
    try:
        subprocess.run(
            [sys.executable, "-m", "yt_dlp", "--no-warnings", "--skip-download",
             "--write-thumbnail", "-o", str(out_dir / "thumb"), url],
            capture_output=True, text=True, timeout=60,
        )
        raw = [p for p in out_dir.glob("thumb.*") if p.suffix != ".jpg"]
        if raw:  # yt-dlp delivers webp/png; jpg conversion needs ffmpeg, so use PIL
            from PIL import Image
            Image.open(raw[0]).convert("RGB").save(out_dir / "thumb.jpg")
            raw[0].unlink()
        thumbs = sorted(out_dir.glob("thumb*.jpg"))
        if thumbs:
            return Ad(item_id, brand, frame_paths=[str(thumbs[0])], views=views, likes=likes)
    except Exception:
        pass
    return None


# ---------- tier 3: local static images ----------

def ingest_local_images(image_dir: Path) -> list[Ad]:
    """Static ad images; brand = parent dir name. Labels unavailable -> 0."""
    ads = []
    for p in sorted(image_dir.rglob("*")):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            ads.append(Ad(id=p.stem, brand=p.parent.name, frame_paths=[str(p)]))
    return ads


# ---------- corpus + persistence ----------

def save_labels(ads: list[Ad]):
    with open(LABELS_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "brand", "views", "likes", "n_frames"])
        for a in ads:
            w.writerow([a.id, a.brand, a.views, a.likes, len(a.frame_paths)])


def load_labels() -> list[Ad]:
    ads = []
    with open(LABELS_CSV) as f:
        for row in csv.DictReader(f):
            fp = sorted(str(p) for p in (FRAMES / row["id"]).glob("*.jpg"))
            ads.append(Ad(row["id"], row["brand"], frame_paths=fp,
                          views=int(row["views"]), likes=int(row["likes"])))
    return [a for a in ads if a.frame_paths]


def build_corpus(channels: dict[str, str], per_channel: int = 15,
                 thumbnail_only: bool = False, limit: int | None = None) -> list[Ad]:
    """channels: {brand: channel_or_playlist_url}. Uses yt-dlp flat listing."""
    ads = []
    for brand, url in channels.items():
        try:
            out = subprocess.run(
                [sys.executable, "-m", "yt_dlp", "--no-warnings", "--flat-playlist", "-J",
                 "--playlist-end", str(per_channel), url],
                capture_output=True, text=True, timeout=120,
            )
            entries = json.loads(out.stdout).get("entries") or []
        except Exception:
            entries = []
        if not entries:
            print(f"  [{brand}] WARNING: channel listing failed, brand skipped")
        for e in entries:
            vid = e.get("id")
            if not vid:
                continue
            ad = ingest_video(f"{brand}_{vid}", brand,
                              f"https://www.youtube.com/watch?v={vid}",
                              thumbnail_only=thumbnail_only)
            if ad:
                ads.append(ad)
                print(f"  [{brand}] {vid}: {len(ad.frame_paths)} frames, "
                      f"views={ad.views} likes={ad.likes}")
            if limit and len(ads) >= limit:
                save_labels(ads)
                return ads
        save_labels(ads)  # per-channel checkpoint: a crash loses at most one brand
    save_labels(ads)
    return ads
