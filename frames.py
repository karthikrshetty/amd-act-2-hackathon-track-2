"""Frame extraction: sample N evenly-spaced frames from a video URL via ffmpeg.

Reads directly from the URL with per-frame fast seeks (-ss before -i), so only
small byte ranges around each seek point are downloaded — no full-video
download, which matters for 4K clips.
"""

import base64
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

# ---------------------------------------------------------------- config ----
FRAME_COUNT = 6          # frames sampled evenly across the clip
MAX_DIM = 768            # longest side after resize (px)
JPEG_QUALITY = 4         # ffmpeg -q:v, 2 (best) .. 31 (worst)
FFPROBE_TIMEOUT = 20     # s, duration probe
FFMPEG_TIMEOUT = 35      # s, per single-frame grab
FALLBACK_DURATION = 45.0  # s, assumed if ffprobe fails (clips are 30s-2min)
GRAB_PARALLELISM = 3     # concurrent ffmpeg processes per clip
# -----------------------------------------------------------------------------


def probe_duration(url):
    """Return clip duration in seconds, or None on failure."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json", url,
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=FFPROBE_TIMEOUT)
        return float(json.loads(out.stdout)["format"]["duration"])
    except Exception:
        return None


def grab_frame(url, t):
    """Grab one resized JPEG frame at timestamp t. Returns base64 str or None."""
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", "%.3f" % t,
        "-i", url,
        "-frames:v", "1",
        "-vf", "scale=w=%d:h=%d:force_original_aspect_ratio=decrease" % (MAX_DIM, MAX_DIM),
        "-q:v", str(JPEG_QUALITY),
        "-f", "image2pipe", "-vcodec", "mjpeg", "-",
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=FFMPEG_TIMEOUT)
        if out.returncode != 0 or not out.stdout:
            return None
        return base64.b64encode(out.stdout).decode("ascii")
    except Exception:
        return None


EXTRACT_ATTEMPTS = 2     # full-extraction retries when zero frames succeed


def extract_frames(url, n=FRAME_COUNT, deadline=None):
    """Return a list of base64 JPEG frames sampled evenly across the clip.

    Frames are centered in n equal buckets ((i + 0.5)/n of the duration), so
    both 30s and 2min clips get coverage across their full length. Failed or
    stalled grabs are dropped and the successful ones kept (a 4-frame
    description beats none); if NO frame succeeds the whole extraction is
    retried once, unless `deadline` (absolute time) has passed. An empty
    list means the clip is unreadable.
    """
    for attempt in range(EXTRACT_ATTEMPTS):
        if attempt and deadline is not None and time.time() > deadline:
            break
        duration = probe_duration(url) or FALLBACK_DURATION
        timestamps = [duration * (i + 0.5) / n for i in range(n)]

        with ThreadPoolExecutor(max_workers=GRAB_PARALLELISM) as pool:
            frames = list(pool.map(lambda t: grab_frame(url, t), timestamps))

        frames = [f for f in frames if f]
        if frames:
            return frames
    return []
