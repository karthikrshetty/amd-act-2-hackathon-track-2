"""Orchestrator: read tasks, caption every clip in parallel, and guarantee a
complete results.json before exiting — every task_id gets every requested
style no matter what fails along the way.

Usage: python main.py [input_json] [output_json]   (defaults: /input, /output)
"""

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait

from frames import extract_frames
from vision import describe_video
from captioner import TEXT_MODEL, generate_captions, fallback_caption

# ---------------------------------------------------------------- config ----
INPUT_PATH = "/input/tasks.json"
OUTPUT_PATH = "/output/results.json"
MAX_WORKERS = 4          # clips processed concurrently
GLOBAL_BUDGET = 540      # s; write results and exit by then (10min limit - buffer)
SAFETY_MARGIN = 30       # s reserved for finalize/write inside the budget
PER_CLIP_FLOOR = 90      # s; small batches are never throttled below this
CAPTION_RESERVE = 25     # s of a clip's budget held back for the caption stage
VERBOSE = True           # per-clip timing + descriptions on stderr
# -----------------------------------------------------------------------------

START = time.time()
_lock = threading.Lock()
_results = {}   # task_id -> {style: caption}
_partials = {}  # task_id -> description (for fallbacks)


def log(msg):
    if VERBOSE:
        sys.stderr.write("[%6.1fs] %s\n" % (time.time() - START, msg))
        sys.stderr.flush()


def process_task(task, variant=0, per_clip_budget=180):
    tid = task.get("task_id")
    url = task.get("video_url", "")
    styles = task.get("styles", [])
    t0 = time.time()
    deadline = t0 + per_clip_budget

    frames = extract_frames(url, deadline=deadline - 2 * CAPTION_RESERVE)
    t_frames = time.time() - t0
    log("%s: %d frames extracted in %.1fs" % (tid, len(frames), t_frames))

    # The vision stage may not eat the caption stage's reserved time.
    description = describe_video(frames, deadline=deadline - CAPTION_RESERVE)
    t_desc = time.time() - t0 - t_frames
    if description:
        with _lock:
            _partials[tid] = description
        log("%s: description (%.1fs): %s" % (tid, t_desc, description))
    else:
        log("%s: DESCRIPTION FAILED (%.1fs)" % (tid, t_desc))

    captions, meta = generate_captions(description, styles, variant,
                                       deadline=deadline, return_meta=True)
    with _lock:
        _results[tid] = captions
    if meta["fallback_styles"]:
        log("%s: TEMPLATE FALLBACK for styles %s"
            % (tid, meta["fallback_styles"]))
    elif meta["model"] and meta["model"] != TEXT_MODEL:
        log("%s: captions from BACKUP model %s" % (tid, meta["model"]))
    log("%s: done in %.1fs total (budget %.0fs)"
        % (tid, time.time() - t0, per_clip_budget))


def finalize(tasks, output_path):
    """Fill every gap with fallbacks and write results.json."""
    out = []
    with _lock:
        for task in tasks:
            tid = task.get("task_id")
            styles = task.get("styles", [])
            captions = dict(_results.get(tid, {}))
            for s in styles:
                if s not in captions or not captions[s]:
                    captions[s] = fallback_caption(s, _partials.get(tid))
            out.append({"task_id": tid, "captions": captions})

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    log("wrote %d results to %s" % (len(out), output_path))


def main():
    input_path = sys.argv[1] if len(sys.argv) > 1 else INPUT_PATH
    output_path = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_PATH

    try:
        with open(input_path) as fh:
            tasks = json.load(fh)
    except Exception as exc:
        log("FATAL: cannot read %s: %s" % (input_path, exc))
        sys.stderr.flush()
        os._exit(1)

    # Per-clip budget: the global budget spread over the batch (each worker
    # slot serves len(tasks)/MAX_WORKERS clips), floored so small batches
    # aren't over-throttled and capped by the budget itself.
    n = max(len(tasks), 1)
    per_clip = max(PER_CLIP_FLOOR,
                   (GLOBAL_BUDGET - SAFETY_MARGIN) * MAX_WORKERS / n)
    per_clip = min(per_clip, GLOBAL_BUDGET - SAFETY_MARGIN)
    log("%d tasks, per-clip budget %.0fs" % (len(tasks), per_clip))

    executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)
    futures = [executor.submit(process_task, t, i, per_clip)
               for i, t in enumerate(tasks)]

    remaining = GLOBAL_BUDGET - (time.time() - START)
    done, not_done = wait(futures, timeout=max(remaining, 1))
    if not_done:
        log("global budget hit with %d clips unfinished; filling fallbacks"
            % len(not_done))

    try:
        finalize(tasks, output_path)
    except Exception as exc:
        log("FATAL: cannot write %s: %s" % (output_path, exc))
        sys.stderr.flush()
        os._exit(1)
    # Hard-exit: stuck worker threads or ffmpeg children must not block exit 0.
    sys.stderr.flush()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
