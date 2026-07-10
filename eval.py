"""Evaluation harness: run the full pipeline on the example + test clips,
grade every caption with an LLM judge (temperature 0), and print a report.

The judge cannot watch the video, so the pipeline's own factual description
serves as the ground-truth proxy; it grades accuracy (caption vs description)
and style_match (caption vs style definition) as strict JSON.

Usage: python3 eval.py
"""

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from frames import extract_frames
from vision import chat_completion, describe_video
from captioner import generate_captions

# ---------------------------------------------------------------- config ----
CLIPS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "tests", "clips.json")
RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "tests", "eval_results.json")
STYLES = ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
PIPELINE_WORKERS = 4
JUDGE_WORKERS = 8
JUDGE_MODEL = "accounts/fireworks/models/glm-5p2"  # strong, clean JSON, not the generator model
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS = 1500  # long descriptions need headroom; 500 truncated JSON
JUDGE_PARSE_ATTEMPTS = 3
FORMAL_WORD_CAP = 40
BOTTOM_N = 5
DESC_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "tests", "desc_cache.json")

EXAMPLE_CLIPS = [
    {"task_id": "e1", "video_url": "https://storage.googleapis.com/amd-hackathon-clips/1860079-uhd_2560_1440_25fps.mp4", "category": "urban"},
    {"task_id": "e2", "video_url": "https://storage.googleapis.com/amd-hackathon-clips/13825391-uhd_3840_2160_30fps.mp4", "category": "animals"},
    {"task_id": "e3", "video_url": "https://storage.googleapis.com/amd-hackathon-clips/3044693-uhd_3840_2160_24fps.mp4", "category": "people"},
]

# Judge-facing style definitions: what each style is, independent of the
# generation prompt's scaffolding.
JUDGE_STYLE_DEFS = {
    "formal": (
        "Professional, objective, factual — like a news agency or documentary "
        "archive caption. Only subjects, actions, setting. No evaluative or "
        "emotional adjectives, no humor, no opinion, no exclamation marks."
    ),
    "sarcastic": (
        "Dry, ironic, lightly mocking without being mean or merely negative. "
        "Should feel effortless and specific to this video — not strained, "
        "formulaic, or built on stock sarcasm phrases."
    ),
    "humorous_tech": (
        "Genuinely funny, with the joke built on technology/programming "
        "culture (bugs, deploys, standups, CPUs, Wi-Fi, AI) applied to "
        "whatever is on screen, while still clearly describing this video."
    ),
    "humorous_non_tech": (
        "Funny via everyday, universal, relatable life humor. Zero technical "
        "jargon or internet/computer references. Still clearly describes "
        "this video."
    ),
}

JUDGE_PROMPT = """\
You are grading one social-media caption for a video. You cannot watch the \
video; the dense factual description below is your ground truth for what the \
video shows.

VIDEO DESCRIPTION (ground truth):
{description}

STYLE REQUESTED: {style}
STYLE DEFINITION: {definition}

CAPTION TO GRADE:
{caption}

Score two dimensions independently:
- accuracy (0.0-1.0): does the caption faithfully reflect this specific \
video's subjects, actions, and setting? Penalize invented details, \
contradictions of the description, and generic content that could sit under \
any video. 1.0 = every claim supported by the description.
- style_match (0.0-1.0): does the caption satisfy the style definition? \
Penalize wrong register, missing humor where required, jargon where banned, \
evaluative language where banned, strained or formulaic delivery.

Return ONLY this JSON object, no other text:
{{"accuracy": <float>, "accuracy_reason": "<one line>", "style_match": \
<float>, "style_reason": "<one line>", "contradicts_setting_or_subject": \
<true|false>, "strained_or_formulaic": <true|false>}}"""
# -----------------------------------------------------------------------------


def run_pipeline_on(clip, variant, desc_cache=None):
    tid = clip["task_id"]
    t0 = time.time()
    if desc_cache and desc_cache.get(tid):
        frames, description = [], desc_cache[tid]
        t1 = t2 = time.time()
    else:
        frames = extract_frames(clip["video_url"])
        t1 = time.time()
        description = describe_video(frames)
        t2 = time.time()
    captions = generate_captions(description, STYLES, variant)
    t3 = time.time()
    return {
        "task_id": tid,
        "category": clip.get("category", "?"),
        "n_frames": len(frames),
        "description": description,
        "captions": captions,
        "timing": {"frames": round(t1 - t0, 1), "describe": round(t2 - t1, 1),
                   "caption": round(t3 - t2, 1), "total": round(t3 - t0, 1)},
    }


def judge_one(item):
    """item: (task_id, style, description, caption) -> grade dict."""
    tid, style, description, caption = item
    grade = {"task_id": tid, "style": style, "caption": caption}
    if not description:
        grade.update(accuracy=None, style_match=None,
                     accuracy_reason="no description produced; not judged",
                     style_reason="", contradicts_setting_or_subject=False,
                     strained_or_formulaic=False)
        return grade
    prompt = JUDGE_PROMPT.format(description=description, style=style,
                                 definition=JUDGE_STYLE_DEFS.get(style, style),
                                 caption=caption)
    data, last_err = None, None
    for _ in range(JUDGE_PARSE_ATTEMPTS):
        out = chat_completion(JUDGE_MODEL,
                              [{"role": "user", "content": prompt}],
                              JUDGE_TEMPERATURE, JUDGE_MAX_TOKENS,
                              json_mode=True)
        try:
            match = re.search(r"\{.*\}", out or "", re.DOTALL)
            candidate = json.loads(match.group(0) if match else out)
            float(candidate["accuracy"]), float(candidate["style_match"])
            data = candidate
            break
        except Exception as exc:
            last_err = exc
    try:
        if data is None:
            raise last_err or ValueError("no judge output")
        grade.update(
            accuracy=float(data["accuracy"]),
            style_match=float(data["style_match"]),
            accuracy_reason=str(data.get("accuracy_reason", "")),
            style_reason=str(data.get("style_reason", "")),
            contradicts_setting_or_subject=bool(
                data.get("contradicts_setting_or_subject", False)),
            strained_or_formulaic=bool(data.get("strained_or_formulaic",
                                                False)),
        )
    except Exception as exc:
        grade.update(accuracy=None, style_match=None,
                     accuracy_reason="judge call failed: %s" % exc,
                     style_reason="", contradicts_setting_or_subject=False,
                     strained_or_formulaic=False)
    return grade


def avg(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else float("nan")


def main():
    with open(CLIPS_PATH) as fh:
        clips = EXAMPLE_CLIPS + json.load(fh)

    # --reuse-desc: fixed descriptions from tests/desc_cache.json, isolating
    # caption-side changes from vision-stage run-to-run variance.
    desc_cache = None
    if "--reuse-desc" in sys.argv:
        with open(DESC_CACHE_PATH) as fh:
            desc_cache = json.load(fh)
        print("(reusing %d cached descriptions)" % len(desc_cache))

    print("=== pipeline: %d clips, %d workers ===" % (len(clips),
                                                      PIPELINE_WORKERS))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=PIPELINE_WORKERS) as pool:
        results = list(pool.map(
            lambda iv: run_pipeline_on(iv[1], iv[0], desc_cache),
            enumerate(clips)))
    pipeline_s = time.time() - t0
    if desc_cache is None:
        with open(DESC_CACHE_PATH, "w") as fh:
            json.dump({r["task_id"]: r["description"] for r in results}, fh,
                      indent=2, ensure_ascii=False)
    for r in results:
        t = r["timing"]
        print("  %s [%s] frames=%d  %.1fs (fr %.1f / desc %.1f / cap %.1f)%s"
              % (r["task_id"], r["category"], r["n_frames"], t["total"],
                 t["frames"], t["describe"], t["caption"],
                 "" if r["description"] else "  DESCRIPTION FAILED"))
    print("pipeline total: %.1fs wall" % pipeline_s)

    print("\n=== judging: %d captions with %s ===" %
          (len(results) * len(STYLES), JUDGE_MODEL.split("/")[-1]))
    t1 = time.time()
    items = [(r["task_id"], s, r["description"], r["captions"][s])
             for r in results for s in STYLES]
    with ThreadPoolExecutor(max_workers=JUDGE_WORKERS) as pool:
        grades = list(pool.map(judge_one, items))
    print("judging total: %.1fs wall" % (time.time() - t1))

    by_key = {(g["task_id"], g["style"]): g for g in grades}

    # ------------------------------------------------------------- report ----
    print("\n=== per-style averages ===")
    print("%-18s %8s %11s %8s" % ("style", "accuracy", "style_match", "both"))
    for s in STYLES:
        gs = [g for g in grades if g["style"] == s]
        a, m = avg([g["accuracy"] for g in gs]), avg([g["style_match"] for g in gs])
        print("%-18s %8.2f %11.2f %8.2f" % (s, a, m, (a + m) / 2))

    print("\n=== per-clip scores (avg over 4 styles) ===")
    for r in results:
        gs = [by_key[(r["task_id"], s)] for s in STYLES]
        a, m = avg([g["accuracy"] for g in gs]), avg([g["style_match"] for g in gs])
        print("  %-4s [%-10s] accuracy=%.2f style=%.2f both=%.2f"
              % (r["task_id"], r["category"], a, m, (a + m) / 2))

    a_all = avg([g["accuracy"] for g in grades])
    m_all = avg([g["style_match"] for g in grades])
    print("\n=== overall ===  accuracy=%.3f  style_match=%.3f  combined=%.3f"
          % (a_all, m_all, (a_all + m_all) / 2))

    scored = [g for g in grades if g["accuracy"] is not None]
    scored.sort(key=lambda g: g["accuracy"] + g["style_match"])
    print("\n=== %d lowest-scoring captions ===" % BOTTOM_N)
    for g in scored[:BOTTOM_N]:
        print("  %s/%s  acc=%.2f style=%.2f" % (g["task_id"], g["style"],
                                                g["accuracy"], g["style_match"]))
        print("    caption: %s" % g["caption"])
        print("    accuracy: %s" % g["accuracy_reason"])
        print("    style:    %s" % g["style_reason"])

    print("\n=== flags ===")
    flagged = False
    for g in grades:
        if g["style"] == "sarcastic" and g["strained_or_formulaic"]:
            flagged = True
            print("  STRAINED SARCASM %s: %s" % (g["task_id"], g["caption"]))
    for r in results:
        cap = r["captions"]["formal"]
        if len(cap.split()) > FORMAL_WORD_CAP:
            flagged = True
            print("  FORMAL >%d WORDS %s (%d): %s"
                  % (FORMAL_WORD_CAP, r["task_id"], len(cap.split()), cap))
    for g in grades:
        if g["contradicts_setting_or_subject"]:
            flagged = True
            print("  CONTRADICTS DESCRIPTION %s/%s: %s"
                  % (g["task_id"], g["style"], g["caption"]))
    if not flagged:
        print("  none")

    print("\npipeline runtime: %.1fs for %d clips (budget: 600s for ~12)"
          % (pipeline_s, len(clips)))

    with open(RESULTS_PATH, "w") as fh:
        json.dump({"results": results, "grades": grades,
                   "pipeline_seconds": round(pipeline_s, 1)}, fh, indent=2,
                  ensure_ascii=False)
    print("full results: %s" % RESULTS_PATH)


if __name__ == "__main__":
    main()
