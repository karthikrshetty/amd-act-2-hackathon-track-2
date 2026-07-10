# FourTone

**One clip. Four voices.**

FourTone is a video-captioning agent built for Track 2 of the AMD Hackathon.
Given a batch of video URLs, it watches each clip and writes four captions in
four distinct voices — `formal`, `sarcastic`, `humorous_tech`, and
`humorous_non_tech` — scored by an LLM judge on caption accuracy and style
match.

## Architecture

```
video URL
   │
   ▼
ffmpeg frame sampling ── 6 frames, even-spaced across the full duration,
   │                     fast-seek straight from the URL (no full download,
   │                     matters for 4K), resized to ≤768px JPEG
   ▼
vision description ───── minimax-m3 (multimodal) writes one dense factual
   │                     paragraph; prompts forbid guessing specifics
   │                     (sign language, city, brands) — tentative phrasing
   │                     beats confident hallucination
   ▼
four-style captioning ── glm-5p2, one JSON call for all styles, with
   │                     engineered per-style specs: hard rules + few-shot
   │                     examples for imaginary videos, a rotating sarcasm
   │                     construction (understatement / mock-praise /
   │                     deadpan / rhetorical) so batches never share a
   │                     scaffold, and accuracy rules that pin captions to
   │                     the description's own terms
   ▼
guaranteed-complete output
```

Reliability is layered, and every rung is capped by a **per-clip deadline**
(`max(90s, 510s × workers / n_tasks)`) threaded through every API call and
ffmpeg stage:

- **Captioner ladder**: glm-5p2 ×2 → minimax-m3 (same prompts) → local
  style templates built from the description's gist.
- **Vision ladder**: minimax-m3 ×2 → kimi-k2p6 (whose reasoning-heavy output
  is distilled into a clean paragraph by glm-5p2) → captions fall back to
  templates fed by whatever partial info survived.
- **Frames**: stalled grabs are dropped and survivors kept (a 4-frame
  description beats none); zero-frame extractions retry once.
- **Last line of defense**: a 540s global budget, after which `finalize()`
  fills every remaining `task_id × style` gap and the process hard-exits 0.
  Unreadable input or unwritable output exit non-zero.

The contract: `/input/tasks.json` in, `/output/results.json` out — every
requested style present for every task, always valid JSON, English captions.

## Evaluation

`eval.py` runs the full pipeline on 17 clips (the 3 provided examples, 12
stock clips spanning the announced categories — nature, urban, animals,
people, sports, food, technology — plus two external clips, a 116s NASA
weather feature and rain b-roll, kept as overfitting canaries), then
grades all 68 captions with an LLM judge (glm-5p2, temperature 0) on
**accuracy** (caption vs. the clip's factual description) and **style match**
(caption vs. the style definition), each 0–1 with reasons.

Final score: **0.939 combined** (accuracy 0.925 / style match 0.952).
Iteration was one change at a time with A/B runs on frozen descriptions
(`--reuse-desc`) to separate signal from sampling noise; changes that didn't
beat their control were reverted.

## Setup

Requires Python 3.9+ and **ffmpeg/ffprobe on PATH**.

```sh
pip install -r requirements.txt
echo 'FIREWORKS_API_KEY=fw_...' > .env   # your Fireworks AI key
```

## Run locally

```sh
python3 main.py path/to/tasks.json path/to/results.json
# defaults to /input/tasks.json and /output/results.json when run bare
```

`tasks.json` format:

```json
[{"task_id": "v1", "video_url": "https://...mp4",
  "styles": ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]}]
```

## Docker

```sh
docker buildx build --secret id=fwkey,src=.env \
  --platform linux/amd64 -t <you>/fourtone:latest --load .

docker run --rm \
  -v "$PWD/input":/input:ro -v "$PWD/output":/output \
  <you>/fourtone:latest
```

The harness injects no env vars, so the container is fully self-sufficient.

## Security note

The judging harness injects no environment variables, so the container must
be fully self-sufficient — including its Fireworks API key. This is a known,
deliberate trade-off, mitigated in three ways: the key never appears as
plaintext anywhere in the image or its layer history (`.env` is excluded
from the build context entirely and enters only via a BuildKit secret
mount; every layer, nested tars included, was scanned to verify), which
defeats the automated secret-scrapers that mine public registries; the key
is a dedicated, limited-credits key with access to nothing but inference;
and it is rotated immediately after judging. No secret in this repository
is valid by the time you read this. If you build the image yourself, supply
your own key via `.env` as shown above.
