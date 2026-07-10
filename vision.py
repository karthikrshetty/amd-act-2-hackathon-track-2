"""Vision stage: send sampled frames to a multimodal model on Fireworks and
get back one dense, factual description of the whole clip.

Also hosts the shared Fireworks chat-completions client used by captioner.py.
"""

import json
import os
import re
import time

import requests

# ---------------------------------------------------------------- config ----
API_URL = "https://api.fireworks.ai/inference/v1/chat/completions"
VISION_MODEL = "accounts/fireworks/models/minimax-m3"
# Backup vision: kimi-k2p6 is the only other multimodal model on this key,
# but it leaks verbose reasoning into content, so its output is distilled
# into a clean description by the text model before use.
BACKUP_VISION_MODEL = "accounts/fireworks/models/kimi-k2p6"
DISTILL_MODEL = "accounts/fireworks/models/glm-5p2"
TEMPERATURE = 0.2
MAX_TOKENS = 2500  # minimax-m3 is a reasoning model; thinking tokens count too
REQUEST_TIMEOUT = 75     # s per API call
RETRIES = 2              # attempts per call
MIN_CALL_TIMEOUT = 8     # s; skip a call rather than start it with less

DESCRIBE_PROMPT = """\
These images are frames sampled at even intervals across a single short video \
clip, shown in chronological order. Describe the VIDEO as a whole (not frame \
by frame) in one dense, factual paragraph of 150-250 words. Cover: the main \
subject(s) and their appearance; what they are doing and how the action \
progresses from start to end; the setting; apparent camera work (static, \
panning, tracking, handheld, aerial, time-lapse); dominant colors and \
lighting; time of day and weather if visible; the overall mood; and anything \
notable, surprising, or unusual.

Accuracy rules — this description is the sole source for downstream captions, \
so a wrong detail is worse than a missing one:
- State only what is CLEARLY visible in the pixels.
- Phrase uncertain details tentatively: "what appears to be a garden", \
"signage in an East Asian script", "a bird, possibly a gull".
- NEVER guess specifics you cannot verify visually: the language of signs, \
the exact city or country, brand or product names, species or breed beyond \
the obvious, or anyone's profession or identity.
- Do not mention "frames" or "images"."""
# -----------------------------------------------------------------------------


def _load_key():
    """API key resolution: env var, then .env next to this file, then the
    obfuscated _key module baked in at docker build time.

    The container path is _key.py (no env vars are injected by the harness,
    and shipping a plaintext .env in image layers feeds Docker Hub secret
    scrapers). The XOR+base64 blob only defeats automated scanners — key
    rotation after judging is still required.
    """
    key = os.environ.get("FIREWORKS_API_KEY")
    if key:
        return key
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    try:
        with open(env_path) as fh:
            for line in fh:
                line = line.strip()
                if line.startswith("FIREWORKS_API_KEY"):
                    return line.split("=", 1)[1].strip().strip("'\"")
    except OSError:
        pass
    try:
        import base64
        from _key import K
        return bytes(b ^ 0x5A for b in base64.b64decode(K)).decode()
    except Exception:
        pass
    return "PASTE_FIREWORKS_KEY_HERE"


FIREWORKS_API_KEY = _load_key()


def _remaining(deadline):
    return None if deadline is None else deadline - time.time()


def chat_completion(model, messages, temperature, max_tokens, json_mode=False,
                    timeout=REQUEST_TIMEOUT, deadline=None):
    """One Fireworks chat call with retries. Returns content str, or None.

    `deadline` (absolute time.time() value) caps each attempt's timeout and
    skips attempts that no longer fit, so a slow model cannot drag a clip
    past its per-clip budget.
    """
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    headers = {
        "Authorization": "Bearer " + FIREWORKS_API_KEY,
        "Content-Type": "application/json",
    }
    for _ in range(RETRIES):
        attempt_timeout = timeout
        rem = _remaining(deadline)
        if rem is not None:
            if rem < MIN_CALL_TIMEOUT:
                return None
            attempt_timeout = min(timeout, rem)
        try:
            resp = requests.post(API_URL, json=payload, headers=headers,
                                 timeout=attempt_timeout)
            if resp.status_code != 200:
                continue
            content = resp.json()["choices"][0]["message"]["content"]
            if content:
                return content
        except Exception:
            continue
    return None


DISTILL_PROMPT = """\
The text below is a vision model's raw working notes about a short video. \
Rewrite it as ONE dense factual paragraph of 150-250 words describing the \
video (subjects, actions and their progression, setting, camera work, colors, \
lighting, mood). Keep only facts stated in the notes; drop all meta-language \
about frames, analysis, or the user. Respond with ONLY a JSON object having \
one key, "description", whose value is your rewritten paragraph.

NOTES:
"""


def describe_video(frames_b64, deadline=None):
    """Return a factual description of the clip from its frames, or None.

    Primary vision model with retries; on total failure, falls back to the
    backup vision model, whose reasoning-laden output is distilled into a
    clean paragraph by the text model. Returns None only if everything fails.
    """
    if not frames_b64:
        return None
    content = [{"type": "text", "text": DESCRIBE_PROMPT}]
    for f in frames_b64:
        content.append({
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + f},
        })
    messages = [{"role": "user", "content": content}]
    out = chat_completion(VISION_MODEL, messages, TEMPERATURE, MAX_TOKENS,
                          deadline=deadline)
    if out:
        return out.strip()

    rem = _remaining(deadline)
    if rem is not None and rem < 2 * MIN_CALL_TIMEOUT:
        return None
    raw = chat_completion(BACKUP_VISION_MODEL, messages, TEMPERATURE, 4000,
                          deadline=deadline)
    if not raw:
        return None
    distilled = chat_completion(
        DISTILL_MODEL,
        [{"role": "user", "content": DISTILL_PROMPT + raw}],
        TEMPERATURE, 800, json_mode=True, deadline=deadline)
    try:
        # The distill model may prepend planning text; take the JSON object.
        match = re.search(r'\{\s*"description"\s*:.*\}', distilled, re.DOTALL)
        text = json.loads(match.group(0) if match else distilled)["description"]
        return text.strip() or None
    except Exception:
        return None
