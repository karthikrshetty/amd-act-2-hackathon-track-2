"""Caption stage: turn one factual video description into all requested
styled captions with a single text-model call, plus local fallbacks that
guarantee every style gets a caption.

The LLM-judge scores (1) accuracy to video content and (2) style match, so
each style spec pairs hard rules with few-shot examples written for imaginary
videos, and every caption is required to anchor on specific visible content.
"""

import json
import re
import zlib

from vision import chat_completion

# ---------------------------------------------------------------- config ----
TEXT_MODEL = "accounts/fireworks/models/glm-5p2"
BACKUP_TEXT_MODEL = "accounts/fireworks/models/minimax-m3"  # B-model: a real caption beats a template
TEMPERATURE = 0.7
MAX_TOKENS = 2000  # minimax-m3 is a reasoning model; thinking tokens count too
CAPTION_RETRIES = 2      # primary-model attempts before trying the backup

# Per-style spec: hard rules + few-shot examples for IMAGINARY videos (so the
# model copies the register, never the content).
STYLE_SPECS = {
    "formal": {
        "rules": (
            "Professional, objective, factual — the register a news agency or "
            "documentary archive would use. Exactly ONE sentence of 25-35 "
            "words reporting only subjects, actions, and setting; pick the "
            "most important details rather than listing everything. ZERO "
            "evaluative or emotional adjectives (no 'beautiful', 'adorable', "
            "'stunning', 'charming', 'impressive'). No humor, no opinion, no "
            "exclamation marks, no second person."
        ),
        "examples": [
            "(dog chasing its tail) A medium-sized brown dog turns in rapid "
            "circles pursuing its tail on a residential lawn, pausing twice "
            "before resuming.",
            "(rain on a city street) Pedestrians carrying umbrellas cross a "
            "rain-covered city street at dusk while vehicle headlights "
            "reflect off the wet asphalt.",
            "(child building a sandcastle) A child in a striped swimsuit "
            "packs wet sand into a bucket and stacks towers on a beach as "
            "waves break in the background.",
        ],
    },
    "sarcastic": {
        "rules": (
            "Dry, ironic, lightly mocking — never mean-spirited and never "
            "merely negative. The irony must target something specific that "
            "is visible in THIS video. Begin the caption with the scene or "
            "subject itself, and let the irony come entirely from framing "
            "and word choice — the flat register of the examples — rather "
            "than from interjections or hyperbolic adverbs and adjectives. "
            "Build the sentence as the construction requested below."
        ),
        "examples": [
            "(understatement — dog chasing its tail) Another gripping "
            "episode of a dog very nearly catching the one thing attached "
            "to him.",
            "(mock-praise — rain on a city street) Tremendous work by "
            "everyone's umbrellas tonight, keeping precisely nothing below "
            "the knees dry.",
            "(rhetorical question — cat sitting on a laptop) The cat chose "
            "the warm laptop over the sixty-dollar bed beside it — who "
            "among us could have foreseen this?",
        ],
    },
    "humorous_tech": {
        "rules": (
            "Genuinely funny, and the joke MUST use technology/programming "
            "culture — bugs, deploys, standups, merge conflicts, CPUs, "
            "Wi-Fi, AI, loading bars — even when the video has nothing to do "
            "with tech. The humor comes from applying tech framing to "
            "whatever is actually on screen, so the caption must still "
            "clearly describe this specific video."
        ),
        "examples": [
            "(dog chasing its tail) This dog has been stuck in the same "
            "infinite loop for a solid thirty seconds and, like most of my "
            "code, shows zero sign of a break condition.",
            "(rain on a city street) The city is downloading weather at full "
            "bandwidth and every pedestrian is just buffering under an "
            "umbrella until it finishes.",
            "(child building a sandcastle) Junior dev ships her first "
            "sandcastle to production knowing full well the tide runs a "
            "scheduled teardown at 6 p.m.",
        ],
    },
    "humorous_non_tech": {
        "rules": (
            "Funny for absolutely anyone: everyday, universal, relatable "
            "life humor — chores, snacks, naps, in-laws, Mondays, weather. "
            "ZERO technical jargon: no computers, apps, Wi-Fi, phones, or "
            "internet-culture references. Must still clearly describe this "
            "specific video."
        ),
        "examples": [
            "(dog chasing its tail) He's been after that tail all morning — "
            "easily the most commitment anyone in this house has shown to a "
            "personal goal this year.",
            "(rain on a city street) Everyone out here speed-walking like "
            "they didn't ignore the forecast this morning and won't ignore "
            "it again tomorrow.",
            "(child building a sandcastle) She's put more care into this "
            "sandcastle than I put into my last three home repairs, and hers "
            "doesn't even need to survive the week.",
        ],
    },
}
GENERIC_RULES = ("Write the caption in a '{style}' style, interpreting the "
                 "style name plainly, while clearly describing this specific "
                 "video.")

# Sarcasm varies its construction per clip (picked by description hash) so a
# batch of clips never shares an opening or shape.
SARCASTIC_CONSTRUCTIONS = [
    "understatement (deliberately undersell what is happening)",
    "mock-praise (over-the-top fake admiration for something mundane)",
    "deadpan observation (flat, matter-of-fact delivery of the absurd part)",
    "a rhetorical question (dry, as if the outcome were ever in doubt)",
]

PROMPT_TEMPLATE = """\
You write social-media captions for videos. Below is a factual description of \
one video, followed by style specifications. Write exactly one caption per \
requested style.

Hard requirements, checked by a judge:
1. ACCURACY: every caption must reference SPECIFIC visible content from the \
description (the actual subject, action, or setting detail). A generic joke \
that could sit under any video fails, no matter how funny. Use the \
description's own terms for setting and subjects — do not substitute \
near-synonyms that change the scene (e.g. if the description says garden, do \
not write forest).
2. STYLE MATCH: follow each style's rules exactly. The example captions are \
for imaginary, unrelated videos — imitate their register and shape, never \
their content.
3. Each caption is 1-2 sentences and MUST total under 40 words — a formal \
caption is a tight single caption, not a two-sentence archive summary.
4. The four captions must be clearly distinct from one another in tone; do \
not reuse a joke or phrasing across styles, and when the description offers \
several concrete details, different styles should anchor on different ones.

VIDEO DESCRIPTION:
{description}

STYLE SPECIFICATIONS:
{style_specs}

Respond with ONLY a JSON object mapping each style name to its caption \
string, e.g. {{"formal": "...", "sarcastic": "..."}}. No other keys, no \
markdown."""
# -----------------------------------------------------------------------------


def _gist(description, max_words=16):
    """First-sentence gist of a description, for fallback captions."""
    if not description:
        return "a scene unfolding over the course of the clip"
    first = re.split(r"(?<=[.!?])\s", description.strip())[0]
    words = first.rstrip(".!?").split()
    g = " ".join(words[:max_words])
    return g[0].lower() + g[1:] if g else "a scene unfolding in the clip"


def fallback_caption(style, description=None):
    """Local, no-API caption: generic but plausible for the style."""
    g = _gist(description)
    templates = {
        "formal": "This clip documents {g}.",
        "sarcastic": "An entire video dedicated to {g}. Cinema has peaked.",
        "humorous_tech": "Me watching {g} instead of fixing the bug I created three sprints ago.",
        "humorous_non_tech": "Just {g} — honestly more productive than my entire weekend.",
    }
    template = templates.get(style, "A video showing {g}.")
    return template.format(g=g)


def _style_spec_block(style, description, variant=None):
    """Render one style's rules + examples for the prompt.

    `variant` (the task's index in the batch) round-robins the sarcastic
    construction so a batch of clips never shares one; falls back to a
    description hash when no index is available.
    """
    spec = STYLE_SPECS.get(style)
    if spec is None:
        return '- "%s": %s' % (style, GENERIC_RULES.format(style=style))
    rules = spec["rules"]
    if style == "sarcastic":
        if variant is None:
            variant = zlib.crc32(description.encode())
        pick = variant % len(SARCASTIC_CONSTRUCTIONS)
        rules += (" For THIS video, build the caption primarily as %s."
                  % SARCASTIC_CONSTRUCTIONS[pick])
    lines = ['- "%s": %s' % (style, rules), "  Examples (imaginary videos):"]
    for ex in spec["examples"]:
        lines.append("    * %s" % ex)
    return "\n".join(lines)


def generate_captions(description, styles, variant=None, deadline=None,
                      return_meta=False):
    """Return {style: caption} covering every requested style, always.

    One text-model call asks for all styles as JSON. Failure ladder: primary
    model (CAPTION_RETRIES attempts) -> backup model (one attempt) -> local
    template fallbacks for whatever is still missing. `deadline` (absolute
    time) makes each rung skip rather than overrun the clip's budget.

    With return_meta=True, also returns {"model": <model that completed the
    set, or None>, "fallback_styles": [styles filled from templates]}.
    """
    captions = {}
    meta = {"model": None, "fallback_styles": []}
    if description:
        specs = [_style_spec_block(s, description, variant) for s in styles]
        prompt = PROMPT_TEMPLATE.format(description=description,
                                        style_specs="\n".join(specs))
        messages = [{"role": "user", "content": prompt}]
        attempts = [TEXT_MODEL] * CAPTION_RETRIES + [BACKUP_TEXT_MODEL]
        for model in attempts:
            out = chat_completion(model, messages, TEMPERATURE, MAX_TOKENS,
                                  json_mode=True, deadline=deadline)
            if not out:
                continue
            try:
                # Tolerate stray text/markdown fences around the JSON object.
                match = re.search(r"\{.*\}", out, re.DOTALL)
                data = json.loads(match.group(0) if match else out)
            except Exception:
                continue
            for s in styles:
                val = data.get(s)
                if isinstance(val, str) and val.strip():
                    captions[s] = val.strip()
            if all(s in captions for s in styles):
                meta["model"] = model
                break

    for s in styles:
        if s not in captions:
            captions[s] = fallback_caption(s, description)
            meta["fallback_styles"].append(s)
    return (captions, meta) if return_meta else captions
