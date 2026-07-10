# FourTone — Track 2 video captioning agent.
# The harness injects NO env vars, so the Fireworks key must ship in the
# image. It arrives via a BuildKit secret mount (never enters the build
# context or any layer) and is baked as an obfuscated _key.py: the final
# image contains no .env and no plaintext key, defeating automated registry
# secret-scrapers. The key is limited-credits and rotated after judging.
#
# Build:
#   docker buildx build --secret id=fwkey,src=.env \
#     --platform linux/amd64 -t karthikrshetty5/fourtone:latest --load .

FROM python:3.11-slim AS keygen
WORKDIR /gen
RUN --mount=type=secret,id=fwkey python - <<'PY'
import base64
key = ""
for line in open("/run/secrets/fwkey"):
    line = line.strip()
    if line.startswith("FIREWORKS_API_KEY"):
        key = line.split("=", 1)[1].strip().strip("'\"")
assert key, "secret fwkey must contain FIREWORKS_API_KEY=..."
blob = base64.b64encode(bytes(b ^ 0x5A for b in key.encode())).decode()
open("_key.py", "w").write("K = %r\n" % blob)
PY

FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Runtime files only — no tests, no eval harness, no .env.
COPY main.py frames.py vision.py captioner.py ./
COPY --from=keygen /gen/_key.py .

ENTRYPOINT ["python", "main.py"]
