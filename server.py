#!/usr/bin/env python3
"""Silero TTS v5_6_ru as an OpenAI-compatible sidecar (POST /v1/audio/speech).

Third TTS backend beside edge_tts (:5050) and coqui (:5051/:5052). Same
request contract, so the gateway can switch between the three at runtime
(POST /api/tts/backends/{name} in main.py). `voice` is one of the model's
built-in speakers; `model` is accepted for contract compatibility and logged
only; `speed` is ACCEPTED AND IGNORED — silero has no rate control, and
faking it by resampling would pitch-shift the voice.

Model: v5_6_ru (auto-stress + homographs + questions + emphasis, 48 kHz,
speakers aidar/baya/kseniya/xenia/eugene), loaded ONCE at import time and
warmed with one full synthesis before the port opens — a warm-up request
pays nothing, and the listener never answers half-loaded.

Yo restoration (yo_restore.py, copied from the coqui service) and digits-to-words
(num2ru.py — silero returns 500 on bare digits like «1»/«23,4», verified) are
applied BEFORE synthesis: the same whitelist shared by cameras, ESP32 and
Telegram, so switching backends does not silently drop the feature.

An unknown voice answers 400 with the speaker list — never a silent fallback
to a default (the 10.11.2026 man's-voice incident was exactly a silent
default wearing a valid request's name).
"""

import io
import logging
import os
import subprocess
import tempfile
import threading
import time
import wave

import torch
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from num2ru import numbers_to_words
from yo_restore import restore_yo

PORT = int(os.getenv("PORT", "5053"))
MODEL_PATH = os.getenv("SILERO_MODEL", "/models/v5_6_ru.pt")
SAMPLE_RATE = 48000
DEFAULT_SPEAKER = os.getenv("SILERO_VOICE", "baya")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("silero")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(4)

log.info(f"loading {MODEL_PATH} -> {device}")
_importer = torch.package.PackageImporter(MODEL_PATH)
model = _importer.load_pickle("tts_models", "model")
model.to(device)

# The package carries its own speaker list; the literal list is the fallback
# for a build whose pickle hides it (README: v5_6_ru speakers).
README_SPEAKERS = ["aidar", "baya", "kseniya", "xenia", "eugene"]
_speakers = getattr(model, "speakers", None) or README_SPEAKERS
SPEAKERS = [s for s in _speakers if s and s != "random"] or README_SPEAKERS

# A bad SILERO_VOICE would otherwise fail inside the warm-up with a cryptic
# model error *before* uvicorn opens the port. Fail loudly at import instead.
if DEFAULT_SPEAKER not in SPEAKERS:
    raise RuntimeError(
        f"SILERO_VOICE={DEFAULT_SPEAKER!r} is not one of {', '.join(SPEAKERS)}"
    )

# apply_tts is a blocking GPU/CPU call: serialized, and FastAPI runs sync
# endpoints in a threadpool, so one request at a time reaches it.
_synth_lock = threading.Lock()
READY = False


def _synthesize(text: str, speaker: str):
    t0 = time.time()
    with _synth_lock:
        audio = model.apply_tts(
            text=text,
            speaker=speaker,
            sample_rate=SAMPLE_RATE,
            # Natural intonation (silero v5_6_ru; see the snakers4 article
            # "Silero TTS v5 can now do emphasis and questions"):
            put_accent=True,          # place word stress
            put_yo=True,              # place the letter yo
            put_stress_homo=True,     # stress homographs
            put_yo_homo=True,         # yo in homographs
        )
        # Emphasis through **a word**, exclamations (!) and questions
        # (*intonation centre*) are handled by the model itself — no
        # preprocessing is required.
    took = time.time() - t0
    return audio.flatten(), took


def _to_wav(audio: torch.Tensor) -> bytes:
    pcm = (audio.cpu().numpy() * 32767.0).clip(-32768, 32767).astype("int16")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _to_mp3(wav: bytes) -> bytes:
    src = dst = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(wav)
            src = f.name
        dst = src[:-4] + ".mp3"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", src,
             "-codec:a", "libmp3lame", "-qscale:a", "4", dst],
            check=True, timeout=60,
        )
        with open(dst, "rb") as f:
            return f.read()
    finally:
        for p in (src, dst):
            if p and os.path.exists(p):
                os.unlink(p)


class SpeechReq(BaseModel):
    model: str = Field(default="v5_6_ru")
    input: str
    voice: str = Field(default=DEFAULT_SPEAKER)
    response_format: str = Field(default="mp3")
    speed: float = Field(default=1.0)


app = FastAPI()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": os.path.basename(MODEL_PATH),
        "device": str(device),
        "ready": READY,
        "speakers": SPEAKERS,
    }


@app.post("/v1/audio/speech")
def speech(req: SpeechReq):
    speaker = (req.voice or DEFAULT_SPEAKER).strip()
    if speaker not in SPEAKERS:
        # Fail loudly: a silent default is how the rooms once answered in a
        # man's voice (10.11.2026).
        raise HTTPException(
            status_code=400,
            detail=f"voice '{speaker}' not found; available: {', '.join(SPEAKERS)}",
        )
    text = (req.input or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="input is empty")

    # Spell digits out BEFORE synthesis: silero returns HTTP 500 on bare
    # digits ("1" and "23,4" were verified). Its "declension" only agrees
    # words that are already written; it does not convert digits. num2ru
    # turns digits into words, then restore_yo restores the letter yo.
    text, num_changes = numbers_to_words(text)
    for old, new in num_changes:
        log.info(f"num2ru: {old}->{new}")
    text, yo = restore_yo(text)
    for old, new in yo:
        log.info(f"yo-restore: {old}->{new}")
    if req.speed and req.speed != 1.0:
        log.info(f"speed={req.speed} requested — silero has no rate control, ignored")

    audio, took = _synthesize(text, speaker)
    wav = _to_wav(audio)
    dur = len(audio) / SAMPLE_RATE
    rtf = took / dur if dur else 0.0
    log.info(
        f"speech: {len(text)} chars, {dur:.2f}s audio in {took:.2f}s "
        f"(rtf {rtf:.2f}, {speaker})"
    )
    if (req.response_format or "mp3") == "wav":
        return Response(wav, media_type="audio/wav")
    return Response(_to_mp3(wav), media_type="audio/mpeg")


def _warm_up():
    """One full synthesis before the port opens. The first REAL request must
    not pay the CUDA context + kernel cost."""
    global READY
    t0 = time.time()
    audio, took = _synthesize("Проверка синтеза речи.", DEFAULT_SPEAKER)
    dur = len(audio) / SAMPLE_RATE
    log.info(
        f"warmed: {dur:.2f}s audio in {took:.2f}s synthesis "
        f"(+{time.time() - t0:.2f}s total), speaker={DEFAULT_SPEAKER}"
    )
    READY = True


if __name__ == "__main__":
    _warm_up()
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")
