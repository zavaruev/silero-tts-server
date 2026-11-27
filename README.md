# silero-tts-server

An OpenAI-compatible HTTP text-to-speech server built around **Silero TTS
v5_6_ru**. It exposes a single whole-file endpoint, prepares Russian text
before synthesis (numerals spelled out with agreement, then `ё` restored), and
opens its HTTP port only after one full warm-up synthesis.

The service is standalone. It was written for a voice gateway, but it has no
code dependency on one — callers only need an HTTP client.

## Requirements

- Docker Engine with the Compose plugin.
- An NVIDIA GPU and the NVIDIA container toolkit (`device_ids: ['0']` in the
  compose file passes the first visible GPU through). CPU inference works but
  is much slower.
- The `coqui-tts:latest` image (see below).

No model weights, voice samples or credentials are included in this repository.

## Build the image

The Dockerfile starts with `FROM coqui-tts:latest`: it reuses the same
PyTorch 2.1, CUDA and ffmpeg stack instead of downloading a second
multi-gigabyte base. **Build the coqui image first, from the
coqui-tts-server repository, and keep this exact tag:**

```sh
cd ../coqui-tts-server
docker build -t coqui-tts:latest .
cd -
```

Then build this image:

```sh
docker compose build
```

At build time the Dockerfile downloads the Russian `v5_6_ru` model
(~147 MB) from `https://models.silero.ai/models/tts/ru/v5_6_ru.pt` and bakes it
into `/models/v5_6_ru.pt`. Nothing is downloaded at runtime, so a container
restart cannot be blocked by a network failure.

## Run

```sh
cp .env.example .env
docker compose up -d
```

At startup the model is loaded once and **warmed with one full synthesis before
the HTTP port opens**. The first real request therefore does not pay the CUDA
context and kernel cost, and `/health` reports `"ready": true` only after the
warm-up has finished.

```sh
curl -fsS http://localhost:5053/health
# {"status":"ok","model":"v5_6_ru.pt","device":"cuda","ready":true,"speakers":["aidar",...]}
```

### Two instances

The compose file starts one container on host GPU `0`. To run a second
instance on the next GPU, copy this directory into a separate Compose project
and change three values in its `docker-compose.yml`: set
`deploy.resources.reservations.devices[0].device_ids` to `['1']`, set `PORT`
(and the matching value in that project's `.env`) to a free host port, for
example `5054`, and rename `container_name`, for example `silero-tts-2`. Keep
`CUDA_VISIBLE_DEVICES=0` unchanged — `device_ids` selects the host GPU, and
the container sees only that GPU as index 0. Both projects share the same
baked-in model, so no second download is needed.

## REST API

### `POST /v1/audio/speech`

Synthesize the whole request and return one audio file.

```json
{
  "input": "Включи свет в гостиной.",
  "voice": "baya",
  "model": "v5_6_ru",
  "response_format": "mp3",
  "speed": 1.0
}
```

- `voice` must name one of the model's built-in speakers:
  **`aidar`, `baya`, `kseniya`, `xenia`, `eugene`**. The model's own speaker
  list is used when available; the list above is the fallback for a build that
  hides it. An unknown voice answers **HTTP 400 naming the available
  speakers** — it never silently falls back to a default speaker.
- `model` is accepted for OpenAI-contract compatibility and logged; the only
  model in this image is `v5_6_ru`.
- `response_format` is `mp3` (default) or `wav`. The mp3 is produced by ffmpeg
  from the model's 48 kHz mono output.
- **`speed` is accepted and ignored.** Silero has no rate control, and faking
  it by resampling would pitch-shift the voice. A non-neutral value is logged
  and has no effect on the audio.

```sh
curl -sS -X POST http://localhost:5053/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Включи свет.","voice":"baya","response_format":"mp3"}' \
  -o speech.mp3
```

### Other endpoints

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness, model file, device, warm-up state and speaker list. No authentication. |

There is no streaming endpoint in this service. For streaming PCM, use the
coqui-tts-server repository.

## Text preparation

Both steps run **before** synthesis, so every caller gets the same treatment:

1. `num2ru.py` spells out numerals, inflects them to agree with the following
   noun, and turns `°`, `%` and `м/с` into words. Silero answers HTTP 500 on
   bare digits, so this step is required.
2. `yo_restore.py` restores the Russian letter `ё` from an unambiguous
   whitelist and strips U+0301 combining accents. Homographs are untouched.

Both modules have self-tests. Install their host-side dependencies first
(`pip install -r requirements.txt`), then run `python num2ru.py` and
`python yo_restore.py` from the repository root; they exit non-zero if any
case fails.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `5053` | Container and published HTTP port; also used by the health check. |
| `SILERO_VOICE` | `baya` | Default speaker used by the warm-up and by requests that omit `voice`. It must be one of the five speakers above; an invalid value prevents startup before the HTTP port opens, so requests never see a 400 for it. |
| `SILERO_MODEL` | `/models/v5_6_ru.pt` | Path to the model baked into the image; normally left alone. |

`LD_LIBRARY_PATH` is set in the compose file because the base PyTorch image
keeps `libcudart` in `/opt/conda/lib`, outside the default loader path.

## License

Dual-licensed under [GNU AGPL v3 or later](LICENSE) or a paid
[Commercial License](COMMERCIAL-LICENSE.md). Pick the one that fits your use.
