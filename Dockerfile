# Base is the coqui image on purpose: identical torch 2.1 + CUDA + ffmpeg
# stack, already built on this host — no multi-gigabyte re-download, and the
# CUDA-in-container quirks (LD_LIBRARY_PATH=/opt/conda/lib) are already
# solved in the compose file the same way.
FROM coqui-tts:latest

# Model baked into the image: the service never needs the network at
# runtime, and a container restart cannot re-trigger a download.
RUN mkdir -p /models \
    && curl -fsSL -o /models/v5_6_ru.pt https://models.silero.ai/models/tts/ru/v5_6_ru.pt

COPY yo_restore.py /app/yo_restore.py
COPY num2ru.py /app/num2ru.py
COPY server.py /app/server.py

WORKDIR /app
ENV PORT=5053
EXPOSE 5053

CMD ["python", "server.py"]
