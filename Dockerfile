# CPU image for the voice-agent demo. ASR runs on CPU (int8); the LLM is an external vLLM endpoint.
# Build (not built in this run): docker build -t voice-agent-voicebench .
# Run: docker run --rm -p 7862:7862 -e RAG_LLM_URL=http://host.docker.internal:8001/v1 voice-agent-voicebench
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7862 \
    VB_DEVICE=cpu \
    VB_WHISPER=small \
    VB_STYLE=spoken \
    GRADIO_ANALYTICS_ENABLED=False

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY app.py .
EXPOSE 7862
CMD ["python", "app.py"]
