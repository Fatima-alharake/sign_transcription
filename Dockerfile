FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY msl/ ./msl/
COPY checkpoints/wlasl100_tcn_supcon/model.onnx ./checkpoints/wlasl100_tcn_supcon/model.onnx
COPY checkpoints/wlasl100_tcn_supcon/model.json ./checkpoints/wlasl100_tcn_supcon/model.json
COPY checkpoints/wlasl100_tcn_supcon/gallery.npz ./checkpoints/wlasl100_tcn_supcon/gallery.npz

RUN mkdir -p assets && \
    curl -fsSL "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task" \
    -o assets/holistic_landmarker.task

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://localhost:${PORT:-8000}/health || exit 1

CMD ["sh", "-c", "uvicorn msl.server:app --host 0.0.0.0 --port ${PORT:-8000}"]
