# GNM Studio in a container. Weights are baked in at build time so the
# container starts without network access.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GNM_CACHE_DIR=/app/models

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends git curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install -r requirements.txt \
    && pip install --no-deps "google-gnm @ git+https://github.com/google/gnm.git"

COPY backend ./backend
COPY frontend ./frontend
COPY tools ./tools

# ~54 MB: GNM Head v4 weights from the official Hugging Face mirror.
RUN python tools/fetch_model.py

EXPOSE 8000
HEALTHCHECK CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
