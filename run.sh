#!/usr/bin/env bash
# Start GNM Studio locally. Usage: ./run.sh [port]
set -euo pipefail
cd "$(dirname "$0")"
PORT="${1:-8000}"

if [ ! -d .venv ]; then
  echo "Creating virtualenv (Python 3.12 required)..."
  python3.12 -m venv .venv
  ./.venv/bin/pip install --upgrade pip
  ./.venv/bin/pip install -r requirements.txt
  ./.venv/bin/pip install --no-deps "google-gnm @ git+https://github.com/google/gnm.git"
fi

exec ./.venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port "$PORT"
