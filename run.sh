#!/bin/zsh
# Start the editor at http://127.0.0.1:8765
cd "$(dirname "$0")"
[ -d .venv ] || { python3 -m venv .venv --system-site-packages && SAM2_BUILD_CUDA=0 .venv/bin/pip install -r requirements.txt; }
export PYTORCH_ENABLE_MPS_FALLBACK=1
exec .venv/bin/uvicorn app.server:app --host 127.0.0.1 --port "${PORT:-8765}"
