#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 is required (3.10+)." >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Warning: ffmpeg not found on PATH. Video indexing & transcription require ffmpeg." >&2
  echo "  macOS:  brew install ffmpeg" >&2
  echo "  Ubuntu: sudo apt install ffmpeg" >&2
fi

if [ ! -d ".venv" ]; then
  echo "[setup] Creating .venv..."
  python3 -m venv .venv
fi

source .venv/bin/activate
python -m pip install --upgrade pip

OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ]; then
  echo "[setup] Detected macOS Apple Silicon — installing with mlx-whisper + dev tools..."
  pip install -e ".[mlx,dev]"
else
  echo "[setup] Installing with faster-whisper + dev tools..."
  pip install -e ".[faster-whisper,dev]"
fi

echo ""
echo "[done] Activate with: source .venv/bin/activate"
echo "       Verify with:   lvsi --version && lvsi presets"
