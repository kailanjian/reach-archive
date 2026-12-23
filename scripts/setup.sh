#!/bin/sh
# One-time setup on an Apple Silicon Mac. Needs network access to github.com,
# pypi.org and huggingface.co (check /etc/hosts if huggingface.co fails).
set -eu
cd "$(dirname "$0")/.."
brew install ffmpeg uv macmon

FLUIDAUDIO_TAG=v0.18.8
[ -d vendor/FluidAudio ] || git clone --depth 1 --branch "$FLUIDAUDIO_TAG" \
  https://github.com/FluidInference/FluidAudio.git vendor/FluidAudio
# Needs Swift 6. With an old Xcode, the Command Line Tools usually have a newer one.
if ! swift --version 2>/dev/null | grep -q 'Swift version 6'; then
  export DEVELOPER_DIR=/Library/Developer/CommandLineTools
fi
(cd vendor/FluidAudio && swift build -c release --product fluidaudiocli)

[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Download models now so later runs work offline.
.venv/bin/python -c 'from huggingface_hub import snapshot_download as d; d("mlx-community/Qwen3.5-4B-MLX-4bit")'
tmp=$(mktemp -d)
say -o "$tmp/hello.aiff" "Hello, this is a short setup test for the speech models."
python3 scripts/transcribe.py "$tmp/hello.aiff"
rm -f episode-transcriptions/raw/hello.*
# Only needed for scripts/benchmark.py:
#   .venv/bin/python -c 'from huggingface_hub import snapshot_download as d; d("mlx-community/parakeet-tdt-0.6b-v3"); d("mlx-community/whisper-large-v3-turbo")'
