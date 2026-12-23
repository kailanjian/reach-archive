#!/bin/sh
# Download, transcribe, clean up and publish one episode into docs/.
#   scripts/process_episode.sh 2
set -eu
cd "$(dirname "$0")/.."
n="$1"
python3 scripts/fetch_episode.py "$n"
audio=$(ls "episodes/episode-$(printf %03d "$n")".m4a "episodes/episode-$(printf %03d "$n")".mp3 2>/dev/null | head -1)
python3 scripts/transcribe.py "$audio"
.venv/bin/python scripts/cleanup.py "$audio" --episode "$n"
python3 scripts/build_site.py
echo "Check the transcript, add speaker names in episodes.json, then commit and push."
