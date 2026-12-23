#!/usr/bin/env python3
"""Transcribe an episode a second time with Whisper large-v3-turbo (GPU).

    .venv/bin/python scripts/second_opinion.py episodes/episode-002.m4a --episode 2

cleanup.py compares this with the Parakeet transcript and, where they disagree,
lets the local language model judge. Writes raw/<name>.whisper.json.
"""
import argparse
import json
import os
from pathlib import Path

from names import episode_names

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "episode-transcriptions/raw"
MODEL = "mlx-community/whisper-large-v3-turbo"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("audio", type=Path)
    parser.add_argument("--episode", type=int, required=True)
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import mlx_whisper

    meta = json.loads((ROOT / "episodes.json").read_text())[str(args.episode)]
    # Telling Whisper the names up front helps it spell them.
    prompt = f"A college ministry podcast, REACH. {meta['title']}. Names: {', '.join(episode_names(meta))}."
    result = mlx_whisper.transcribe(
        str(args.audio), path_or_hf_repo=MODEL, language="en", initial_prompt=prompt,
        word_timestamps=True, condition_on_previous_text=False)
    words = [{"word": w["word"].strip(), "start": float(w["start"]), "end": float(w["end"])}
             for segment in result["segments"] for w in segment.get("words", [])]
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"{args.audio.stem}.whisper.json"
    out.write_text(json.dumps(words))
    print(f"{out} ({len(words)} words)")


if __name__ == "__main__":
    main()
