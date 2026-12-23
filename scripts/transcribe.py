#!/usr/bin/env python3
"""Transcribe an episode on the Apple Neural Engine (fastest, lowest energy).

    python3 scripts/transcribe.py episodes/episode-001.m4a

Writes to episode-transcriptions/raw/:
    <name>.asr.json       words with timestamps (Parakeet TDT 0.6b v3)
    <name>.speakers.json  who spoke when (pyannote + VBx offline diarizer)

Speech-to-text and speaker separation run side by side. Do not wrap this in
`taskpolicy -b` or similar: benchmarks showed low priority is 9x slower and
uses more than twice the energy. See docs/SPEC.md.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "vendor/FluidAudio/.build/release/fluidaudiocli"
RAW = ROOT / "episode-transcriptions/raw"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("audio", type=Path)
    parser.add_argument("--speakers", type=int, help="exact number of speakers, if you know it")
    parser.add_argument("--threshold", type=float,
                        help="speaker clustering cut (default 0.6); lower splits voices more readily")
    args = parser.parse_args()
    if not CLI.exists():
        sys.exit("FluidAudio CLI is not built. Run scripts/setup.sh first.")
    if not args.audio.exists():
        sys.exit(f"No such file: {args.audio}")
    RAW.mkdir(parents=True, exist_ok=True)
    asr_out = RAW / f"{args.audio.stem}.asr.json"
    spk_out = RAW / f"{args.audio.stem}.speakers.json"

    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        spk_tmp = Path(tmp) / "speakers.json"
        diarize = [str(CLI), "process", str(args.audio), "--mode", "offline", "--output", str(spk_tmp)]
        if args.speakers:
            diarize += ["--num-clusters", str(args.speakers)]
        if args.threshold:
            diarize += ["--threshold", str(args.threshold)]
        jobs = [
            [str(CLI), "transcribe", str(args.audio), "--model-version", "v3",
             "--encoder-compute-units", "ane", "--output-json", str(asr_out)],
            diarize,
        ]
        asr_out.unlink(missing_ok=True)
        procs = []
        for i, job in enumerate(jobs):
            log = open(Path(tmp) / f"{i}.log", "w+")
            procs.append((subprocess.Popen(job, stdout=log, stderr=subprocess.STDOUT), log))
        for proc, log in procs:
            proc.wait()
        for (proc, log), output in zip(procs, (asr_out, spk_tmp)):
            if proc.returncode or not output.exists():
                log.seek(0)
                sys.exit(f"Transcription failed:\n{log.read()[-3000:]}")
        speakers = json.loads(spk_tmp.read_text())

    # Drop the per-segment voice embeddings; only the timings are needed.
    spk_out.write_text(json.dumps([
        {"speaker": s["speakerId"], "start": s["startTimeSeconds"], "end": s["endTimeSeconds"]}
        for s in speakers["segments"]
    ], indent=1))
    found = len({s["speakerId"] for s in speakers["segments"]})
    print(f"Done in {time.monotonic() - start:.1f}s: {found} speaker(s)")
    print(f"  {asr_out}\n  {spk_out}")


if __name__ == "__main__":
    main()
