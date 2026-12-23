#!/usr/bin/env python3
"""Compare speed and energy of the transcription back ends on one audio file.

Power comes from `macmon` (brew install macmon), which needs no sudo.
"chip" power = CPU + GPU + Neural Engine + RAM; idle draw is measured first and
subtracted, so the energy column is what the transcription itself cost.

Run it on battery with other apps quiet:  .venv/bin/python scripts/benchmark.py
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "vendor/FluidAudio/.build/release/fluidaudiocli"
AUDIO = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "episodes/episode-001-sample-10min.m4a"
RUNS = 5

samples: list[tuple[float, float, float]] = []  # (time, chip watts, system watts)


def monitor() -> None:
    proc = subprocess.Popen(["macmon", "pipe", "-i", "100"], stdout=subprocess.PIPE, text=True)
    for line in proc.stdout:
        m = json.loads(line)
        samples.append((time.monotonic(), m["all_power"] + m["ram_power"], m["sys_power"]))


def mean_power(start: float, end: float) -> tuple[float, float]:
    window = [s for s in samples if start <= s[0] <= end]
    return (sum(s[1] for s in window) / len(window), sum(s[2] for s in window) / len(window))


def main() -> None:
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    tmp = tempfile.mkdtemp()

    def fluid(unit: str, prefix: tuple[str, ...] = ()) -> list[str]:
        return [*prefix, str(CLI), "transcribe", str(AUDIO), "--model-version", "v3",
                "--encoder-compute-units", unit, "--output-json", f"{tmp}/out.json"]

    configs = {
        "Parakeet CoreML, Neural Engine": fluid("ane"),
        "Parakeet CoreML, Neural Engine, low-priority": fluid("ane", ("taskpolicy", "-b")),
        "Parakeet CoreML, GPU": fluid("gpu"),
        "Parakeet CoreML, CPU only": fluid("cpu"),
        "Parakeet MLX, GPU": [str(ROOT / ".venv/bin/parakeet-mlx"), str(AUDIO),
                              "--chunk-duration", "120", "--output-format", "json",
                              "--output-dir", tmp],
        "Whisper large-v3-turbo MLX, GPU": [str(ROOT / ".venv/bin/mlx_whisper"), str(AUDIO),
                                            "--model", "mlx-community/whisper-large-v3-turbo",
                                            "--output-dir", tmp, "--output-format", "json"],
    }

    threading.Thread(target=monitor, daemon=True).start()
    time.sleep(3)
    start = time.monotonic()
    time.sleep(20)
    idle_chip, idle_sys = mean_power(start, time.monotonic())
    print(f"idle: chip {idle_chip:.2f} W, system {idle_sys:.2f} W\n")
    print("| Back end | Seconds per run | x real time | Chip watts | Chip joules per run (above idle) |")
    print("|---|---|---|---|---|")

    duration = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(AUDIO)]))
    for name, cmd in configs.items():
        runs = 1 if "Whisper" in name else RUNS
        subprocess.run(cmd, check=True, capture_output=True, env=env)  # warm-up (model compile/cache)
        time.sleep(8)
        start = time.monotonic()
        for _ in range(runs):
            subprocess.run(cmd, check=True, capture_output=True, env=env)
        end = time.monotonic()
        seconds = (end - start) / runs
        chip, _ = mean_power(start, end)
        joules = (chip - idle_chip) * seconds
        print(f"| {name} | {seconds:.1f} | {duration / seconds:.0f} | {chip:.1f} | {joules:.0f} |", flush=True)


if __name__ == "__main__":
    main()
