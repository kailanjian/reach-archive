#!/usr/bin/env python3
"""Process episodes and publish them to the website. No outside AI service is used.

    scripts/publish.py                 the next episode after the last published one
    scripts/publish.py 12              one episode
    scripts/publish.py 12-15           a range
    scripts/publish.py --through 20    everything unpublished up to 20
    scripts/publish.py --latest        the newest episode in the feed

    --no-push   build the pages but don't commit or push (review first)
    --redo      reprocess episodes that are already published
    --anyway    publish even if a quality check fails

Each episode is downloaded, transcribed twice (Parakeet, then Whisper),
reconciled and proofread by a local model, checked, added to docs/, committed
and pushed. GitHub Pages updates a minute or two later.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = ROOT / ".venv/bin/python"
TRANSCRIPTS = ROOT / "episode-transcriptions"
PUBLISHED_PATHS = ["episodes.json", "corrections.json", "episode-transcriptions", "docs"]


def run(*command, capture: bool = False) -> str:
    result = subprocess.run([str(c) for c in command], cwd=ROOT, check=True, text=True,
                            stdout=subprocess.PIPE if capture else None,
                            env={**os.environ, "HF_HUB_OFFLINE": "1"})
    return result.stdout or ""


def published() -> set[int]:
    return {int(m.group(1)) for p in TRANSCRIPTS.glob("episode-*.md")
            if (m := re.fullmatch(r"episode-(\d+)\.md", p.name))}


def feed_numbers() -> list[int]:
    listing = run(sys.executable, "scripts/fetch_episode.py", "--list", capture=True)
    return sorted(int(line.split()[0]) for line in listing.splitlines() if line.strip())


def choose(args, available: list[int]) -> list[int]:
    done = published()
    if args.latest:
        wanted = [available[-1]]
    elif args.through:
        wanted = [n for n in available if n <= args.through]
    elif args.episodes:
        wanted = []
        for spec in args.episodes:
            first, _, last = spec.partition("-")
            wanted += range(int(first), int(last or first) + 1)
    else:
        wanted = [n for n in available if n > max(done, default=0)][:1]
    missing = [n for n in wanted if n not in available]
    if missing:
        sys.exit(f"Not in the feed: {missing}")
    return [n for n in wanted if args.redo or n not in done]


def problems(number: int, stem: str) -> list[str]:
    """Signs that a transcript went wrong."""
    raw = TRANSCRIPTS / "raw"
    clean = (TRANSCRIPTS / f"{stem}.md").read_text()
    body = re.sub(r"^#.*$|^Speakers:.*$|\[\d+:\d\d\]|\*\*[^*]+:\*\*", "", clean, flags=re.M).split()
    heard = json.loads((raw / f"{stem}.asr.json").read_text())
    other = json.loads((raw / f"{stem}.whisper.json").read_text())
    minutes = heard["durationSeconds"] / 60
    found = []
    rate = len(body) / minutes
    if not 90 <= rate <= 260:
        found.append(f"{rate:.0f} words per minute is outside the normal 90 to 260")
    ratio = len(heard["wordTimings"]) / max(len(other), 1)
    if not 0.85 <= ratio <= 1.18:
        found.append(f"the two speech models disagree on length ({ratio:.2f}x); text may be missing")
    if re.search(r"\b(\w+(?: \w+){0,3})(?:[,.]? \1\b){5,}", clean, re.I):
        found.append("a phrase repeats many times in a row")
    return found


def process(number: int, args) -> bool:
    run(sys.executable, "scripts/fetch_episode.py", number)
    meta = json.loads((ROOT / "episodes.json").read_text())[str(number)]
    audio = ROOT / meta["audio"]
    page = TRANSCRIPTS / f"{audio.stem}.md"
    previous = page.read_text() if page.exists() else None
    run(sys.executable, "scripts/transcribe.py", audio)
    whisper = TRANSCRIPTS / "raw" / f"{audio.stem}.whisper.json"
    if args.redo or not whisper.exists():  # slow step: reuse it after an interrupted run
        run(PYTHON, "scripts/second_opinion.py", audio, "--episode", number)
    run(PYTHON, "scripts/cleanup.py", audio, "--episode", number)
    found = problems(number, audio.stem)
    if found and not args.anyway:
        print(f"\nEpisode {number} NOT published:\n  " + "\n  ".join(found))
        rejected = TRANSCRIPTS / "raw" / f"{audio.stem}.rejected.md"
        page.rename(rejected)
        times = page.with_suffix(".times.json")
        if previous:
            page.write_text(previous)
            run(PYTHON, "scripts/times.py")
        else:
            times.unlink(missing_ok=True)
        print(f"Read {rejected}; rerun with --anyway to publish it.")
        return False
    return True


def publish(numbers: list[int]) -> None:
    run("git", "add", "--", *PUBLISHED_PATHS)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode == 0:
        print("Nothing new to commit.")
    else:
        run("git", "commit", "-qm", f"Publish episode {', '.join(map(str, numbers))}")
    push()


def push() -> None:
    """Send local commits. A failure is retried, and never stops the batch."""
    for attempt in range(3):
        try:
            # Naming the branch avoids "git pull" tripping over a concurrent fetch.
            run("git", "fetch", "-q", "origin", "main")
            run("git", "rebase", "--autostash", "-q", "origin/main")
            run("git", "push", "-q", "origin", "HEAD:main")
            return
        except subprocess.CalledProcessError:
            time.sleep(5 * (attempt + 1))
    print("Warning: could not push. The commit is saved; run 'git push' later.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("episodes", nargs="*", help="numbers or ranges, e.g. 12 or 12-15")
    parser.add_argument("--through", type=int)
    parser.add_argument("--latest", action="store_true")
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--redo", action="store_true")
    parser.add_argument("--anyway", action="store_true")
    args = parser.parse_args()

    if not PYTHON.exists() or not (ROOT / "vendor/FluidAudio/.build/release/fluidaudiocli").exists():
        sys.exit("Not set up on this machine. Run scripts/setup.sh first.")
    if shutil.which("caffeinate") and not os.environ.get("REACH_AWAKE"):  # don't sleep mid-run
        os.environ["REACH_AWAKE"] = "1"
        os.execvp("caffeinate", ["caffeinate", "-i", sys.executable, *sys.argv])

    numbers = choose(args, feed_numbers())
    if not numbers:
        print("Nothing to do: already published (use --redo to reprocess).")
        if not args.no_push:
            push()
        return
    print(f"Episodes to process: {numbers}")
    failed = []
    for number in numbers:
        print(f"\n=== Episode {number} ===", flush=True)
        try:
            ok = process(number, args)
        except subprocess.CalledProcessError as error:
            print(f"Episode {number} failed: {error}")
            ok = False
        if not ok:
            failed.append(number)
            continue
        run(sys.executable, "scripts/build_site.py")
        if not args.no_push:
            publish([number])
    if failed:
        sys.exit(f"\nNot published: {failed}")
    print("\nDone." + ("" if args.no_push else " The website updates in a minute or two; reload it."))


if __name__ == "__main__":
    main()
