#!/usr/bin/env python3
"""Save the start time of every sentence in a transcript.

    python3 scripts/times.py            # every transcript that has raw word timings

Writes episode-transcriptions/episode-NNN.times.json: one list per paragraph,
with one time (seconds) per sentence. cleanup.py does this itself. The final
words are matched back to the raw word timings, so corrections and proofreading
don't lose the times. The file is committed because raw/ is not.
"""
import difflib
import json
import re
from pathlib import Path

from cleanup import ABBREVIATIONS, OUT, RAW, bare

BLOCK = re.compile(r"\[(\d+):(\d\d)\] (?:\*\*(.+?):\*\* )?(.+)", re.S)


def split_sentences(text: str) -> list[str]:
    result, current = [], []
    for word in text.split():
        current.append(word)
        if word.rstrip('"”')[-1:] in ".?!" and word.lower() not in ABBREVIATIONS:
            result.append(" ".join(current))
            current = []
    if current:
        result.append(" ".join(current))
    return result


def blocks(markdown: str) -> list[dict]:
    """The '[mm:ss] **Name:** text' paragraphs of a transcript."""
    found = []
    for block in markdown.split("\n\n"):
        if match := BLOCK.match(block.strip()):
            minutes, seconds, speaker, text = match.groups()
            found.append({"start": int(minutes) * 60 + int(seconds), "speaker": speaker, "text": text})
    return found


def sentence_times(markdown: str, words: list[dict]) -> list[list[float]]:
    paragraphs = blocks(markdown)
    final = [bare(w) for p in paragraphs for w in p["text"].split()]
    heard = [bare(w["word"]) for w in words]
    when = [None] * len(final)
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, final, heard, autojunk=False).get_opcodes():
        if op in ("equal", "replace"):
            for k in range(i2 - i1):
                when[i1 + k] = words[j1 + min(k * (j2 - j1) // (i2 - i1), j2 - j1 - 1)]["startTime"]
    result, index, latest = [], 0, 0.0
    for paragraph in paragraphs:
        times = []
        for sentence in split_sentences(paragraph["text"]):
            count = len(sentence.split())
            known = [t for t in when[index:index + count] if t is not None]
            # The first sentence starts where the paragraph does.
            latest = paragraph["start"] if not times else max(latest, known[0] if known else latest)
            times.append(round(latest, 2))
            index += count
        result.append(times)
    return result


def timed(stem: str, markdown: str) -> list[dict]:
    """Paragraphs with their sentences as (anchor id, seconds, text).

    build_site.py and build_search.py both use this, so search results and page
    anchors always agree.
    """
    path = OUT / f"{stem}.times.json"
    saved = json.loads(path.read_text()) if path.exists() else []
    paragraphs, used = blocks(markdown), {}
    for i, paragraph in enumerate(paragraphs):
        times = saved[i] if i < len(saved) else []
        sentences, latest = [], paragraph["start"]
        for j, text in enumerate(split_sentences(paragraph["text"])):
            latest = times[j] if j < len(times) else latest
            base = f"t{int(latest)}"
            used[base] = used.get(base, 0) + 1
            anchor = base if used[base] == 1 else f"{base}-{used[base]}"
            sentences.append((anchor, latest, text))
        paragraph["sentences"] = sentences
    return paragraphs


def write(stem: str) -> Path:
    words = json.loads((RAW / f"{stem}.asr.json").read_text())["wordTimings"]
    times = sentence_times((OUT / f"{stem}.md").read_text(), words)
    path = OUT / f"{stem}.times.json"
    path.write_text(json.dumps(times, separators=(",", ":")) + "\n")
    return path


if __name__ == "__main__":
    for page in sorted(OUT.glob("episode-*.md")):
        if re.fullmatch(r"episode-\d+", page.stem) and (RAW / f"{page.stem}.asr.json").exists():
            print(write(page.stem).name)
