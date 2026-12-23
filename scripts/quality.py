#!/usr/bin/env python3
"""Measure every transcript the same way, so new episodes can be compared with episode 1.

    python3 scripts/quality.py

agreement  share of the published words that the independent Whisper pass also heard
word swaps different words between the two (ignores number formatting and spacing);
           the closest thing here to a mishearing rate, though either model may be right
leftovers  per 1000 words: um/uh, doubled words, stray capitals after and/but/so
These are proxies. Neither replaces listening.
"""
import difflib
import json
import re
from pathlib import Path

from reconcile import NUMBERS, bare

TRANSCRIPTS = Path(__file__).resolve().parent.parent / "episode-transcriptions"


def real_swap(ours: list[str], theirs: list[str]) -> bool:
    """A different word, not just different spacing or number formatting."""
    a, b = "".join(ours), "".join(theirs)
    return a != b and not any(c.isdigit() for c in a + b) and not NUMBERS & set(ours + theirs)


def main() -> None:
    print("| Episode | Words | Agreement | Word swaps per 100 | Leftovers per 1000 |\n|---|---|---|---|---|")
    for path in sorted(TRANSCRIPTS.glob("episode-[0-9][0-9][0-9].md")):
        other = TRANSCRIPTS / "raw" / f"{path.stem}.whisper.json"
        if not other.exists():
            continue
        text = re.sub(r"^#.*$|^Speakers:.*$|\[\d+:\d\d\]|\*\*[^*]+:\*\*", "", path.read_text(), flags=re.M)
        words = [bare(w) for w in text.split() if bare(w)]
        heard = [bare(w["word"]) for w in json.loads(other.read_text()) if bare(w["word"])]
        matcher = difflib.SequenceMatcher(None, words, heard, autojunk=False)
        agreement = sum(b.size for b in matcher.get_matching_blocks()) / len(words)
        swaps = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in matcher.get_opcodes()
                    if op == "replace" and real_swap(words[i1:i2], heard[j1:j2]))
        leftovers = (len(re.findall(r"(?i)\b(um+|uh+)\b", text))
                     + len(re.findall(r"(?i)\b(?!that\b|had\b)(\w+) \1\b", text))
                     + len(re.findall(r"\b(and|but|so) (Then|And|But|So)\b", text)))
        print(f"| {int(path.stem[-3:])} | {len(words)} | {agreement:.1%} | {100 * swaps / len(words):.1f} | {1000 * leftovers / len(words):.1f} |")


if __name__ == "__main__":
    main()
