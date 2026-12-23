#!/usr/bin/env python3
"""Turn raw transcription output into a readable Markdown transcript.

    .venv/bin/python scripts/cleanup.py episodes/episode-001.m4a --episode 1

Steps, in order:
  0. where Whisper (second_opinion.py) heard something else, let the local model judge
  1. give every word a speaker from the diarizer timings
  2. split into sentences; drop "um"/"uh" and stutters ("I I", "a single a single")
  3. apply the fixed fixes in corrections.json
  4. break paragraphs at speaker changes and natural pauses (silences in the audio)
  5. proofread each paragraph with a small local model (Qwen3.5 4B). An answer is
     only punctuation, capitals and near-identical word fixes are kept; it cannot
     add, delete or reword, or change a name or number. Skip this step with --no-llm.
"""
import argparse
import difflib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from names import episode_names, fix_names, roster
from reconcile import Scorer, reconcile
from speakers import name_speakers

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "episode-transcriptions/raw"
OUT = ROOT / "episode-transcriptions"
LLM = "mlx-community/Qwen3.5-4B-MLX-4bit"

PAUSE = 0.55          # seconds of silence that can end a paragraph
MIN_SENTENCES = 3     # don't break on a pause before a paragraph has this many
MAX_WORDS = 130       # force a break (at the longest recent pause) beyond this
ABBREVIATIONS = {"mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "e.g.", "i.e."}


def silences(audio: Path) -> list[tuple[float, float]]:
    log = subprocess.run(
        ["ffmpeg", "-nostdin", "-i", str(audio), "-af", "silencedetect=noise=-35dB:d=0.3", "-f", "null", "-"],
        capture_output=True, text=True, check=True).stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", log)]
    return list(zip(starts, ends))


def speaker_at(start: float, end: float, turns: list[dict]) -> str:
    """The speaker whose turn overlaps the word most, or else the nearest turn."""
    def score(turn):
        return (min(end, turn["end"]) - max(start, turn["start"]))  # negative = gap
    return max(turns, key=score)["speaker"] if turns else "S1"


def sentences(words: list[dict], turns: list[dict]) -> list[dict]:
    result, current = [], []
    for i, word in enumerate(words):
        current.append(word)
        text = word["word"]
        if i == len(words) - 1 or (text.rstrip('"')[-1:] in ".?!" and text.lower() not in ABBREVIATIONS):
            votes = Counter(speaker_at(w["startTime"], w["endTime"], turns) for w in current)
            result.append({"text": " ".join(w["word"] for w in current), "start": current[0]["startTime"],
                           "end": current[-1]["endTime"], "speaker": votes.most_common(1)[0][0]})
            current = []
    return result


def bare(token: str) -> str:
    return re.sub(r"[^\w']", "", token).lower()


def remove_disfluencies(text: str) -> str:
    text = re.sub(r"(?i)(?<![\w-])(?:um+|uh+|erm)(?![\w-])[,.]?\s*", "", text)
    tokens = text.split()
    changed = True
    while changed:  # repeated runs of 1-4 words: "I, I", "which I think which I think"
        changed = False
        for size in (4, 3, 2, 1):
            i = 0
            while i + 2 * size <= len(tokens):
                first = [bare(t) for t in tokens[i:i + size]]
                # "that that" and "had had" can be correct English, so leave them.
                if all(first) and first == [bare(t) for t in tokens[i + size:i + 2 * size]] \
                        and first not in (["that"], ["had"]):
                    del tokens[i:i + size]
                    changed = True
                else:
                    i += 1
    # False starts: "p publicity", "ha has" (a stub of the word that follows).
    real = set("a i an am as at be by do go he if in is it me my no of oh on or so to up us we".split())
    tokens = [t for t, nxt in zip(tokens, tokens[1:] + [""])
              if not (0 < len(t) <= 2 and t.isalpha() and t.lower() not in real
                      and bare(nxt).startswith(t.lower()) and len(bare(nxt)) > len(t))]
    text = " ".join(tokens).strip(" ,")
    return text[:1].upper() + text[1:]


YEAR_ENDS = {w: n for n, w in enumerate(
    "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), 10)}
UNITS = {w: n for n, w in enumerate("one two three four five six seven eight nine".split(), 1)}


def tidy(text: str) -> str:
    """Spelled-out years after "in"/"since" become digits; fix stray mid-sentence capitals."""
    def year(match):
        lead, rest = match.group(1), match.group(2).lower().replace("-", " ").split()
        value = YEAR_ENDS.get(rest[0]) or 20 + UNITS.get(rest[-1], 0) * (len(rest) > 1)
        return f"{lead} {2000 + value}"
    teens, units = "|".join(YEAR_ENDS), "|".join(UNITS)
    text = re.sub(rf"\b([Ii]n|[Ss]ince) twenty[ -]({teens}|twenty(?:[ -](?:{units}))?)\b", year, text)
    return re.sub(r"\b(and|but|so) (Then|And|But|So|Also|Invite|Maybe)\b",
                  lambda m: f"{m.group(1)} {m.group(2).lower()}", text)


def fix_greetings(items: list[dict], names: dict[str, str]) -> int:
    """Nobody greets themselves: "Hi, Pastor Manny" tagged as Manny is the next speaker."""
    moved = 0
    for i, item in enumerate(items):
        name = names.get(item["speaker"])
        if name and re.match(rf"(Hi|Hey|Hello|Thanks|Thank you),? (Pastor )?{name}\b", item["text"]):
            following = next((x["speaker"] for x in items[i + 1:] if x["speaker"] != item["speaker"]), None)
            if following:
                item["speaker"] = following
                moved += 1
                # ...and so is the reply that goes with the greeting.
                if i + 1 < len(items) and re.match(r"((It's )?(Good|Great|Glad) to be here|Thank you\.|For having)", items[i + 1]["text"]):
                    items[i + 1]["speaker"] = following
    return moved


def apply_corrections(text: str, table: dict[str, str]) -> str:
    for wrong, right in table.items():
        if not wrong.startswith("_"):
            text = re.sub(rf"(?<!\w){re.escape(wrong)}(?!\w)", right, text)
    return text


def paragraphs(items: list[dict], quiet: list[tuple[float, float]]) -> list[dict]:
    def pause_between(a, b):
        # longest silence that overlaps the boundary between two sentences
        return max((e - s for s, e in quiet if s < b["start"] + 0.4 and e > a["end"] - 0.4), default=0.0)

    result, current = [], []
    for sentence in items:
        if current:
            words = sum(len(s["text"].split()) for s in current)
            if sentence["speaker"] != current[-1]["speaker"]:
                result.append(current)
                current = []
            elif len(current) >= MIN_SENTENCES and pause_between(current[-1], sentence) >= PAUSE:
                result.append(current)
                current = []
            elif words >= MAX_WORDS and len(current) > 1:
                options = range(max(1, len(current) // 2), len(current))
                cut = max(options, key=lambda i: (pause_between(current[i - 1], current[i]), i))
                result.append(current[:cut])
                current = current[cut:]
        current.append(sentence)
    if current:
        result.append(current)
    return [{"speaker": p[0]["speaker"], "start": p[0]["start"],
             "text": " ".join(s["text"] for s in p)} for p in result]


def merge_edits(before: str, after: str) -> tuple[str, int]:
    """Take only the safe parts of the model's answer; return (text, edits refused).

    Allowed: punctuation and capitals, joining or hyphenating words, and swapping
    one ordinary word for a very similar one ("come" -> "came"). Refused: adding
    or deleting words, rewording, and any change to a name or number.
    """
    old, new = before.split(), after.split()
    a, b = [bare(t) for t in old], [bare(t) for t in new]
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    if matcher.ratio() < 0.8:  # the model went off script
        return before, 1
    out, refused = [], 0
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            out += [o if n[-1] in ";:" and o[-1:] != n[-1] else n for o, n in zip(old[i1:i2], new[j1:j2])]
            continue
        joined = "".join(a[i1:i2]).replace("-", "") == "".join(b[j1:j2]).replace("-", "") != ""
        similar = (i2 - i1 == j2 - j1 == 1
                   and not old[i1][:1].isupper() and not new[j1][:1].isupper()
                   and not any(c.isdigit() for c in old[i1] + new[j1])
                   and difflib.SequenceMatcher(None, a[i1], b[j1]).ratio() >= 0.7)
        if joined or similar:
            out += new[j1:j2]
        else:
            out += old[i1:i2]
            refused += 1
    return " ".join(out), refused


def proofread(paras: list[dict], context: str, model, tokenizer) -> tuple[int, int]:
    from mlx_lm import generate
    system = (
        "You proofread a transcript of a Christian college ministry podcast. Fix only clear speech "
        "recognition mistakes (wrong words that sound like the right ones), punctuation and "
        "capitalization. Keep every sentence, the speaker's wording and the order. Do not rephrase, "
        "shorten, add or explain anything. Reply with the corrected paragraph only.\n"
        f"Episode summary, for names and terms: {context}")
    changed = refused = 0
    for n, para in enumerate(paras, 1):
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": para["text"]}],
            add_generation_prompt=True, enable_thinking=False, tokenize=False)
        answer = generate(model, tokenizer, prompt=prompt, verbose=False,
                          max_tokens=2 * len(tokenizer.encode(para["text"])) + 50).strip()
        answer = " ".join(answer.split())
        if answer:
            merged, count = merge_edits(para["text"], answer)
            refused += count
            changed += merged != para["text"]
            para["text"] = merged
        print(f"\rproofread {n}/{len(paras)}", end="", flush=True)
    print()
    return changed, refused


def timestamp(seconds: float) -> str:
    return f"{int(seconds) // 60:02}:{int(seconds) % 60:02}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("audio", type=Path, help="audio already processed by transcribe.py")
    parser.add_argument("--episode", type=int, required=True, help="episode number in episodes.json")
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()

    meta = json.loads((ROOT / "episodes.json").read_text())[str(args.episode)]
    words = json.loads((RAW / f"{args.audio.stem}.asr.json").read_text())["wordTimings"]
    turns = json.loads((RAW / f"{args.audio.stem}.speakers.json").read_text())
    table = json.loads((ROOT / "corrections.json").read_text())

    other_path = RAW / f"{args.audio.stem}.whisper.json"
    model = tokenizer = None
    if not args.no_llm:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from mlx_lm import load
        model, tokenizer = load(LLM)
        if not other_path.exists():
            sys.exit("Run second_opinion.py first, or pass --no-llm.")
        words, fixed = reconcile(words, json.loads(other_path.read_text()), Scorer(model, tokenizer),
                                 episode_names(meta), meta["title"])
        print(f"second opinion: {fixed} mishearings fixed")

    items = sentences(words, turns)
    for item in items:
        item["text"] = fix_names(remove_disfluencies(item["text"]), roster())
        item["text"] = apply_corrections(item["text"], table)
    items = [i for i in items if i["text"]]
    if model:
        # Names typed into episodes.json by hand always win.
        meta["speakers"] = {**name_speakers(items, meta, model, tokenizer), **meta.get("speakers", {})}
        fix_greetings(items, meta["speakers"])
        catalog_path = ROOT / "episodes.json"
        catalog = json.loads(catalog_path.read_text())
        catalog[str(args.episode)]["speakers"] = meta["speakers"]
        catalog_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
    paras = paragraphs(items, silences(args.audio))

    if model:
        changed, refused = proofread(paras, meta["description"], model, tokenizer)
        print(f"proofreader: {changed} paragraphs edited, {refused} risky edits refused")
    for para in paras:  # the fixed table has the last word
        para["text"] = tidy(apply_corrections(para["text"], table))

    # Label speakers only when there is more than one. Names come from episodes.json.
    labels = list(dict.fromkeys(p["speaker"] for p in paras))
    names = {s: meta.get("speakers", {}).get(s, f"Speaker {i}") for i, s in enumerate(labels, 1)}
    body = []
    for para in paras:
        prefix = f"**{names[para['speaker']]}:** " if len(labels) > 1 else ""
        body.append(f"[{timestamp(para['start'])}] {prefix}{para['text']}")

    OUT.mkdir(exist_ok=True)
    out = OUT / f"{args.audio.stem}.md"
    speakers = ", ".join(meta.get("speakers", {}).get(s, names[s]) for s in labels)
    out.write_text(f"# {meta['title']}\n\nSpeakers: {speakers}\n\n" + "\n\n".join(body) + "\n")
    from times import write as write_times  # here because times.py imports this file
    write_times(args.audio.stem)
    print(f"{out} ({len(paras)} paragraphs)")


if __name__ == "__main__":
    main()
