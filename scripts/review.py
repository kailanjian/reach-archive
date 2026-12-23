#!/usr/bin/env python3
"""Build a local listening test that measures real error rates.

    python3 scripts/review.py            original episode 1 against episodes 3, 4, 6, 10
    open episode-transcriptions/raw/review.html

Each row is a random place where the transcript and Whisper differ. Play it,
click which reading is right, and the table at the top estimates how many words
per 100 the transcript really gets wrong. The page holds the audio clips
itself and stays on this computer (raw/ is git-ignored): don't publish it.
"""
import base64
import difflib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

from quality import real_swap
from reconcile import bare

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS = ROOT / "episode-transcriptions"
ORIGINAL_EPISODE_1 = "63ae385:episode-transcriptions/episode-001.md"  # the hand-checked version
PER_EPISODE = 12


def clip(audio: Path, start: float, end: float) -> str:
    """A few seconds of audio as a data: URL, so the page needs no other files."""
    mp3 = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", str(audio), "-t",
         f"{end - start:.2f}", "-ac", "1", "-b:a", "48k", "-f", "mp3", "-"])
    return "data:audio/mpeg;base64," + base64.b64encode(mp3).decode()


def spots(number: int) -> tuple[float, list[dict]]:
    """(swaps per 100 words, every swap with its time in the audio)."""
    name = f"episode-{number:03}"
    if number == 1:
        markdown = subprocess.check_output(["git", "show", ORIGINAL_EPISODE_1], cwd=ROOT, text=True)
    else:
        markdown = (TRANSCRIPTS / f"{name}.md").read_text()
    text = re.sub(r"^#.*$|^Speakers:.*$|\[\d+:\d\d\]|\*\*[^*]+:\*\*", "", markdown, flags=re.M)
    ours = [w for w in text.split() if bare(w)]
    heard = json.loads((TRANSCRIPTS / "raw" / f"{name}.whisper.json").read_text())
    heard = [w for w in heard if bare(w["word"])]
    a, b = [bare(w) for w in ours], [bare(w["word"]) for w in heard]
    found, count = [], 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "replace" or not real_swap(a[i1:i2], b[j1:j2]):
            continue
        count += max(i2 - i1, j2 - j1)
        found.append({"episode": number, "words": max(i2 - i1, j2 - j1),
                      "before": " ".join(ours[max(0, i1 - 10):i1]), "after": " ".join(ours[i2:i2 + 8]),
                      "ours": " ".join(ours[i1:i2]), "other": " ".join(w["word"] for w in heard[j1:j2]),
                      "start": max(heard[j1]["start"] - 3, 0), "end": heard[j2 - 1]["end"] + 3})
    return 100 * count / len(a), found


PAGE = """<!DOCTYPE html>
<meta charset="utf-8"><title>REACH listening test</title>
<style>
body{max-width:46rem;margin:0 auto;padding:1rem;font:1rem/1.5 system-ui}
table{border-collapse:collapse}td,th{border:1px solid #999;padding:.2rem .7rem}
.row{border-top:1px solid #999;padding:.8rem 0}button{margin:.2rem .4rem .2rem 0;padding:.3rem .8rem}
button.on{background:#0a58ca;color:#fff}mark{font-weight:600}
</style>
<h1>Listening test</h1>
<p>Play each clip and pick what was really said. "Ours" is the published transcript
(for episode 1, the original you saw first). Answers are kept in this browser.</p>
<table id="score"></table><div id="rows"></div><audio id="player"></audio>
<script>
const data = DATA, player = document.getElementById("player");
const key = s => s.episode + ":" + s.start.toFixed(2);
const answers = JSON.parse(localStorage.getItem("reach-review") || "{}");
const choices = [["ours","Ours is right"],["other","The other is right"],["neither","Neither"],["same","No real difference"]];
function play(s) { player.src = s.clip; player.play(); }
function score() {
  let rows = "<tr><th>Episode</th><th>Answered</th><th>Estimated wrong words per 100</th></tr>";
  for (const n of Object.keys(data.rate)) {
    const mine = data.spots.filter(s => s.episode == n), done = mine.filter(s => answers[key(s)]);
    const total = done.reduce((t, s) => t + s.words, 0);
    const wrong = done.filter(s => ["other","neither"].includes(answers[key(s)])).reduce((t, s) => t + s.words, 0);
    rows += `<tr><td>${n}</td><td>${done.length} of ${mine.length}</td><td>${total ? (data.rate[n] * wrong / total).toFixed(2) : "-"}</td></tr>`;
  }
  document.getElementById("score").innerHTML = rows;
}
for (const s of data.spots) {
  const row = document.createElement("div"); row.className = "row";
  const line = document.createElement("p");
  const mark = document.createElement("mark"); mark.textContent = s.ours;
  line.append(`Episode ${s.episode}: ${s.before} `, mark, ` ${s.after}`);
  const other = document.createElement("p"); other.textContent = "Other reading: " + s.other;
  const listen = document.createElement("button"); listen.textContent = "Play"; listen.onclick = () => play(s);
  row.append(line, other, listen);
  for (const [value, label] of choices) {
    const b = document.createElement("button"); b.textContent = label;
    b.className = answers[key(s)] === value ? "on" : "";
    b.onclick = () => {
      answers[key(s)] = value; localStorage.setItem("reach-review", JSON.stringify(answers));
      row.querySelectorAll("button.on").forEach(x => x.className = ""); b.className = "on"; score();
    };
    row.append(b);
  }
  document.getElementById("rows").append(row);
}
score();
</script>
"""


def main() -> None:
    numbers = [int(n) for n in sys.argv[1:]] or [1, 3, 4, 6, 10]
    catalog = json.loads((ROOT / "episodes.json").read_text())
    random.seed(1)
    data = {"rate": {}, "spots": []}
    for n in numbers:
        data["rate"][n], found = spots(n)
        chosen = random.sample(found, min(PER_EPISODE, len(found)))
        for spot in chosen:
            spot["clip"] = clip(ROOT / catalog[str(n)]["audio"], spot["start"], spot["end"])
        data["spots"] += chosen
    random.shuffle(data["spots"])  # mixed, so episode 1 isn't judged differently
    out = TRANSCRIPTS / "raw/review.html"
    out.write_text(PAGE.replace("DATA", json.dumps(data).replace("</", "<\\/")))
    print(f"{out}\n{len(data['spots'])} clips. Open it with: open '{out}'")


if __name__ == "__main__":
    main()
