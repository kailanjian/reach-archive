#!/usr/bin/env python3
"""Build the search index in docs/search/ (build_site.py runs this).

    .venv/bin/python scripts/build_search.py [--all]

Each transcript is cut into passages of about 100 words made of whole
sentences, overlapping by one sentence, and embedded with the same model file
the browser downloads. Only changed episodes are embedded again.
"""
import base64
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import onnxruntime
from tokenizers import BertWordPieceTokenizer

from times import timed

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "docs/vendor/bge-small"
INDEX = ROOT / "docs/search"
WORDS = 90      # close a passage once it has this many
VERSION = 1     # bump to re-embed everything


def passages(paragraphs: list[dict]) -> list[list[tuple]]:
    sentences = [s for p in paragraphs for s in p["sentences"]]
    result, start = [], 0
    while start < len(sentences):
        end, count = start, 0
        while end < len(sentences) and count < WORDS:
            count += len(sentences[end][2].split())
            end += 1
        result.append(sentences[start:end])
        if end == len(sentences):
            break
        start = max(end - 1, start + 1)
    return result


class Embedder:
    def __init__(self):
        self.tokenizer = BertWordPieceTokenizer(str(MODEL / "vocab.txt"), lowercase=True)
        self.tokenizer.enable_truncation(512)
        self.session = onnxruntime.InferenceSession(str(MODEL / "model_quantized.onnx"))

    def __call__(self, text: str) -> np.ndarray:
        """A unit vector, stored as int8. One text at a time, as the browser does."""
        ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
        vector = self.session.run(None, feeds)[0][0, 0]  # the [CLS] token
        return np.round(127 * vector / np.linalg.norm(vector)).astype(np.int8)


def main() -> None:
    catalog = json.loads((ROOT / "episodes.json").read_text())
    INDEX.mkdir(parents=True, exist_ok=True)
    manifest, embed, built = [], None, 0
    for number, meta in sorted(catalog.items(), key=lambda item: int(item[0])):
        stem = f"episode-{int(number):03}"
        source = ROOT / "episode-transcriptions" / f"{stem}.md"
        if not source.exists():
            continue
        groups = passages(timed(stem, source.read_text()))
        entries = [[[anchor, int(time), text] for anchor, time, text in group] for group in groups]
        digest = hashlib.sha256(json.dumps([VERSION, meta["title"], entries]).encode()).hexdigest()[:12]
        path = INDEX / f"{stem}.json"
        if "--all" in sys.argv or not path.exists() or json.loads(path.read_text())["hash"] != digest:
            embed = embed or Embedder()
            vectors = np.stack([embed(" ".join(s[2] for s in entry)) for entry in entries])
            path.write_text(json.dumps({"hash": digest, "passages": entries,
                                        "vectors": base64.b64encode(vectors.tobytes()).decode()},
                                       ensure_ascii=False, separators=(",", ":")))
            built += 1
        manifest.append({"number": int(number), "title": meta["title"], "page": f"episodes/{stem}.html",
                         "file": f"search/{stem}.json", "hash": digest})
    keep = {Path(m["file"]).name for m in manifest} | {"index.json"}
    for stale in INDEX.glob("*.json"):
        if stale.name not in keep:
            stale.unlink()
    (INDEX / "index.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    print(f"Search index: {len(manifest)} episode(s), {built} re-embedded")


if __name__ == "__main__":
    main()
