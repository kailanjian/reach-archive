"""Fix likely mishearings by comparing Parakeet with Whisper.

Parakeet is the transcript. Where Whisper heard something different but similar
sounding, the local language model scores both readings in context, and
Whisper's wins only if the model finds it clearly more plausible.
"""
import difflib
import re

FILLERS = {"um", "uh", "uhm", "umm", "erm", "hmm", "mm", "mhm"}
NUMBERS = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
              "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
              "hundred thousand first second third".split())

COMMON = set("a i an am as at be by do go he if in is it me my no of oh on or so to up us we and the you "
             "for but not are was all one two can god had has her his how its may new now our out see she too "
             "use who why yes yet any let man did get got him own say way day big few lot like just know "
             "that this with they from have what when then them well very also okay yeah here some more bit".split())

# How much more probable (natural log) Whisper's reading must be to replace
# Parakeet's: less is needed where Parakeet itself was unsure.
GAIN_IF_UNSURE, GAIN_IF_SURE, SURE = 2.5, 6.0, 0.9
NAME_GAIN = -1.0  # Whisper's reading is a name we expect in this episode


def bare(token: str) -> str:
    return re.sub(r"[^a-z0-9]", "", token.lower())


def differences(words: list[dict], other: list[dict]) -> list[tuple[int, int, list[str]]]:
    """(first, last+1, replacement tokens) for places the two models disagree."""
    mine = [(i, bare(w["word"])) for i, w in enumerate(words)]
    mine = [(i, b) for i, b in mine if b and b not in FILLERS]
    theirs = [w["word"] for w in other if bare(w["word"]) and bare(w["word"]) not in FILLERS]
    matcher = difflib.SequenceMatcher(None, [b for _, b in mine], [bare(t) for t in theirs], autojunk=False)
    result = []
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "delete" and i2 - i1 <= 4:
            # Whisper drops false starts. Offer to delete short spans holding a
            # word stub ("imp", "re", "stud") that is not an everyday word.
            first, last = mine[i1][0], mine[i2 - 1][0] + 1
            if last - first == i2 - i1 and any(len(x) <= 4 and x not in COMMON for _, x in mine[i1:i2]):
                result.append((first, last, []))
            continue
        if op != "replace" or i2 - i1 > 5 or j2 - j1 > 5:
            continue
        a, b = [x for _, x in mine[i1:i2]], [bare(t) for t in theirs[j1:j2]]
        joined_a, joined_b = "".join(a), "".join(b)
        if joined_a == joined_b or any(c.isdigit() for c in joined_a + joined_b) or NUMBERS & set(a + b):
            continue  # same words, or only number formatting differs
        if difflib.SequenceMatcher(None, joined_a, joined_b).ratio() < 0.45:
            continue  # does not sound alike, so not a simple mishearing
        first, last = mine[i1][0], mine[i2 - 1][0] + 1
        if last - first == i2 - i1:  # skip spans with fillers inside
            result.append((first, last, theirs[j1:j2]))
    return result


class Scorer:
    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model, tokenizer

    def logprob(self, context: str, text: str) -> float:
        import mlx.core as mx
        import mlx.nn as nn
        start = len(self.tokenizer.encode(context))
        ids = self.tokenizer.encode(context + text)
        logits = self.model(mx.array([ids[:-1]]))
        picked = mx.take_along_axis(nn.log_softmax(logits, axis=-1), mx.array([ids[1:]])[..., None], axis=-1)
        return picked[0, max(start - 1, 0):, 0].sum().item()


def reshape(original: list[str], new: list[str]) -> list[str]:
    """Give Whisper's words the capital and punctuation of the words they replace."""
    core = [re.sub(r"^\W+|\W+$", "", t) for t in new]
    lead = re.match(r"^\W*", original[0]).group()
    trail = re.search(r"\W*$", original[-1]).group()
    if original[0].lstrip('"')[:1].isupper():
        core[0] = core[0][:1].upper() + core[0][1:]
    core[0], core[-1] = lead + core[0], core[-1] + trail
    return core


def reconcile(words: list[dict], other: list[dict], scorer: Scorer, names: list[str], title: str,
              report: list | None = None) -> tuple[list[dict], int]:
    """Return a corrected copy of Parakeet's words and the number of fixes made."""
    known = {bare(part) for name in names for part in name.split()}
    context = f'Transcript of a Christian college ministry podcast, "{title}". Names: {", ".join(names)}.\n\n'
    fixes = []
    for first, last, new in differences(words, other):
        old = [w["word"] for w in words[first:last]]
        replacement = reshape(old, new) if new else []
        left = " ".join(w["word"] for w in words[max(0, first - 30):first])
        right = " ".join(w["word"] for w in words[last:last + 12])
        scores = [scorer.logprob(context + left, " " + " ".join(x + [right])) for x in (old, replacement)]
        gain = scores[1] - scores[0]
        confidence = min(w.get("confidence", 1.0) for w in words[first:last])
        is_name = (any(t[:1].isupper() and bare(t) in known for t in new)
                   and not all(bare(t) in known for t in old))
        needed = GAIN_IF_SURE if not new else NAME_GAIN if is_name else GAIN_IF_UNSURE if confidence < SURE else GAIN_IF_SURE
        accept = gain > needed and (new or confidence < SURE)
        if report is not None:
            report.append((accept, round(gain, 1), round(confidence, 2), " ".join(old), " ".join(replacement)))
        if accept:
            fixes.append((first, last, replacement))
    result = list(words)
    for first, last, replacement in reversed(fixes):
        span = {"startTime": words[first]["startTime"], "endTime": words[last - 1]["endTime"],
                "confidence": 1.0}
        result[first:last] = [{**span, "word": token} for token in replacement]
    return result, len(fixes)
