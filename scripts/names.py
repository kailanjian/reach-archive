"""Names an episode is likely to mention, taken from its title and description."""
import difflib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOSTS = ["Manny", "Sunny"]
ALWAYS = ["Manny Kim", "Sunny Kim", "Acts 2 Network", "Cru"]


def guests(title: str) -> list[str]:
    """Full names from "(ft. Jon and Carol Chou)" or "(ft. Todd Ahrend, Director ...)"."""
    match = re.search(r"\(ft\.\s*([^)]*)\)", title)
    if not match:
        return []
    names = []
    for group in re.split(r"\s+of\s+|,|;", match.group(1))[:1]:
        people = [p.split() for p in re.split(r"\s+(?:and|&)\s+", group.strip()) if p]
        surname = people[-1][-1] if people and len(people[-1]) > 1 else ""
        for person in people:  # "Jon and Carol Chou": Jon shares the surname
            if len(person) == 1 and surname:
                person = person + [surname]
            if all(word[:1].isupper() for word in person) and len(person) <= 3:
                names.append(" ".join(person))
    return names


def roster() -> list[str]:
    """Everyone named as a guest on any episode fetched so far."""
    catalog = json.loads((ROOT / "episodes.json").read_text())
    return list(dict.fromkeys(n for e in catalog.values() for n in guests(e["title"])))


def fix_names(text: str, names: list[str]) -> str:
    """"John Chow" -> "Jon Chou": near-miss spellings of a known first and last name."""
    for name in names:
        parts = name.split()
        if len(parts) != 2:
            continue
        pattern = rf"\b({parts[0][0]}[a-z]+) ({parts[1][0]}[a-z]+)\b"
        def swap(match):
            near = all(difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() >= 0.65
                       for a, b in zip(match.groups(), parts))
            return name if near else match.group()
        text = re.sub(pattern, swap, text)
    return text


def episode_names(meta: dict) -> list[str]:
    """Guests, hosts, and capitalized phrases from the description."""
    found = guests(meta["title"]) + ALWAYS + roster()
    found += re.findall(r"\b(?:[A-Z][a-z]+(?: [A-Z][a-z]+)+)\b", meta.get("description", ""))
    table = json.loads((ROOT / "corrections.json").read_text())
    found += [v for k, v in table.items() if not k.startswith("_") and v[:1].isupper() and len(v.split()) <= 3]
    return list(dict.fromkeys(found))[:60]
