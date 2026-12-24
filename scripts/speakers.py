"""Work out which voice is which person, using the local language model.

Only names from the episode title ("ft. ...") and the two hosts are allowed, so
the model cannot invent one. Anything it is unsure of stays "Speaker N".
"""
import json
import re

from names import HOSTS, guests


def turns_text(items: list[dict], limit_words: int = 1800) -> str:
    """The opening of the conversation as "S1: ..." lines, plus introductions later on."""
    lines, words, last = [], 0, None
    for item in items:
        if item["speaker"] != last:
            lines.append(f"{item['speaker']}: {item['text']}")
            last = item["speaker"]
        else:
            lines[-1] += " " + item["text"]
        words += len(item["text"].split())
        if words > limit_words:
            break
    return "\n".join(lines)


def ask(model, tokenizer, system: str, user: str) -> str:
    from mlx_lm import generate
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        add_generation_prompt=True, enable_thinking=False, tokenize=False)
    return generate(model, tokenizer, prompt=prompt, verbose=False, max_tokens=200).strip()


def name_speakers(items: list[dict], meta: dict, model, tokenizer) -> dict[str, str]:
    ids = list(dict.fromkeys(i["speaker"] for i in items))
    first_names = [g.split()[0] for g in guests(meta["title"])]
    candidates = list(dict.fromkeys(HOSTS + first_names))
    if len(ids) == 1:
        # A solo episode: name the host only if something says who is talking.
        everything = " ".join(i["text"] for i in items)
        # Someone introducing themselves outranks any indirect clue.
        said = re.search(rf"\b[Mm]y name is ({'|'.join(HOSTS)})\b", everything)
        if said:
            return {ids[0]: said.group(1)}
        for host, other in (HOSTS, HOSTS[::-1]):
            # "Sunny and I" can only be said by Manny, and the other way round.
            if re.search(rf"\b{other} and I\b", everything):
                return {ids[0]: host}
        opening = " ".join(i["text"] for i in items[:15]) + " " + meta.get("description", "")
        mentioned = [h for h in HOSTS if re.search(rf"\b{h}\b", opening)]
        return {ids[0]: mentioned[0]} if len(mentioned) == 1 else {}
    system = (
        "You are given the start of a podcast transcript with anonymous speaker labels. Work out who "
        "each label is. Clues: people introducing themselves, someone being welcomed or asked a "
        "question by name (the NEXT speaker is usually that person), and who hosts. A person who says "
        "a name is usually talking TO that person, not naming themselves. The hosts are Manny (the "
        "main host, who usually opens the show) and Sunny.\n"
        f"Possible names: {', '.join(candidates)}. Use each at most once. Use null if unsure.\n"
        'Reply with JSON only, for example {"S1": "Manny", "S2": null}.')
    user = (f"Episode: {meta['title']}\nAbout: {meta.get('description', '')}\n"
            f"Labels present: {', '.join(ids)}\n\n{turns_text(items)}")
    match = re.search(r"\{.*?\}", ask(model, tokenizer, system, user), re.S)
    try:
        answer = json.loads(match.group()) if match else {}
    except json.JSONDecodeError:
        answer = {}
    result = {}
    for speaker, name in answer.items():
        if speaker in ids and name in candidates and name not in result.values():
            result[speaker] = name
    return result
