#!/usr/bin/env python3
"""Download an episode from the publisher's public RSS feed and record its details.

    python3 scripts/fetch_episode.py 2          # episode number 2
    python3 scripts/fetch_episode.py --list

This is the same file podcast apps download. Nothing is recorded or ripped from
Spotify (its terms forbid that) and no login is needed. Audio goes to episodes/
(git-ignored); details go to episodes.json.
"""
import html
import json
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FEED = "https://anchor.fm/s/5dc28f14/podcast/rss"
CATALOG = ROOT / "episodes.json"
ITUNES = "{http://www.itunes.com/dtds/podcast-1.0.dtd}"


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "reach-archive/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def feed() -> bytes:
    """The RSS feed, or the last copy seen if there is no connection."""
    cache = ROOT / "episodes/feed.xml"
    try:
        data = get(FEED)
    except OSError:
        if not cache.exists():
            raise
        return cache.read_bytes()
    cache.parent.mkdir(exist_ok=True)
    cache.write_bytes(data)
    return data


def feed_episodes() -> dict[int, ET.Element]:
    """Episode number (taken from titles like "S2:23 | ...") to RSS item."""
    episodes = {}
    for item in ET.fromstring(feed()).find("channel").findall("item"):
        match = re.match(r"\s*(?:S\d+:)?(\d+)\s*\|", item.findtext("title", ""))
        if match:
            episodes[int(match.group(1))] = item
    return episodes


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    episodes = feed_episodes()
    if sys.argv[1] == "--list":
        for number, item in sorted(episodes.items()):
            print(f"{number:3}  {item.findtext(ITUNES + 'duration')}  {item.findtext('title')}")
        return
    number = int(sys.argv[1])
    catalog = json.loads(CATALOG.read_text()) if CATALOG.exists() else {}
    known = catalog.get(str(number), {})
    if known.get("spotify_url") and (ROOT / known.get("audio", "missing")).is_file():
        print(f"{ROOT / known['audio']}\n{known['title']}\n{known['spotify_url']}")
        return  # already downloaded: no connection needed
    if number not in episodes:
        sys.exit(f"No episode {number} in the feed. Try --list.")
    item = episodes[number]
    enclosure = item.find("enclosure")
    suffix = ".mp3" if "mpeg" in enclosure.get("type", "") else ".m4a"
    audio = ROOT / "episodes" / f"episode-{number:03}{suffix}"
    audio.parent.mkdir(exist_ok=True)
    if not audio.exists():
        partial = audio.with_name(audio.name + ".part")
        partial.write_bytes(get(enclosure.get("url")))
        partial.rename(audio)

    page = get(item.findtext("link")).decode("utf-8", "replace")
    spotify = re.search(r"https://open\.spotify\.com/episode/[A-Za-z0-9]+", page)
    if not spotify:
        print("Warning: no Spotify episode link found; using the show link.")
    description = html.unescape(re.sub(r"<[^>]+>", " ", item.findtext("description", "")))

    catalog = json.loads(CATALOG.read_text()) if CATALOG.exists() else {}
    entry = catalog.get(str(number), {"speakers": {}})
    entry.update({
        "title": re.sub(r"^[^|]*\|\s*", "", item.findtext("title")).strip(),
        "date": parsedate_to_datetime(item.findtext("pubDate")).date().isoformat(),
        "duration": item.findtext(ITUNES + "duration"),
        "description": " ".join(description.split()),
        "spotify_url": spotify.group(0) if spotify else "https://open.spotify.com/show/2BqMVUVsc4Dr3lx9YFf69v",
        "audio": f"episodes/{audio.name}",
    })
    catalog[str(number)] = entry
    CATALOG.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
    print(f"{audio}\n{entry['title']}\n{entry['spotify_url']}")


if __name__ == "__main__":
    main()
