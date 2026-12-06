"""Build the NeurIPS 2026 main-track candidate set from official snapshots."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from html import unescape
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import parse_qs, urlsplit

from history_catalog import ABSTRACT_RULE, TITLE_RULE, VISION_LANGUAGE


STUDY = Path(__file__).resolve().parents[1]
TRACK = "https://openreview.net/group?id=NeurIPS.cc/2026/Conference"
SCHEDULE_URL = "https://neurips.cc/static/virtual/data/neurips-2026-orals-posters.json"
ABSTRACT_URL = "https://neurips.cc/Downloads/2026"
ACTION = r"prun|compress|merg|drop|reduc|trim|select|budget|schedul|compact|pool|resampl|spars|skip|efficien"
VISION = r"video|vision.language|multimodal|ml[lm]m|vlm|visual"
EFFICIENCY = r"efficien|compress|accelerat|memor|redund|scalab"
PATTERNS = {
    "token-budget": rf"token.{{0,36}}(?:{ACTION})|(?:{ACTION}).{{0,36}}token",
    "visual-token": r"(?:visual|vision|images?|video|multimodal|spatiotemporal)[ -]+token",
    "cache": r"(?:\bkv\b|cache).{0,26}(?:compress|evict|prun|spars|reduc)",
    "input-budget": r"(?:dynamic|adaptive|selective).{0,22}(?:resolution|patch|crop|zoom|frame)",
    "visual-efficiency": rf"(?:{VISION}).{{0,28}}(?:{EFFICIENCY})|(?:{EFFICIENCY}).{{0,28}}(?:{VISION})",
    "visual-memory": r"keyframe|frame selection|long.video|streaming.video|latent bottleneck|visual bottleneck|visual (?:latent|representation)",
}
PATTERNS = {key: re.compile(pattern, re.I) for key, pattern in PATTERNS.items()}
UPPER_AREAS = {"Computer Vision->Vision Models & Multimodal", "Applications->Robotics"}


def title_key(s):
    return "".join(c for c in unicodedata.normalize("NFKC", unescape(s)).casefold() if c.isalnum())


def forum_key(event):
    ids = parse_qs(urlsplit(event["paper_url"] or "").query).get("id", [])
    if len(ids) == 1:
        return ids[0]
    return f"official:{event['sourceid']}"


def ordering(event):
    return (event["event_type"] != "Poster", not event["visible"], event["id"])


def collect(rows):
    groups = defaultdict(list)
    for event in rows:
        if event["sourceurl"] == TRACK:
            groups[forum_key(event)].append(event)
    for key, events in groups.items():
        fields = {title_key(event["name"]) for event in events}, {event["decision"] for event in events}
        if any(len(field) != 1 for field in fields):
            raise ValueError(f"Inconsistent title or decision for {key}")
    return {key: sorted(events, key=ordering) for key, events in groups.items()}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8", newline="\n")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def abstract_by_official_id(path):
    if path is None:
        return {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        field_names = {name.strip().lower(): name for name in reader.fieldnames}
        url = field_names["virtualsite_url"]
        title = field_names["name"]
        abstract = field_names["abstract"]
        entries = {}
        for row in reader:
            match = re.search(r"/(?:poster|oral)/(\d+)/?$", urlsplit(row[url]).path)
            if match and row[abstract].strip():
                entries[int(match[1])] = (row[title], row[abstract].strip())
        return entries


def screen(groups, seed_list, abstract_data):
    event_to_key = {event["id"]: key for key, events in groups.items() for event in events}
    seeds = {event_to_key[row["official_id"]]: row for row in seed_list}
    candidates = []
    abstract_joined = 0
    for key, events in groups.items():
        main = events[0]
        title = main["name"]
        abstract = next(
            (
                abstract_data[event["id"]][1]
                for event in events
                if event["id"] in abstract_data and title_key(abstract_data[event["id"]][0]) == title_key(title)
            ),
            "",
        )
        abstract_joined += bool(abstract)
        title_hits = [label for label, expr in PATTERNS.items() if expr.search(title)]
        abstract_hits = [label for label, expr in PATTERNS.items() if expr.search(abstract)]
        common_title = bool(TITLE_RULE.search(title))
        common_abstract = bool(VISION_LANGUAGE.search(abstract) and ABSTRACT_RULE.search(abstract))
        upper_domain = main["decision"] != "Accept (poster)" and (
            main["topic"] in UPPER_AREAS or bool(VISION_LANGUAGE.search(f"{title} {abstract}"))
        )
        seed = seeds.get(key)
        if title_hits or abstract_hits or seed or common_title or common_abstract or upper_domain:
            candidates.append({
                "paper_key": key,
                "official_id": main["id"],
                "event_ids": sorted({event["id"] for event in events}),
                "title": title,
                "authors": [author["fullname"] for author in main["authors"]],
                "decision": main["decision"],
                "topic": main["topic"],
                "forum": main["paper_url"],
                "venue_url": f"https://neurips.cc{main['virtualsite_url']}",
                "seed_id": seed["seed_id"] if seed else None,
                "title_hits": title_hits,
                "abstract_hits": abstract_hits,
                "abstract_joined": bool(abstract),
                "common_title_hit": common_title,
                "common_abstract_hit": common_abstract,
                "upper_domain_check": upper_domain,
            })
    return candidates, abstract_joined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("--abstracts", type=Path)
    parser.add_argument("--seed", type=Path, default=STUDY / "data/seed-crosswalk.jsonl")
    parser.add_argument("--out", type=Path, default=STUDY / "data")
    args = parser.parse_args()
    schedule_data = args.schedule.read_bytes()
    snapshot = json.loads(schedule_data)
    assert snapshot["count"] == len(snapshot["results"]) and snapshot["next"] is None
    groups = collect(snapshot["results"])
    candidates, abstract_joined = screen(groups, read_jsonl(args.seed), abstract_by_official_id(args.abstracts))
    candidates.sort(key=lambda row: row["paper_key"])
    source_refs = {
        "schedule_url": SCHEDULE_URL,
        "schedule_sha256": hashlib.sha256(schedule_data).hexdigest(),
        "abstracts_url": ABSTRACT_URL if args.abstracts else None,
        "abstracts_sha256": hashlib.sha256(args.abstracts.read_bytes()).hexdigest() if args.abstracts else None,
    }
    labels = {
        "total_event_rows": len(snapshot["results"]),
        "track_event_rows": sum(len(events) for events in groups.values()),
        "unique_papers": len(groups),
        "identity_fallback": [key for key in groups if key.startswith("official:")],
        "decision": dict(Counter(events[0]["decision"] for events in groups.values())),
        "by_track_source_event_rows": dict(Counter(row["sourceurl"] for row in snapshot["results"])),
        "papers_with_joined_abstract": abstract_joined,
        "title_hits": sum(bool(row["title_hits"]) for row in candidates),
        "abstract_hits": sum(bool(row["abstract_hits"]) for row in candidates),
        "abstract_hits_but_no_title_hit": sum(bool(row["abstract_hits"] and not row["title_hits"]) for row in candidates),
        "seed_rows": sum(bool(row["seed_id"]) for row in candidates),
        "local_title_abstract_seed_union": sum(bool(row["title_hits"] or row["abstract_hits"] or row["seed_id"]) for row in candidates),
        "common_title_hits": sum(row["common_title_hit"] for row in candidates),
        "common_abstract_hits": sum(row["common_abstract_hit"] for row in candidates),
        "common_rule_hits": sum(row["common_title_hit"] or row["common_abstract_hit"] for row in candidates),
        "upper_domain_checked": sum(row["upper_domain_check"] for row in candidates),
        "candidate_union": len(candidates),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "catalog-candidates.jsonl", candidates)
    args.out.joinpath("catalog-funnel.json").write_text(json.dumps(source_refs | labels, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
