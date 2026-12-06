"""Apply the 2025 title and abstract filters to both official main-track catalogs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from catalog_build import abstract_by_official_id, collect as collect_2026, title_key
from history_catalog import (
    ABSTRACT_RULE,
    TITLE_RULE,
    VISION_LANGUAGE,
    collect as collect_2025,
)


def summarize(papers):
    counts = Counter({
        "main_track": 0,
        "has_abstract": 0,
        "title_match": 0,
        "abstract_match": 0,
        "intersection": 0,
        "union": 0,
    })
    for title, abstract in papers:
        title_hit = bool(TITLE_RULE.search(title))
        abstract_hit = bool(VISION_LANGUAGE.search(abstract) and ABSTRACT_RULE.search(abstract))
        counts.update(
            main_track=1,
            has_abstract=bool(abstract),
            title_match=title_hit,
            abstract_match=abstract_hit,
            intersection=title_hit and abstract_hit,
            union=title_hit or abstract_hit,
        )
    return dict(counts)


def joined_papers(official_groups, abstracts):
    for events in official_groups.values():
        title = events[0]["name"]
        abstract = next(
            (
                abstracts[event["id"]][1]
                for event in events
                if event["id"] in abstracts
                and title_key(abstracts[event["id"]][0]) == title_key(title)
            ),
            "",
        )
        yield title, abstract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule-2025", required=True, type=Path)
    parser.add_argument("--schedule-2026", required=True, type=Path)
    parser.add_argument("--abstracts-2026", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    snapshot_2025 = args.schedule_2025.read_bytes()
    snapshot_2026 = args.schedule_2026.read_bytes()
    rows_2026 = json.loads(snapshot_2026)
    assert rows_2026["next"] is None and rows_2026["count"] == len(rows_2026["results"])
    groups_2026 = collect_2026(rows_2026["results"])
    abstracts_2026 = abstract_by_official_id(args.abstracts_2026)
    report = {
        "scope": "Official main-track schedules. Matching uses the same regex in both years.",
        "source_sha256": {
            "schedule_2025": hashlib.sha256(snapshot_2025).hexdigest(),
            "schedule_2026": hashlib.sha256(snapshot_2026).hexdigest(),
            "abstracts_2026": hashlib.sha256(args.abstracts_2026.read_bytes()).hexdigest(),
        },
        "2025": summarize((paper["title"], paper["abstract"]) for paper in collect_2025(snapshot_2025)),
        "2026": summarize(joined_papers(groups_2026, abstracts_2026)),
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
