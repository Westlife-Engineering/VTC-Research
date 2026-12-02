"""Preserve the original main-track identities for offline inspection."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from catalog_build import STUDY, abstract_by_official_id, collect, title_key


def build(schedule, csv_path, output):
    funnel = json.loads((STUDY / "data/catalog-funnel.json").read_text(encoding="utf-8"))
    for path, field in ((schedule, "schedule_sha256"), (csv_path, "abstracts_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != funnel[field]:
            raise ValueError(f"{path.name} differs from the original study snapshot")
    groups = collect(json.loads(schedule.read_bytes())["results"])
    abstracts = abstract_by_official_id(csv_path)
    lines = []
    for key, events in sorted(groups.items()):
        representative = events[0]
        title = representative["name"]
        event_ids = sorted(event["id"] for event in events)
        has_abstract = any(i in abstracts and title_key(abstracts[i][0]) == title_key(title) for i in event_ids)
        row = dict(paper_key=key, official_id=representative["id"], event_ids=event_ids,
                   title=title, decision=representative["decision"], has_abstract=has_abstract)
        lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
    output.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode("utf-8"), compresslevel=6, mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("abstract_csv", type=Path)
    parser.add_argument("--out", type=Path, default=STUDY / "data/schedule-2026.jsonl.gz")
    args = parser.parse_args()
    build(args.schedule, args.abstract_csv, args.out)
