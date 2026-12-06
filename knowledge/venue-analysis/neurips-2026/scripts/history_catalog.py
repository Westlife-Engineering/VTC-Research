"""Rebuild the official NeurIPS 2025 VTC screening inputs."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen


SOURCE = "https://neurips.cc/static/virtual/data/neurips-2025-orals-posters.json"
MAIN = "https://openreview.net/group?id=NeurIPS.cc/2025/Conference"
MEXICO = "cdmx-https://openreview.net/group?id=NeurIPS.cc/2025/Conference-cdmx"

TOKEN = r"(?:token|latent|patch|feature|representations?)\w*"
OPERATOR = r"(?:prun|compress|merg|drop|reduc|trim|select|budg|schedul|compact|pool|resampl|spars|skip|efficien)\w*"
VISION = r"(?:visual|vision|image|video|multimodal|spatiotemporal|vlm|mllm)"
TITLE_RULE = re.compile(
    rf"{TOKEN}.{{0,36}}{OPERATOR}|{OPERATOR}.{{0,36}}{TOKEN}"
    rf"|{VISION}[- ]+tokens?\b"
    r"|(?:kv|cache).{0,26}(?:compress|evict|prun|spars|reduc)"
    r"|(?:dynamic|adaptive|selective).{0,22}(?:resolution|patch|crop|zoom|frame)"
    rf"|{VISION}.{{0,28}}(?:efficient|efficiency|compress|accelerat|memor|redund|scalab)"
    rf"|(?:efficient|efficiency|compress|accelerat|memor|redund|scalab).{{0,28}}{VISION}"
    r"|key[ -]?frames?|frame selection|long[ -]?video|streaming[ -]?video|latent bottleneck"
    r"|(?:long[ -]form|real[ -]time|hour[ -](?:scale|long)|online)[ -]video"
    r"|visual (?:bottleneck|latent|representation)",
    re.I,
)
VISION_LANGUAGE = re.compile(
    r"\b(?:vision[ ‐‑–-]+language|vision.language.action|visual language|"
    r"multimodal.{0,18}(?:language models?|LLMs?|transformers?)|[VM]LLMs?|"
    r"LVLMs?|VLMs?|VLAs?|LLaVA|Qwen[\d. -]*VL|Qwen[\d. -]*ViL|"
    r"InternVL|video.{0,18}(?:understanding|reasoning|question answering))\b",
    re.I,
)
ABSTRACT_RULE = re.compile(
    rf"{VISION}[- ‐‑–]+{TOKEN}.{{0,48}}{OPERATOR}|{OPERATOR}.{{0,48}}{VISION}[- ‐‑–]+{TOKEN}|"
    rf"{VISION}[- ‐‑–]+(?:kv|cache)|"
    r"(?:key[ -]?frame|frame|crop|resolution).{0,26}(?:select|sampl|budget|allocat)|"
    r"(?:select|sample|budget|adaptive).{0,26}(?:frames?|crops?|resolutions?)|"
    r"(?:visual|video|multimodal).{0,14}(?:bottleneck|compression|memory)",
    re.I,
)


def collect(raw):
    payload = json.loads(raw)
    assert payload["next"] is None and payload["count"] == len(payload["results"])
    events = defaultdict(list)
    for row in payload["results"]:
        if row["sourceurl"] in {MAIN, MEXICO}:
            events[row["uid"]].append(row)
    papers = []
    for uid, rows in events.items():
        posters = [row for row in rows if row["eventtype"] == "Poster"]
        assert len(posters) == 1
        poster = posters[0]
        assert {row["name"] for row in rows} == {poster["name"]}
        assert {row["decision"] for row in rows} == {poster["decision"]}
        assert poster["sourceurl"] == MAIN and poster["paper_url"]
        assert poster["abstract"]
        papers.append({
            "paper_id": uid,
            "title": poster["name"],
            "tier": poster["decision"].split("(")[1].removesuffix(")").title(),
            "event_id": str(poster["id"]),
            "event_ids": sorted(str(row["id"]) for row in rows),
            "venue_url": "https://neurips.cc" + poster["virtualsite_url"],
            "forum": poster["paper_url"],
            "title_match": bool(TITLE_RULE.search(poster["name"])),
            "abstract_match": bool(VISION_LANGUAGE.search(poster["abstract"])
                                   and ABSTRACT_RULE.search(poster["abstract"])),
            "abstract": poster["abstract"],
        })
    assert len(papers) == len({paper["forum"] for paper in papers})
    return sorted(papers, key=lambda row: int(row["event_id"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--include-abstracts", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        with urlopen(SOURCE, timeout=90) as response:
            args.snapshot.write_bytes(response.read())
    raw = args.snapshot.read_bytes()
    papers = collect(raw)
    candidates = [paper for paper in papers if paper["title_match"] or paper["abstract_match"]]
    if args.decisions:
        with args.decisions.open(encoding="utf-8", newline="") as file:
            decisions = {row["event_id"]: row for row in csv.DictReader(file, delimiter="\t")}
        assert set(decisions) == {row["event_id"] for row in candidates}
        for row in candidates:
            decision = decisions[row["event_id"]]
            assert decision["scope"] in {"core", "adjacent", "exclude", "uncertain"}
            assert decision["rationale"]
            row.update(scope=decision["scope"], rationale=decision["rationale"],
                       screening_evidence=decision["screening_evidence"])
    with args.out.open("w", encoding="utf-8", newline="\n") as file:
        for row in candidates:
            if not args.include_abstracts:
                del row["abstract"]
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Snapshot SHA-256 {hashlib.sha256(raw).hexdigest()}")
    print(f"Venue {len(papers)} {dict(Counter(row['tier'] for row in papers))}")
    print(f"Title {sum(row['title_match'] for row in candidates)}")
    print(f"Abstract {sum(row['abstract_match'] for row in candidates)}")
    print(f"Union {len(candidates)}")
    if args.decisions:
        print(dict(Counter((row["scope"], row["tier"]) for row in candidates)))


if __name__ == "__main__":
    main()
