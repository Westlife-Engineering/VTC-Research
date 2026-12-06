"""Check frozen identities, numerical claims and local Markdown destinations offline."""
from collections import Counter
from datetime import date
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, unquote, urlsplit
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def rows(name):
    return [json.loads(line) for line in (DATA / name).read_text(encoding="utf-8").splitlines()]


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def require(condition, description):
    if not condition:
        raise ValueError(description)


def verify_seed_snapshot(seeds, snapshot):
    raw = snapshot.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == load("catalog-funnel.json")["schedule_sha256"],
            "official schedule revision")
    events = {r["id"]: r for r in json.loads(raw)["results"]}
    def normalized(title):
        return "".join(c for c in unicodedata.normalize("NFKC", title).casefold() if c.isalnum())
    for seed in seeds:
        event = events[int(seed["seed_id"].split("-")[-1])]
        same_title = normalized(seed["seed_title"]) == normalized(event["name"])
        require(seed["official_title"] == event["name"] and seed["official_id"] == event["id"]
                and seed["decision"] == event["decision"] and seed["track"] == event["sourceurl"]
                and seed["forum"] == event["paper_url"] and same_title == (seed["match"] == "id_and_title"),
                "seed vs official snapshot: " + seed["seed_id"])


def check(snapshot=None):
    catalog = rows("catalog-screened.jsonl")
    by_id = {r["official_id"]: r for r in catalog}
    require(len(by_id) == len(catalog) == len({r["paper_key"] for r in catalog}), "catalog identities")
    with gzip.open(DATA / "schedule-2026.jsonl.gz", "rt", encoding="utf-8") as stream:
        schedule = {r["paper_key"]: r for r in map(json.loads, stream)}
    funnel = load("catalog-funnel.json")
    require(len(schedule) == funnel["unique_papers"] and
            sum(len(r["event_ids"]) for r in schedule.values()) == funnel["track_event_rows"] and
            Counter(r["decision"] for r in schedule.values()) == funnel["decision"] and
            sum(r["has_abstract"] for r in schedule.values()) == funnel["papers_with_joined_abstract"],
            "frozen official denominator")
    for row in catalog:
        reference = schedule[row["paper_key"]]
        require(all(row[field] == reference[field] for field in ("official_id", "title", "decision")) and
                row["abstract_joined"] == reference["has_abstract"], "candidate vs frozen schedule")
    summary = load("catalog-screening-summary.json")
    require(Counter(r["scope"] for r in catalog) == summary["all_candidates_by_scope"], "scope counts")
    landing = (ROOT / "README.md").read_text(encoding="utf-8")
    counts = Counter(row["scope"] for row in catalog)
    require(f"筛出 {counts['core']} 篇核心与 {counts['adjacent']} 篇邻近" in landing, "landing page counts")
    tier = Counter(r["decision"] for r in catalog if r["scope"] == "core")
    require(f"{tier['Accept (spotlight)']} 篇 Spotlight、{tier['Accept (poster)']} 篇普通海报" in landing,
            "landing page core tiers")
    history = rows("history-candidates.jsonl")
    require(len({r["paper_id"] for r in history}) == len(history) == 197, "historical identities")
    require(sum(r["scope"] == "core" for r in history) == 28, "historical core")
    common = load("history-crossyear.json")
    require(sum(r["common_title_hit"] or r["common_abstract_hit"] for r in catalog)
            == common["2026"]["union"] == 329, "common retrieval")
    seeds = rows("seed-crosswalk.jsonl")
    if snapshot:
        verify_seed_snapshot(seeds, snapshot)
    aliases = rows("catalog-aliases.jsonl")
    require({r["official_id"] for r in seeds if r["match"] != "id_and_title"}
            == {r["official_id"] for r in aliases}, "title corrections")
    dates = rows("seed-dates.jsonl")
    narrow = {r["seed_id"] for r in seeds if r["operator_bucket"][:2] in {"01","02","03","04","05","06"}}
    require(len(dates) == 53 and {r["seed"] for r in dates} == narrow, "date cohort")
    cutoff = date(2026, 5, 6)
    days = [date.fromisoformat(r["date"]) for r in dates]
    require(sum(day < cutoff for day in days) == 13 and sum(day > cutoff for day in days) == 40,
            "preprint timing")
    require(sum(date(2025, 11, 6) <= day <= date(2026, 3, 6) for day in days) == 5, "v1 window")
    papers = rows("stratified-readings.jsonl")
    require({r["official_id"] for r in papers if r["arm"] == "high"}
            == {i for i, r in by_id.items() if r["scope"] == "core" and r["decision"] != "Accept (poster)"},
            "upper-tier coverage")
    for arm, expected in (("high", (3, 3, 3)), ("poster", (10, 8, 9))):
        group = [r for r in papers if r["arm"] == arm]
        require((len(group), sum(r["discriminating_control"] == "yes" for r in group),
                 sum(r["hardware_time"] == "yes" for r in group)) == expected, "paper coding " + arm)
    reviews = rows("review-accepted-notes.jsonl")
    notes = [note for paper in reviews for note in paper["notes"]]
    require(len({r["forum_id"] for r in reviews}) == 18 and len({n["id"] for n in notes}) == 113,
            "review identities")
    require(Counter(n["role"] for n in notes) == {"review": 56, "author_response": 39, "meta_review": 18},
            "review roles")
    for paper in reviews:
        require(paper["outcome"] == by_id[paper["official_id"]]["decision"], "schedule vs mirror")
        for note in paper["notes"]:
            query = parse_qs(urlsplit(note["url"]).query)
            require(query.get("id") == [paper["forum_id"]] and query.get("noteId") == [note["id"]],
                    "review note URL")
    rejected = load("review-rejected-index.json")
    require(len(rejected["candidate_rows"]) == 19 and rejected["reject_detail_pages"][0]["total"] == 294,
            "public reject-index snapshot")
    rubric = (ROOT / "NEURIPS-2026-TASTE-RUBRIC.md").read_text(encoding="utf-8")
    cells = re.findall(r"\| (\d / \d / \d / \d / \d) \| (\d\.\d{2}) \|", rubric)
    require(len(cells) == 8, "six directions and two diagnostics")
    for dimensions, reported in cells:
        weights = (25, 25, 20, 20, 10)
        expected = sum(w * int(s) for w, s in zip(weights, dimensions.split(" / ")))
        require(abs(expected - 100 * float(reported)) < 1e-6, "venue-fit arithmetic")
    for page in ROOT.rglob("*.md"):
        for dest in re.findall(r"\[[^\]\n]*\]\(([^)\n]+)\)", page.read_text(encoding="utf-8")):
            path = unquote(dest.split("#")[0])
            if path and "://" not in path:
                require((page.parent / path).exists(), f"Missing link in {page.name}: {path}")
    return len(catalog), len(history), len(papers), len(notes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, help="Also verify all seed identities against the pinned official JSON.")
    args = parser.parse_args()
    print("Checked %s current candidates, %s historical candidates, %s readings and %s review notes." % check(args.schedule))
