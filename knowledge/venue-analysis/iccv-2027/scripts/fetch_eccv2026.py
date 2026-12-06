"""Build the ECCV 2026 VTC slice from the public conference data and reviewed decisions."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
from urllib.parse import urljoin
from urllib.request import Request, urlopen

HOST = "https://eccv.ecva.net"
URLS = {
    "virtual.html": HOST + "/virtual/2026/papers.html",
    "schedule.json": HOST + "/static/virtual/data/eccv-2026-orals-posters.json",
    "abstracts.json": HOST + "/static/virtual/data/eccv-2026-abstracts.json",
    "accepted.html": HOST + "/Conferences/2026/AcceptedPapers",
}
PROCEEDINGS = "https://link.springer.com/book/10.1007/978-3-032-37020-4"
PATTERNS = {
    "handoff_regex": r"token.*(prun|compress|merg|drop|reduc|trim|select|budget|schedul|compact|pool|resampl|spars)|visual token|vision token|(kv|cache).*(compress|evict|prun)|(dynamic|adaptive).*(resolution|patch|crop|zoom|frame)",
    "token_compression": r"\btoken\w*(?:\s|[-–—])(?:[^.;!?]{0,85})\b(?:prun|compress|merg|dropp?|reduc|trimm?|select|budget|schedul|compact|pool|resampl|spars|condens|discard|filter|aggregat|retain|summari|subsampl|downsampl|redundan)\w*",
    "compression_token": r"\b(?:prun|compress|merg|dropp?|reduc|trimm?|select|budget|schedul|compact|pool|resampl|spars|condens|discard|filter|aggregat|retain|summari|subsampl|downsampl)\w*\b[^.;!?]{0,60}\btoken\w*\b",
    "visual_tokens": r"\b(?:visual|vision|video|image|patch|spatial|temporal|spatiotemporal|multimodal)\s+(?:feature\s+)?tokens?\b",
    "kv_cache": r"\b(?:kv|key.value|cache)\b[^.;!?]{0,80}\b(?:compress|evict|prun|merge|quantiz|budget|reduc|spars)\w*",
    "adaptive_input": r"\b(?:dynamically?|adaptiv\w*|query.guided|text.guided|saliency.guided)\b[^.;!?]{0,90}\b(?:resolutions?|patch(?:es)?|crops?|zoom\w*|frames?|tiles?|clips?|glimpse\w*|video segments?)\b",
    "input_selection": r"\b(?:frame|crop|tile|patch|region|clip|keyframe|video segments?)\s+(?:sampl\w*|subsampl\w*|downsampl\w*|selection|filtering|retrieval|routing|reduction)\b|\b(?:coarse.to.fine|foveat\w*|frame skipping|keyframe retrieval|visual memory|episodic memory|progressive zoom|visual context compression|temporal summarization|latent resampl\w*)\b",
    "vision_efficiency": r"\b(?:efficien\w*|compact|lightweight|low.cost|streaming|resource.aware|budget.aware)\b[^.;!?]{0,125}\b(?:MLLMs?|VLMs?|LVLMs?|multimodal large language models?|vision.language models?|video.language models?|visual reasoning|video understanding|video question answering|video QA|high.resolution)\b|\b(?:MLLMs?|VLMs?|LVLMs?|multimodal large language models?|vision.language models?|video.language models?)\b[^.;!?]{0,125}\b(?:efficien\w*|compact|lightweight|low.cost|streaming|resource.aware|budget.aware)\b",
}
PATTERNS = {key: re.compile(value, re.I) for key, value in PATTERNS.items()}
DOMAIN = re.compile(r"\b(?:MLLMs?|VLMs?|LVLMs?|LMMs?|Video-?LLMs?)\b|vision.language|visual question answering|multimodal large language", re.I)
MEMORY = re.compile(r"key.frame|subsampling|memory (?:bank|buffer|compress|selection)|episodic (?:retrieval|context)|selective (?:observation|view|visual)|patchwise infer|region zoom|active (?:visual )?perception|look(?:ing)? closer|less is more|semantic bottleneck|latent bottleneck", re.I)
EVIDENCE = re.compile(r"\b(?:search(?:ing)?|retriev\w*|acquir\w*|seek\w*)\b[^.;!?]{0,80}\b(?:clips?|visual evidence|video segments?|views?|crops?|regions?)\b|\b(?:clips?|visual evidence|video segments?|views?|crops?|regions?)\b[^.;!?]{0,80}\b(?:search(?:ing)?|retriev\w*|acquir\w*|seek\w*)\b", re.I)
BUCKETS = {
    "01": "01-pruning-selection",
    "02": "02-merging-clustering",
    "03": "03-pooling-aggregation",
    "04": "04-resampling-latent",
    "05": "05-transform-coding",
    "06": "06-hybrid",
    "07": "07-input-acquisition",
    "08": "08-analysis-benchmark",
}
MODALITIES = {"I": "image_only", "V": "video_only", "B": "both_image_and_video", "O": "3d_or_other"}
ROLES = {"M": "method", "X": "mixed", "A": "analysis_diagnosis", "B": "benchmark_evaluation"}
DEEP_FIELDS = (
    "vision_structure_explicit", "vision_structure_detail", "theory_level",
    "has_counterintuitive_diagnosis", "module_count_bucket", "teaser_fig1_type",
    "has_visual_qualitative_evidence", "backbone_generation", "hardware_accounting_level",
    "flash_attn_compatible_reported",
)
ACCESS_DATE = "2026-11-29"


def clean(s: str) -> str:
    return " ".join(unescape(s).split())


def fetch(cache: Path, offline: bool) -> dict[str, bytes]:
    cache.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, url in URLS.items():
        path = cache / name
        if not path.exists():
            if offline:
                raise FileNotFoundError(path)
            request = Request(url, headers={"User-Agent": "ECCV2026-VTC-Literature-Audit/1.0"})
            with urlopen(request, timeout=50) as response:
                path.write_bytes(response.read())
        results[name] = path.read_bytes()
    return results


def input_papers(source: dict[str, bytes]) -> tuple[list[dict], dict]:
    landing = source["virtual.html"].decode()
    for name in ("schedule.json", "abstracts.json"):
        if URLS[name][len(HOST):] not in landing:
            raise ValueError(f"Current virtual page does not link {URLS[name]}")
    catalog = json.loads(source["schedule.json"])
    schedule = catalog["results"]
    abstracts = json.loads(source["abstracts.json"])
    if catalog["next"] or catalog["count"] != len(schedule):
        raise ValueError("Truncated or paginated program export")
    if len({event["id"] for event in schedule}) != len(schedule):
        raise ValueError("Program event IDs must be unique")
    if set(abstracts) - {str(event["id"]) for event in schedule}:
        raise ValueError("Abstract export contains unmatched program event IDs")
    posted = [event for event in schedule if event["eventtype"] == "Poster"]
    by_submission = {event["sourceid"]: event for event in posted}
    if len(by_submission) != len(posted) or any(key <= 0 for key in by_submission):
        raise ValueError("Poster events must map one-to-one to positive submission IDs")
    accepted_page = source["accepted.html"].decode()
    accepted_links = re.findall(r'<a href="/virtual/2026/poster/(\d+)">', accepted_page)
    accepted_ids = set(map(int, accepted_links))
    if accepted_ids != {event["id"] for event in posted}:
        raise ValueError("Disagreement between distinct preliminary list IDs and program poster IDs")
    presentation = by_submission.copy()
    types = Counter(event["eventtype"] for event in schedule)
    for event in schedule:
        if event["eventtype"] == "Poster":
            continue
        if event["eventtype"] not in ("Spotlight", "Oral") or event["sourceid"] >= 0:
            raise ValueError(f"Unrecognized additional event {event['id']}")
        original = by_submission[-event["sourceid"]]
        if any(event[field] != original[field] for field in ("uid", "name", "paper_pdf_url")):
            raise ValueError(f"Additional presentation does not match poster identity {event['id']}")
        if presentation[original["sourceid"]] != original:
            raise ValueError(f"Competing additional presentations for {original['sourceid']}")
        if clean(abstracts.get(str(event["id"]), "")) != clean(abstracts.get(str(original["id"]), "")):
            raise ValueError(f"Additional presentation adds or changes abstract evidence {event['id']}")
        presentation[original["sourceid"]] = event

    papers = []
    for event in sorted(posted, key=lambda item: item["id"]):
        title = clean(event["name"])
        abstract = clean(abstracts.get(str(event["id"]), ""))
        signals = [name for name, pattern in PATTERNS.items() if pattern.search(title) or pattern.search(abstract)]
        if MEMORY.search(title) or (DOMAIN.search(title + " " + abstract) and MEMORY.search(abstract)):
            signals.append("input_memory_recall")
        if EVIDENCE.search(title) or (DOMAIN.search(title + " " + abstract) and EVIDENCE.search(abstract)):
            signals.append("active_evidence_recall")
        top = presentation[event["sourceid"]]
        papers.append({
            "event_id": event["id"], "submission_id": event["sourceid"], "title": title,
            "abstract": abstract, "tier_official": top["eventtype"],
            "official_url": urljoin(HOST, event["virtualsite_url"]),
            "tier_source_url": urljoin(HOST, top["virtualsite_url"]),
            "official_pdf_url": event["paper_pdf_url"] or None, "signals": signals,
        })
    meta = {
        "access_date": ACCESS_DATE, "source_urls": URLS, "proceedings_count_reference": PROCEEDINGS,
        "source_sha256": {name: sha256(body).hexdigest() for name, body in source.items()},
        "program_event_rows": len(schedule), "program_event_types": dict(types),
        "retained_conference_papers": len(papers),
        "accepted_html_poster_rows": len(accepted_links), "accepted_html_unique_poster_rows": len(accepted_ids),
        "program_event_abstracts_available": sum(bool(clean(value)) for value in abstracts.values()),
        "paper_abstracts_available": sum(bool(row["abstract"]) for row in papers),
        "paper_pdf_pointers_available": sum(bool(row["official_pdf_url"]) for row in papers),
        "official_presentation_counts": dict(Counter(row["tier_official"] for row in papers)),
        "coarse_candidates": sum(bool(row["signals"]) for row in papers),
        "coarse_signals": dict(Counter(signal for row in papers for signal in row["signals"])),
    }
    return papers, meta


def read_decisions(path: Path) -> dict[int, dict]:
    decisions = {}
    with path.open(encoding="utf-8-sig", newline="") as declaration:
        for row in csv.DictReader(declaration, delimiter="\t"):
            key = int(row["event_id"])
            if key in decisions:
                raise ValueError(f"Duplicate semantic decision: {key}")
            decisions[key] = row
    return decisions


def build_row(item: dict, decision: dict) -> dict:
    tier = item["tier_official"]
    return {
        "paper_id": f"ECCV26-{item['submission_id']:05d}",
        "title": item["title"], "venue": "ECCV", "year": 2026,
        "tier": "Highlight" if tier == "Spotlight" else tier, "tier_official": tier,
        "tier_source_url": item["tier_source_url"], "official_url": item["official_url"],
        "official_pdf_url": item["official_pdf_url"],
        "arxiv_id": None, "arxiv_v1_date": None,
        "reading_status": "partial" if decision.get("pdf_locator") else "screened",
        "primary_operator_bucket": BUCKETS[decision["bucket"]],
        "compression_location": decision["location"] or "not-inspected",
        "contribution_role": ROLES[decision["role"]],
        "training_requirement": decision["training"] or "not-inspected",
        "modality_scope": MODALITIES[decision["modality"]],
        **dict.fromkeys(DEEP_FIELDS, "not-inspected"),
        "backbones": [], "task_coverage": [],
        "evidence_locators": [f"Official conference abstract (event {item['event_id']})"] + (
            decision["pdf_locator"].split("; ") if decision.get("pdf_locator") else []
        ),
        "evidence_grade": "primary-paper" if decision.get("pdf_locator") else "abstract-only",
        "scope_stratum": decision["decision"],
        "conference_submission_id": item["submission_id"], "conference_event_id": item["event_id"],
    }


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True, help="Directory for raw downloads and reconstructed output")
    parser.add_argument("--decisions", type=Path, default=Path(__file__).resolve().parents[1] / "data/eccv2026_decisions.tsv")
    parser.add_argument("--offline", action="store_true", help="Use existing official source downloads")
    parser.add_argument("--stage1-only", action="store_true", help="Export all screened candidates for semantic review")
    args = parser.parse_args()
    papers, meta = input_papers(fetch(args.workdir, args.offline))
    candidates = {item["event_id"]: item for item in papers if item["signals"]}
    write_jsonl(args.workdir / "eccv2026_candidates.jsonl", candidates.values())
    if not args.stage1_only:
        decisions = read_decisions(args.decisions)
        if set(candidates) != set(decisions):
            raise ValueError(f"Semantic review required. Unreviewed: {sorted(set(candidates) - set(decisions))}. Stale: {sorted(set(decisions) - set(candidates))}.")
        for key, row in decisions.items():
            if row["title"] != candidates[key]["title"]:
                raise ValueError(f"Reviewed title drift for {key}")
            if row["decision"] not in ("core", "input", "exclude") or not row["reason"]:
                raise ValueError(f"Invalid semantic decision for {key}")
        retained = [build_row(item, decisions[key]) for key, item in candidates.items() if decisions[key]["decision"] != "exclude"]
        write_jsonl(args.workdir / "eccv2026_slice.jsonl", retained)
        meta["semantic_decisions"] = dict(Counter(row["decision"] for row in decisions.values()))
        meta["sample_tiers"] = dict(Counter(row["tier_official"] for row in retained))
        meta["sample_buckets"] = dict(Counter(row["primary_operator_bucket"] for row in retained))
        meta["sample_modalities"] = dict(Counter(row["modality_scope"] for row in retained))
        meta["sample_reading_statuses"] = dict(Counter(row["reading_status"] for row in retained))
        meta["sample_within_stratum"] = {
            scope: dict(Counter(row["tier_official"] for row in retained if row["scope_stratum"] == scope))
            for scope in ("core", "input")
        }
    (args.workdir / "eccv2026_funnel.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


