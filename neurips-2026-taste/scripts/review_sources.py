"""Record public OpenReview coverage and independently indexed note locators."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen


API = "https://api2.openreview.net"
GROUP = "NeurIPS.cc/2026/Conference"
COPILOT_AJAX = "https://papercopilot.com/wp-admin/admin-ajax.php"
VENUE_IDS = {
    "accept": GROUP,
    "reject": f"{GROUP}/Rejected_Submission",
    "withdraw": f"{GROUP}/Withdrawn_Submission",
}
MIRROR_URL = "https://acceptodds.com/papers/neurips{year}-{official_id}"
MIRROR_NEGATIVE_RULES = {
    "visual_token": r"(?:visual|vision|image|video|patch|multimodal)[ -]tokens?",
    "token_reduction": r"tokens?.{0,32}(?:prun|merg|compress|reduc|select|budget|spars|drop)|(?:prun|merg|compress|reduc|select|budget|spars|drop)\w*.{0,32}tokens?",
    "input_reduction": r"(?:frame|visual|video).{0,25}(?:sampl|compress|prun)|(?:resampl|prun|merg|compress).{0,40}(?:visual|video|vlm)",
    "memory": r"(?:kv[ -]cache|context|historical).{0,60}(?:compress|reduc|budget|evict|select|compact)|kv[ -]cache",
}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def query(url, **kwargs):
    request = Request(f"{url}?{urlencode(kwargs)}", headers={"Accept": "application/json"})
    try:
        with urlopen(request, timeout=30) as response:
            return {"url": request.full_url, "http_status": response.status, "payload": json.load(response)}
    except HTTPError as error:
        return {"url": request.full_url, "http_status": error.code, "retry_after": error.headers.get("Retry-After")}
    except (URLError, TimeoutError, ValueError) as error:
        return {"url": request.full_url, "http_status": None, "error": str(error)}


def venue_query(venue_id, *, limit=1, offset=0):
    return query(
        f"{API}/notes/search", venueid=venue_id, term=venue_id, content="venueid",
        type="exact", source="forum", count="true", limit=limit, offset=offset, sort="tmdate:asc",
    )


def probe(forums):
    routes = [{"target": "venue_configuration", **query(f"{API}/groups", id=GROUP)}]
    for outcome, venue_id in VENUE_IDS.items():
        routes.append({"target": outcome, "venue_id": venue_id, **venue_query(venue_id)})
    for forum in forums:
        routes.append({"target": "forum", "forum": forum, **query(f"{API}/notes", forum=forum, limit=100)})
    return routes


def normalized_title(title):
    return "".join(
        char for char in unicodedata.normalize("NFKC", title).casefold() if char.isalnum()
    )


def note_role(signature, title):
    role = signature.lower().replace(" ", "_")
    if role.startswith("reviewer"):
        return "review"
    if role == "authors":
        return "author_response"
    if ("area_chair" in role or role.startswith("ac_")) and "meta-review" in title.lower():
        return "meta_review"
    if title.lower().strip() in ("decision", "final decision", "decision notification"):
        return "decision"
    return "other"


def mirror_notes(path, forum_id):
    from bs4 import BeautifulSoup

    raw = path.read_bytes()
    soup = BeautifulSoup(raw, "html.parser")
    heading = soup.select_one("main h1").get_text(" ", strip=True)
    notes = []
    for link in soup.select('a[href*="openreview.net/forum?"][href*="noteId="]'):
        original_url = link["href"]
        query_values = parse_qs(urlparse(original_url).query)
        if query_values["id"] != [forum_id]:
            raise ValueError(f"Unexpected forum at {path}: {original_url}")
        note_id, = query_values["noteId"]
        header = link.find_parent("header")
        signature = header.find("span", recursive=False).get_text(" ", strip=True)
        date_text = header.select_one('a[href^="#"]').get_text(" ", strip=True)
        date = datetime.strptime(date_text, "%d %b %Y").date().isoformat()
        article = header.parent
        title = ""
        rating = None
        if article.name == "article":
            title = "Official Review"
            rating_label = article.find("dt", string=re.compile("^Rating$"))
            if rating_label:
                rating = int(rating_label.find_next_sibling("dd").get_text(strip=True))
        else:
            label = header.parent.parent.select_one("h5")
            if label:
                title = label.get_text(" ", strip=True)
        parent_review = header.find_parent("article") if article.name != "article" else None
        parent_link = parent_review.select_one('header > span > a[href*="noteId="]') if parent_review else None
        parent_note_id = parse_qs(urlparse(parent_link["href"]).query)["noteId"][0] if parent_link else None
        notes.append({
            "id": note_id, "url": original_url, "role": note_role(signature, title),
            "signature": signature, "date": date, "rating": rating, "title": title,
            "reply_to_review_id": parent_note_id,
        })
    if not notes or len({note["id"] for note in notes}) != len(notes):
        raise ValueError(f"Missing or repeated note IDs at {path}")
    return heading, notes, hashlib.sha256(raw).hexdigest()


def make_mirror_row(seed, cache, access_date):
    official_id = seed["official_id"]
    forum, = parse_qs(urlparse(seed["forum"]).query)["id"]
    heading, notes, digest = mirror_notes(cache / f"{official_id}.html", forum)
    matching_titles = {normalized_title(seed["official_title"]), normalized_title(seed["seed_title"])}
    if normalized_title(heading) not in matching_titles:
        raise ValueError(f"Title mismatch for official ID {official_id}: {heading!r}")
    return {
        "forum_id": forum, "official_id": official_id, "title": seed["official_title"], "mirror_title": heading,
        "outcome": seed["decision"], "tier_source_url": seed["venue_url"],
        "operator_bucket_seed": seed.get("operator_bucket"),
        "note_source_url": MIRROR_URL.format(year=2026, official_id=official_id),
        "evidence_grade_notes": "secondary-relay",
        "notes_mirror_sha256": digest, "access_date": access_date, "notes": notes,
    }


def copilot_query(mode, batch, outcome):
    filters = json.dumps([{"colIndex": 3, "terms": [outcome], "match": "any"}])
    params = {
        "action": "load_paperlist", "batch": batch, "conf": "nips", "year": "2026", "mode": mode,
        "track": "main", "surface": "papers" if mode == "detail" else "ratings", "filters": filters,
    }
    if mode == "detail":
        params["paper_dims"] = json.dumps(["authors", "abstract", "keywords"])
    else:
        params["review_dims"] = json.dumps(["rating", "confidence", "quality", "clarity", "significance", "originality"])
    return f"{COPILOT_AJAX}?{urlencode(params)}"


def copilot_page(path, mode, outcome):
    from bs4 import BeautifulSoup

    raw = path.read_bytes()
    page = json.loads(raw)
    counts = {key: page[key] for key in ("batch", "count", "total", "offset", "has_more")}
    counts["sha256"] = hashlib.sha256(raw).hexdigest()
    counts["request_url"] = copilot_query(mode, counts["batch"], outcome)
    table_rows = BeautifulSoup(page["html"], "html.parser").select("tr")
    if len(table_rows) != page["count"]:
        raise ValueError(f"Unexpected listing size in {path}")
    return counts, table_rows


def assert_complete_pages(counts):
    checked = sorted(counts, key=lambda page: page["offset"])
    offset = 0
    for page in checked:
        if page["offset"] != offset or page["total"] != checked[0]["total"]:
            raise ValueError("Coverage or count changed during pagination")
        offset += page["count"]
    if checked[-1]["has_more"] or offset != checked[-1]["total"]:
        raise ValueError("Paper Copilot index is incomplete")


def negative_index(paths, rating_paths, withdraw_path):
    counts = []
    rated = {}
    rating_counts = []
    for path in rating_paths:
        page, table_rows = copilot_page(path, "rating", "reject")
        rating_counts.append(page)
        for row in table_rows:
            _, title, _, label, *_ = row.select("td")
            link = title.select_one('a[href*="openreview.net/forum"]')
            rating = row.select_one('td[data-metric-dim="rating"]')
            key = normalized_title(title.get_text(" ", strip=True))
            if key in rated:
                raise ValueError(f"Repeated rated title in {path}: {key}")
            rated[key] = {
                "forum": link["href"] if link else None,
                "scores_as_indexed": rating.get("data-search-raw") if rating else None,
                "outcome_as_rated": label.get_text(strip=True),
            }
    assert_complete_pages(rating_counts)

    rows = []
    detail_keys = set()
    for path in paths:
        page, table_rows = copilot_page(path, "detail", "reject")
        counts.append(page)
        for row in table_rows:
            index, title, topic, label, *_ = row.select("td")
            title_text = title.get_text(" ", strip=True).removesuffix(" -")
            key = normalized_title(title_text)
            outcome = label.get_text(strip=True)
            if key in detail_keys or key not in rated or outcome != rated[key]["outcome_as_rated"]:
                raise ValueError(f"Inconsistent joins for {title_text} in {path}")
            detail_keys.add(key)
            meta = {td["data-paper-dim"]: td.get("data-search", "") for td in row.select("td[data-paper-dim]")}
            abstract = " ".join(meta.get("abstract", "").split())
            search_text = " ".join((title_text, abstract, meta.get("keywords", "")))
            hits = [name for name, pattern in MIRROR_NEGATIVE_RULES.items() if re.search(pattern, search_text, re.I)]
            if not hits:
                continue
            rows.append({
                "index_row": int(index.get_text(strip=True)), "title": title_text,
                "outcome_as_indexed": outcome, "topic_as_indexed": topic.get_text(strip=True),
                "first_author_as_indexed": meta.get("authors", "").split(";", 1)[0],
                "forum": rated[key]["forum"], "scores_as_indexed": rated[key]["scores_as_indexed"], "search_rules": hits,
                "evidence_grade": "secondary-relay",
            })
    assert_complete_pages(counts)
    if detail_keys != rated.keys():
        raise ValueError("Detailed and ratings indexes do not contain the same title set")
    withdrawal_count, _ = copilot_page(withdraw_path, "detail", "withdraw")
    assert_complete_pages([withdrawal_count])
    return {
        "reject_detail_pages": counts, "reject_rating_pages": rating_counts,
        "withdrawal_page": withdrawal_count, "candidate_rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    probe_parser = commands.add_parser("probe")
    probe_parser.add_argument("--forums", nargs="*", default=["YySQ07LVAC"])
    probe_parser.add_argument("--output", type=Path, required=True)
    mirror = commands.add_parser("mirror")
    mirror.add_argument("--seed-crosswalk", type=Path, required=True)
    mirror.add_argument("--catalog-candidates", type=Path)
    mirror.add_argument("--cache", type=Path, required=True)
    mirror.add_argument("--ids", nargs="+", type=int, required=True)
    mirror.add_argument("--access-date", required=True)
    mirror.add_argument("--output", type=Path, required=True)
    negative = commands.add_parser("negative-index")
    negative.add_argument("--pages", nargs="+", type=Path, required=True)
    negative.add_argument("--rating-pages", nargs="+", type=Path, required=True)
    negative.add_argument("--withdrawal-page", type=Path, required=True)
    negative.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "probe":
        routes = probe(args.forums)
        args.output.write_text(json.dumps(routes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for route in routes:
            print(route["target"], route["http_status"])
    elif args.command == "mirror":
        seeds = {row["official_id"]: row for row in read_jsonl(args.seed_crosswalk)}
        if args.catalog_candidates:
            for row in read_jsonl(args.catalog_candidates):
                seeds.setdefault(row["official_id"], {**row, "official_title": row["title"], "seed_title": row["title"]})
        rows = [make_mirror_row(seeds[official_id], args.cache, args.access_date) for official_id in sorted(args.ids)]
        write_jsonl(args.output, rows)
        print(len(rows), Counter(row["outcome"] for row in rows))
        print(Counter(note["role"] for row in rows for note in row["notes"]))
    else:
        report = negative_index(args.pages, args.rating_pages, args.withdrawal_page)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print("Reject:", report["reject_detail_pages"][0]["total"],
              "preliminary matches:", len(report["candidate_rows"]),
              "Withdraw:", report["withdrawal_page"]["total"])


if __name__ == "__main__":
    main()
