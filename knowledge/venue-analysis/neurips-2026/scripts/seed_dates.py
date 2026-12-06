"""Fetch arXiv v1 dates for the frozen 01–06 seeds, with an identity check."""
import argparse
from datetime import date
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from compare_venues import POOL, ROOT

ATOM = "{http://www.w3.org/2005/Atom}"
# Compared PDF p.1 with the first four authors of each official event.
ALIASES = {
    "149028": ("2512.08829", "InfiniteVL subtitle changed; Tao/Liao/Chen/Yin agree"),
    "149339": ("2607.06565", "Tianjiao (Joey) Yu; title and coauthors agree"),
    "149812": ("2611.16345", "Yi-Hsin (Cindy) Hung; title and coauthors agree"),
    "151867": ("2606.22617", "Hao Vo / Anh Hao Vo; title and coauthors agree"),
    "153958": ("2603.13394", "TPRL title changed; Cao/Zhang/Zheng/Yan agree"),
}


def norm(value):
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_snapshot", type=Path)
    args = parser.parse_args()
    official = {str(r["id"]): r for r in json.loads(args.official_snapshot.read_bytes())["results"]}
    rows = [json.loads(line) for line in POOL.read_text(encoding="utf-8").splitlines()]
    seeds = [row for row in rows if row["venue"] == "NEURIPS" and row["primary_operator_bucket"][:2] in
             {"01", "02", "03", "04", "05", "06"}]
    ids = {}
    for row in seeds:
        match = re.search(r"(?:arxiv.org/(?:abs|pdf)/|arXiv:)(\d{4}\.\d{4,5})", row["pdf_url"], re.I)
        if match:
            ids[row["research_id"]] = match[1]
    papers = {}
    arxiv_ids = sorted(set(ids.values()))
    for offset in range(0, len(arxiv_ids), 20):
        if offset:
            time.sleep(3)
        query = urlencode({"id_list": ",".join(arxiv_ids[offset:offset + 20]), "max_results": 20})
        req = Request("https://export.arxiv.org/api/query?" + query,
                      headers={"User-Agent": "Academic metadata lookup/1.0"})
        with urlopen(req, timeout=30) as response:
            doc = ET.fromstring(response.read())
        for entry in doc.findall(ATOM + "entry"):
            aid = entry.findtext(ATOM + "id").split("/")[-1].split("v")[0]
            papers[aid] = (entry.findtext(ATOM + "title"), entry.findtext(ATOM + "published"),
                           entry.find(ATOM + "author").findtext(ATOM + "name"))
    output = []
    for row in seeds:
        key = row["research_id"]
        event = official[key.split("-")[-1]]
        aid = ids.get(key)
        rec = {"seed": key, "official": event["name"], "decision": event["decision"], "arxiv": aid,
               "date": None, "status": "unmatched"}
        if aid in papers:
            title, published, first = papers[aid]
            official_author = event["authors"][0]["fullname"]
            rec.update(arxiv_title=title, arxiv_first=first, official_first=official_author)
            same_title = max(SequenceMatcher(None, norm(title), norm(t)).ratio() for t in
                             (row["title"], event["name"])) >= 0.93
            alias = ALIASES.get(str(event["id"]))
            if alias and alias[0] == aid:
                rec["identity_note"] = alias[1]
            if (same_title and norm(first) == norm(official_author)) or "identity_note" in rec:
                day = date.fromisoformat(published[:10])
                rec.update(status="verified", date=day.isoformat(),
                           in_window=date(2025, 11, 6) <= day <= date(2026, 3, 6))
        output.append(rec)
    out = ROOT / "data/seed-dates.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in output), encoding="utf-8")


if __name__ == "__main__":
    main()
