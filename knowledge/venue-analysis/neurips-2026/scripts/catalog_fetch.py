"""Retrieve public NeurIPS schedule, abstract export, or selected abstract pages."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

from bs4 import BeautifulSoup
import requests

from catalog_build import ABSTRACT_URL, SCHEDULE_URL, read_jsonl, write_jsonl


def retrieve_abstract_export(output):
    with requests.Session() as session:
        page = session.get(ABSTRACT_URL, timeout=60)
        page.raise_for_status()
        token = re.search(r'name="csrfmiddlewaretoken" value="([^"]+)"', page.text).group(1)
        result = session.post(ABSTRACT_URL, headers={"Referer": ABSTRACT_URL}, timeout=420, data={
            "csrfmiddlewaretoken": token, "format": "0", "posters": "on",
            "resource": "0", "submitaction": "Download Data",
        })
        result.raise_for_status()
        if not result.headers.get("Content-Type", "").startswith("text/csv"):
            raise ValueError("The public export did not return CSV")
        output.write_bytes(result.content)


def page_abstract(row):
    payload = {"official_id": row["official_id"], "title": row["title"], "url": row["venue_url"]}
    try:
        result = requests.get(row["venue_url"], timeout=(10, 30))
        result.raise_for_status()
    except requests.RequestException as error:
        return payload | {"locator": "#abstractText", "abstract": "", "status": str(error)}
    soup = BeautifulSoup(result.text, "html.parser")
    abstract = soup.select_one("#abstractText")
    return payload | {
        "url": result.url,
        "locator": "#abstractText",
        "abstract": abstract.get_text(" ", strip=True) if abstract else "",
        "status": "ok" if abstract else "missing abstract",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("schedule", "abstracts", "pages"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--ids", type=Path, help="Optional newline-separated official IDs")
    args = parser.parse_args()
    if args.source == "schedule":
        result = requests.get(SCHEDULE_URL, timeout=(20, 150))
        result.raise_for_status()
        args.output.write_bytes(result.content)
    elif args.source == "abstracts":
        retrieve_abstract_export(args.output)
    else:
        rows = read_jsonl(args.candidates)
        if args.ids:
            ids = {int(line) for line in args.ids.read_text(encoding="utf-8").splitlines() if line}
            rows = [row for row in rows if row["official_id"] in ids]
        with ThreadPoolExecutor(max_workers=3) as pool:
            outputs = list(pool.map(page_abstract, rows))
        write_jsonl(args.output, outputs)
        print(f"Abstracts returned for {sum(bool(row['abstract']) for row in outputs)}/{len(outputs)} pages")


if __name__ == "__main__":
    main()
