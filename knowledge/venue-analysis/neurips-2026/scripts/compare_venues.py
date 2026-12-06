"""Recompute descriptive contrasts in the common four-venue reference slice."""
from collections import Counter
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOL = Path(os.environ.get("MLLM_ROOT", ROOT.parents[3] / "MLLM")) / "maintenance/research/visual-token-compression-research/data/papers.jsonl"
OUT = ROOT / "data/cross-venue.json"
VENUES = ("NEURIPS", "ICLR", "ICML", "CVPR")


def summarize(rows):
    fields = ("primary_operator_bucket", "compression_location", "contribution_role",
              "training_requirement", "scope")
    return {"n": len(rows), **{field: dict(sorted(Counter(row[field] for row in rows).items()))
                               for field in fields}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = POOL.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    report = {"source_sha256": hashlib.sha256(raw).hexdigest(), "venues": {}}
    for venue in VENUES:
        cohort = [row for row in rows if row["venue"] == venue]
        narrow = [row for row in cohort if row["primary_operator_bucket"][:2]
                  in {"01", "02", "03", "04", "05", "06"}]
        report["venues"][venue] = {"all": summarize(cohort), "buckets_01_06": summarize(narrow)}
    if args.check:
        if report != json.loads(OUT.read_text(encoding="utf-8")):
            raise SystemExit("Cross-venue values differ from the frozen extract")
        print("Four-venue extract matches the pinned reference.")
    else:
        OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
