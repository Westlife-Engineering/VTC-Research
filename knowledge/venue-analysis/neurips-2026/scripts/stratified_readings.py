"""Draw the WP2 accessible-paper sample and check its evidence ledger."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
LIB = Path(os.environ.get("MLLM_ROOT", DATA.parents[4] / "MLLM")) / "maintenance/research/visual-token-compression-research"


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def current_frame():
    seeds = {r["official_id"]: r for r in read_rows(DATA / "seed-crosswalk.jsonl")}
    papers = {r["research_id"]: r for r in read_rows(LIB / "data/papers.jsonl")}
    events = {r["official_id"]: r for r in read_rows(DATA / "catalog-candidates.jsonl")}
    with (DATA / "catalog-decisions.tsv").open(encoding="utf-8-sig") as stream:
        core = [r for r in csv.DictReader(stream, delimiter="\t") if r["scope"] == "core"]
    groups = defaultdict(list)
    high = []
    for row in core:
        pid = int(row["official_id"])
        event = events[pid]
        if event["decision"] in ("Accept (oral)", "Accept (spotlight)"):
            high.append(pid)
        elif pid in seeds and (LIB / papers[seeds[pid]["seed_id"]]["pdf_path"]).is_file():
            groups[row["modality"]].append(pid)
    return sorted(high), groups


def select(high, groups):
    draw = {}
    for group, ids in sorted(groups.items()):
        ordered = sorted(ids, key=lambda pid: hashlib.sha256(f"neurips2026-wp2:{pid}".encode()).digest())
        draw[group] = {"eligible": sorted(ids), "selected": ordered[:2]}
    return {"high": sorted(high), "poster_strata": draw}


def main():
    frame = json.loads((DATA / "stratified-frame.json").read_text(encoding="utf-8"))
    sample = select(frame["high"], frame["eligible_by_catalog_modality"])
    print(json.dumps(sample, ensure_ascii=False))
    live_high, live_groups = current_frame()
    if set(live_high) != set(sample["high"]):
        raise SystemExit("Core high-tier set changed; check evidence coverage.")
    if select(live_high, live_groups) != sample:
        print("Current poster frame differs from the initial frozen screening strata.")
    ledger = DATA / "stratified-readings.jsonl"
    if ledger.exists():
        rows = read_rows(ledger)
        selected = set(sample["high"])
        for group in sample["poster_strata"].values():
            selected.update(group["selected"])
        ids = [r["official_id"] for r in rows]
        assert len(ids) == len(set(ids)) and selected == set(ids)
        for group in ("high", "poster"):
            subset = [r for r in rows if r["arm"] == group]
            print(group, {k: dict(Counter(r[k] for r in subset)) for k in
                          ("proof", "discriminating_control", "hardware_time")})


if __name__ == "__main__":
    main()
