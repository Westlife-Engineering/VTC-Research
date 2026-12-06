"""Read-only unified corpus loader merging the 473-paper 2026 4-venue library with the 17 classic/incremental records."""
from collections import Counter
import json

from extract_mllm_meta import CLASSIC, OVERLAP, library_rows


def load_corpus():
    """Return all 490 deduplicated records with `corpus_split` and MLLM deep-note pointers."""
    overlap_rows = json.loads((CLASSIC / "overlap-map.json").read_text(encoding="utf-8-sig"))
    overlap_by_rid = {r["research_id"]: r for r in overlap_rows}
    if len(overlap_by_rid) != len(OVERLAP):
        raise ValueError("Unexpected overlap-map.json size")

    unified = []
    for row in library_rows():
        item = dict(row)
        item["corpus_split"] = "2026-4venue"
        ov = overlap_by_rid.get(item["research_id"])
        if ov:
            item["has_mllm_deep_note"] = True
            for key in ("mllm_source_id", "mllm_wiki_path", "mllm_pdf_path", "mllm_supplement_paths"):
                item[key] = ov[key]
        else:
            item["has_mllm_deep_note"] = False
        unified.append(item)

    with (CLASSIC / "papers.jsonl").open(encoding="utf-8-sig") as stream:
        classic_rows = [json.loads(line) for line in stream if line.strip()]
    for row in classic_rows:
        item = dict(row)
        item["corpus_split"] = "classic-incremental"
        item["has_mllm_deep_note"] = True
        unified.append(item)

    rids = [r["research_id"] for r in unified]
    if len(unified) != 490 or len(set(rids)) != 490:
        raise ValueError(f"Expected 490 distinct research_ids, got total={len(unified)} distinct={len(set(rids))}")
    deep_count = sum(1 for r in unified if r["has_mllm_deep_note"])
    if deep_count != 22:
        raise ValueError(f"Expected 22 deep-note entries, got {deep_count}")
    return unified


def filter_corpus(rows, *, split=None, bucket=None, venue=None, year=None, deep_note_only=False, methods_only=False):
    """Filter loaded corpus records by split, bucket, venue, year, deep-note status, or compressor method role."""
    out = []
    for r in rows:
        if split is not None and r.get("corpus_split") != split:
            continue
        if bucket is not None and r.get("primary_operator_bucket") != bucket:
            continue
        if venue is not None and r.get("venue") != venue:
            continue
        if year is not None and r.get("year") != year:
            continue
        if deep_note_only and not r.get("has_mllm_deep_note"):
            continue
        if methods_only and r.get("primary_operator_bucket") == "08-analysis-benchmark":
            continue
        out.append(r)
    return out


if __name__ == "__main__":
    corpus = load_corpus()
    splits = Counter(r["corpus_split"] for r in corpus)
    venues = Counter(r["venue"] for r in corpus)
    buckets = Counter(r["primary_operator_bucket"] for r in corpus)
    deep_notes = len(filter_corpus(corpus, deep_note_only=True))
    methods = filter_corpus(corpus, methods_only=True)
    non_na_loc = [r for r in corpus if r.get("compression_location") != "na_non_compressor"]
    assert len(methods) == len(non_na_loc) == 395, f"Mismatch: methods={len(methods)}, non_na_loc={len(non_na_loc)}"
    assert buckets["08-analysis-benchmark"] == 95, f"Expected 95 analysis entries, got {buckets['08-analysis-benchmark']}"
    assert "NeurIPS" not in venues, f"Found non-canonical venue key in {venues}"

    print(
        f"total={len(corpus)} (2026-4venue={splits['2026-4venue']}, classic-incremental={splits['classic-incremental']}) | "
        f"deep_notes={deep_notes} | methods_only={len(methods)} | non_na_location={len(non_na_loc)} | "
        f"08-analysis-benchmark={buckets['08-analysis-benchmark']}"
    )
    print("venues:", dict(sorted(venues.items())))
    print("buckets:", dict(sorted(buckets.items())))
