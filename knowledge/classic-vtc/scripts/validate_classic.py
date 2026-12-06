"""Validate the classic extension and resolve logical card/PDF keys to read-only originals."""
import hashlib
import json
import re
import runpy
import sys
import unicodedata

from extract_mllm_meta import CLASSIC, IDS, LIBRARY, OVERLAP, extract, library_rows, registry, resolve_asset, source_file

EPIC = {"epic_paradigm_role", "epic_baseline_anchors", "epic_caveats_and_traps", "epic_2026_lineage"}
ANCHOR = {"backbone", "budget_definition", "task_or_suite", "reported_score", "cost_metric",
          "training_exposure", "locator"}
LOCATOR = re.compile(r"\[PDF p\.(\d+)(?:[–-](\d+))? ([^\[\]\n]+)\]")
VENUE_VOCAB = {"CVPR", "ICLR", "ICML", "NEURIPS", "ECCV", "ICCV", "EMNLP", "arXiv"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def norm(title):
    return "".join(c for c in unicodedata.normalize("NFKC", title).casefold() if c.isalnum())


def locator(value, pages):
    match = LOCATOR.fullmatch(value)
    require(match and 1 <= int(match[1]) <= int(match[2] or match[1]) <= pages and match[3].strip(),
            f"invalid PDF locator {value!r} for {pages} pages")


def validate():
    # build_views.verify reads the live schema. Its guarded build() is never called.
    upstream = runpy.run_path(str(LIBRARY / "scripts/build_views.py"))
    schema = upstream["SCHEMA"]
    axes = schema["x-design-axes"]
    require(len(set(axes)) == len(axes) == 13 and set(axes) <= set(schema["required"]), "design axes")
    sources = registry()
    lib = library_rows()
    by_id = {r["research_id"]: r for r in lib}
    require(len(lib) == len(by_id) == 473, "expected 473 distinct library IDs")
    roles = {r["contribution_role"] for r in lib}
    benchmark_roles = {b["role"] for r in lib for b in r["benchmarks"]}
    hashes = {r["pdf_sha256"] for r in lib}
    measured = {}
    for target in lib:
        path = (LIBRARY / target["pdf_path"]).resolve(strict=True)
        require(path.is_relative_to(LIBRARY.resolve()), f"outside library: {path}")
        with path.open("rb") as stream:
            measured[target["research_id"]] = hashlib.file_digest(stream, "sha256").hexdigest()
    hashes.update(measured.values())
    titles = {norm(r["title"]) for r in lib}
    with (CLASSIC / "papers.jsonl").open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    require(len(rows) == len(IDS) and {r["mllm_source_id"] for r in rows} == IDS, "17-paper inventory")
    for field in ("research_id", "title", "pdf_sha256", "pdf_path", "card_path"):
        values = [norm(r[field]) if field == "title" else r[field] for r in rows]
        require(len(set(values)) == len(rows), f"duplicate {field}")
    for row in rows:
        sid = row["mllm_source_id"]
        try:
            meta = extract(sources[sid])
            for key, value in meta.items():
                require(row[key] == value, f"{key} differs from registry or measured original")
            core = {key: value for key, value in row.items() if key in schema["properties"]}
            require(row.keys() == core.keys() | meta.keys() | EPIC, "unexpected or missing extension fields")
            upstream["verify"](core)
            for key, origin in [("pdf_path", "raw_path"), ("card_path", "wiki_path")]:
                require(resolve_asset(row, row[key]) == source_file(sources[sid][origin]), f"unresolved {key}")
            require(row["venue"] in VENUE_VOCAB, f"non-canonical venue {row['venue']!r}")
            require(row["contribution_role"] in roles, "role outside the library grouping vocabulary")
            require(row["research_id"] == f'CL-{row["year"]}-{row["venue"]}-{sid}', "ID/year/venue mismatch")
            require(not row["mechanism_note"].startswith("primary-paper｜"), "redundant primary-paper prefix")
            if row["primary_operator_bucket"] == "08-analysis-benchmark":
                for axis in axes:
                    if axis != "task_coverage":
                        expected = ["na_non_compressor"] if schema["properties"][axis].get("type") == "array" else "na_non_compressor"
                        require(row[axis] == expected, f"08-analysis-benchmark invariant violated on {axis}: {row[axis]!r}")
            require(row["pdf_sha256"] not in hashes and row["registry_pdf_sha256"] not in hashes and
                    norm(row["title"]) not in titles, "473-library overlap")
            require(row["evidence_grade"] == "primary-paper" and row["benchmarks"], "missing primary evidence")
            for b in row["benchmarks"]:
                require(b["role"] in benchmark_roles and all(b[k].strip() for k in ("name", "split", "version")),
                        "incomplete benchmark or unknown grouping role")
            for tag in row["pdf_evidence_locators"]:
                locator(tag, row["pdf_pages"])
            anchors = row["epic_baseline_anchors"]
            require(isinstance(anchors, list) and anchors, "missing baseline anchor")
            for a in anchors:
                require(isinstance(a, dict) and ANCHOR <= a.keys() and
                        all(isinstance(a[k], str) and a[k].strip() for k in ANCHOR), "incomplete anchor")
                locator(a["locator"], row["pdf_pages"])
            require(isinstance(row["epic_paradigm_role"], str) and row["epic_paradigm_role"].strip(), "role")
            for field in ["epic_caveats_and_traps", "epic_2026_lineage"]:
                require(isinstance(row[field], list) and row[field] and
                        all(isinstance(v, str) and v.strip() for v in row[field]), field)
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError(f"{sid}: {error}") from error
    overlap = json.loads((CLASSIC / "overlap-map.json").read_text(encoding="utf8"))
    require(len(overlap) == 5 and {r["mllm_source_id"]: r["research_id"] for r in overlap} == OVERLAP,
            "overlap map IDs")
    for row in overlap:
        original = extract(sources[row["mllm_source_id"]])
        target = by_id[row["research_id"]]
        require(all(row[k] == v for k, v in original.items()), "overlap source metadata")
        require(norm(row["title"]) == norm(target["title"]) and row["library_title"] == target["title"],
                "overlap title")
        for key in ("venue", "year", "primary_operator_bucket"):
            require(row[key] == target[key], f"overlap {key}")
        for key in ("card_path", "pdf_path"):
            require(source_file(row["library_" + key]) == (LIBRARY / target[key]).resolve(), f"overlap {key}")
        require(row["library_pdf_version"] == target["pdf_version"] and row["library_pdf_sha256"] == target["pdf_sha256"]
                and measured[target["research_id"]] == target["pdf_sha256"]
                and row["same_pdf_bytes"] is (original["pdf_sha256"] == target["pdf_sha256"]), "overlap PDF identity")
    print("PASS | 17 classic records | 13 axes | actual PDFs, pointers and locators | 0 SHA/title overlaps against 473 | 5 mappings | 0 errors")


if __name__ == "__main__":
    try:
        validate()
    except (OSError, KeyError, ValueError, TypeError) as exc:
        sys.exit(f"FAIL | {exc}")
