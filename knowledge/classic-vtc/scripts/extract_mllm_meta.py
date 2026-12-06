"""Print UTF-8 JSON Lines for the 17 source PDFs. Requires Python 3.11+ and PyMuPDF."""
import hashlib
import json
import sys
import os
from pathlib import Path

import pymupdf

CLASSIC = Path(__file__).resolve().parents[1]
MLLM = Path(os.environ.get("MLLM_ROOT", CLASSIC.parents[2] / "MLLM"))
LIBRARY = MLLM / "maintenance/research/visual-token-compression-research"
IDS = set("S033 S036 S037 S038 S040 S041 S042 S043 S044 S045 S046 S049 S051 S052 S053 S054 S055".split())
OVERLAP = dict(zip("S035 S039 S047 S048 S050".split(),
                   "R2-NEURIPS-151663 R2-CVPR-39417 R2-CVPR-36277 R2-ICLR-10009775 R2-CVPR-39001".split(), strict=True))


def registry():
    sources = json.loads((MLLM / "maintenance/source-registry.json").read_text(encoding="utf-8-sig"))["sources"]
    return {s["source_id"]: s for s in sources}


def source_file(relative):
    path = (MLLM / relative).resolve(strict=True)
    if not path.is_relative_to(MLLM.resolve()) or not path.is_file():
        raise ValueError(f"Invalid MLLM file: {relative}")
    return path


def resolve_asset(row, logical_path):
    """Resolve a validated row's schema-format PDF or card path to its actual file."""
    aliases = {row["pdf_path"]: row["mllm_pdf_path"], row["card_path"]: row["mllm_wiki_path"]}
    return source_file(aliases[logical_path])


def extract(source):
    raw = source["raw_path"]
    entry = next(f for f in source["raw_files"] if f["path"] == raw)
    pdf = source_file(raw)
    with pdf.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with pymupdf.open(pdf) as doc:
        pages = len(doc)
    supplements = [f["path"] for f in source["raw_files"] if f["path"] != raw
                   and f["path"].startswith("raw/papers/") and f["path"].lower().endswith(".pdf")]
    for relative in [source["wiki_path"], *supplements]:
        source_file(relative)
    return dict(mllm_source_id=source["source_id"], title=source["title"],
                mllm_wiki_path=source["wiki_path"], mllm_pdf_path=raw,
                mllm_supplement_paths=supplements, pdf_url=entry["url"], pdf_version=entry["version"],
                registry_pdf_sha256=entry["sha256"], registry_pdf_pages=source.get("pages"),
                pdf_sha256=digest, pdf_bytes=pdf.stat().st_size, pdf_pages=pages)


def library_rows():
    with (LIBRARY / "data/papers.jsonl").open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sources = registry()
    for sid in sorted(IDS):
        print(json.dumps(extract(sources[sid]), ensure_ascii=False))
