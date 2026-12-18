"""Inventory E006 extension sources and reconcile them with the review packets.

CSV row counts include the header. Width counts are relative to the first record.
Paths in files.csv and directories.csv are relative to the extension. Supplemental
paths are prefixed with .tmp/e006 and refer to the local evidence root. The
unmatched table includes public supplements, packet-only result members and
aggregate rows for private detail, arrays and packet metadata. Private members
get path and size checks here. The packet evidence audit reads their contents.
"""

import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
from xml.parsers import expat


SOURCE = Path(__file__).resolve().parents[1]
EVIDENCE = SOURCE.parents[5] / ".tmp" / "e006"
CHUNK = 1024 * 1024
ROOT_EXCLUSIONS = {
    "README.md", "REPORT.md", "COMPARISON.md", "INDEX.md",
    "STATIC.md", "RUNBOOK.md", "RESOURCES.md",
}
CACHE_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
CACHE_SUFFIXES = {".pyc", ".pyo", ".o", ".obj", ".so", ".pyd"}
RESULT_SUFFIXES = {".csv", ".tsv", ".json", ".svg", ".xml", ".npy", ".npz", ".gz", ".zip"}
REVIEW_TAGS = {"固定公式 155 项": "F155", "P8 几何": "P8geo"}
REVIEW_ROW = re.compile(
    r"^\| \[([^\]]+)\]\(([^)]+)\) \| [^|]* \| "
    r"([0-9,]+) / ([0-9,]+)[^|]* \| `?([0-9a-f]{16})`? \|$"
)
SHA256 = re.compile(r"[0-9a-f]{64}")
FILES_HEADER = [
    "path", "bytes", "sha256", "format", "read_status", "text_lines",
    "rows", "data_rows", "columns", "min_columns", "max_columns", "width_anomalies",
    "width_histogram", "first_anomaly_end_lines", "packet_count", "packet_matches",
]
DIRECTORIES_HEADER = [
    "path", "direct_files", "files", "bytes", "csv_files", "csv_rows",
    "csv_width_anomalies", "read_issues", "matched_files",
]
UNMATCHED_HEADER = [
    "direction", "status", "packet", "member_or_group", "path", "files", "bytes", "sha256",
]
DISCREPANCIES_HEADER = ["kind", "packet", "path", "detail"]


class DigestReader(io.RawIOBase):
    """Hash every byte as parsers consume the same open file."""

    def __init__(self, file):
        super().__init__()
        self.file = file
        self.digest = hashlib.sha256()
        self.size = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        size = self.file.readinto(buffer)
        self.digest.update(memoryview(buffer)[:size])
        self.size += size
        return size


def state(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def drain(file):
    while file.read(CHUNK):
        pass


def csv_stats(file, delimiter):
    widths = Counter()
    examples = []
    header = None
    reader = csv.reader(file, delimiter=delimiter, strict=True)
    for row in reader:
        width = len(row)
        widths[width] += 1
        if header is None:
            header = width
        elif width != header and len(examples) < 10:
            examples.append(reader.line_num)
    rows = sum(widths.values())
    return {
        "rows": rows,
        "data_rows": max(0, rows - 1),
        "columns": header if header is not None else "",
        "min_columns": min(widths, default=""),
        "max_columns": max(widths, default=""),
        "width_anomalies": rows - widths[header],
        "width_histogram": json.dumps(dict(sorted(widths.items())), separators=(",", ":")),
        "first_anomaly_end_lines": " ".join(map(str, examples)),
    }


def markdown(file, review):
    text_lines = 0
    for line in file:
        text_lines += 1
        if review is None:
            continue
        match = REVIEW_ROW.fullmatch(line.rstrip("\r\n"))
        if match:
            label, path, total, csv_count, digest = match.groups()
            tag = REVIEW_TAGS.get(label, label)
            if tag in review:
                raise ValueError(f"duplicate review row {tag}")
            review[tag] = (safe_relative(path), int(total.replace(",", "")),
                           int(csv_count.replace(",", "")), digest)
    return {"text_lines": text_lines}


def xml_parse(file, svg):
    parser = expat.ParserCreate(namespace_separator=" ")

    def root(name, attributes):
        if svg and name not in {"svg", "http://www.w3.org/2000/svg svg"}:
            raise ValueError(f"expected an SVG element, found {name!r}")
        parser.StartElementHandler = None

    parser.StartElementHandler = root
    while chunk := file.read(CHUNK):
        parser.Parse(chunk, False)
    parser.Parse(b"", True)


def reject_json_constant(value):
    raise ValueError(f"nonstandard JSON value {value}")


def parse_file(file, suffix, review):
    if suffix in {".csv", ".tsv", ".md"}:
        wrapper = io.TextIOWrapper(file, encoding="utf-8-sig", newline="")
        try:
            if suffix == ".md":
                return markdown(wrapper, review)
            return csv_stats(wrapper, "\t" if suffix == ".tsv" else ",")
        finally:
            wrapper.detach()
    if suffix == ".json":
        json.loads(file.read(), parse_constant=reject_json_constant)
    elif suffix == ".py":
        ast.parse(file.read())
    elif suffix in {".xml", ".svg"}:
        xml_parse(file, suffix == ".svg")
    return {}


def read_source(path, label, review, issues):
    suffix = path.suffix.lower()
    record = dict(path=label, format=suffix.lstrip("."), read_status="read")
    try:
        with path.open("rb", buffering=0) as original:
            before = state(os.fstat(original.fileno()))
            raw = DigestReader(original)
            with io.BufferedReader(raw) as buffered:
                try:
                    record.update(parse_file(buffered, suffix, review))
                except (ValueError, UnicodeError, SyntaxError, csv.Error, expat.ExpatError) as exc:
                    record["read_status"] = "parse_error"
                    issues.append(("parse_error", "", label, str(exc)))
                drain(buffered)
            record.update(bytes=raw.size, sha256=raw.digest.hexdigest())
            record["file_state"] = before
            if before != state(path.stat()) or before[2] != raw.size:
                record["read_status"] = "changed"
                issues.append(("changed_during_read", "", label, "file metadata changed while reading"))
    except OSError as exc:
        record["read_status"] = "read_error"
        issues.append(("read_error", "", label, exc.strerror or type(exc).__name__))
    if record.get("width_anomalies"):
        if record["read_status"] == "read":
            record["read_status"] = "width_anomalies"
        issues.append(("width_anomalies", "", label, str(record["width_anomalies"])))
    return record


def safe_relative(value):
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or ".." in path.parts or path.as_posix() != value:
        raise ValueError(f"invalid relative path {value!r}")
    return path


def excluded(path):
    if path.parts[:2] == ("results", "overview"):
        return True
    if len(path.parts) == 1 and path.name in ROOT_EXCLUSIONS:
        return True
    return path.name in CACHE_DIRS or path.suffix.lower() in CACHE_SUFFIXES


def scan_tree(root, prefix, files, directories, issues):
    def visit(directory, relative):
        label = (prefix / relative).as_posix()
        directories.add(label)
        try:
            children = sorted(directory.iterdir())
        except OSError as exc:
            issues.append(("scan_error", "", label, exc.strerror or type(exc).__name__))
            return
        for child in children:
            part = relative / child.name
            if not prefix.parts and excluded(part):
                continue
            if child.name in CACHE_DIRS or child.suffix.lower() in CACHE_SUFFIXES:
                continue
            label = (prefix / part).as_posix()
            try:
                mode = child.lstat().st_mode
            except OSError as exc:
                issues.append(("stat_error", "", label, exc.strerror or type(exc).__name__))
                continue
            if stat.S_ISDIR(mode):
                visit(child, part)
            elif stat.S_ISREG(mode):
                files[label] = child
            else:
                issues.append(("nonregular_source", "", label, "symbolic link or special file"))
    visit(root, PurePosixPath())


def result_file(label):
    path = PurePosixPath(label)
    return (
        path.suffix.lower() in RESULT_SUFFIXES
        and ("results" in path.parts or "detail" in path.parts or label == "grid.csv"
             or path.parts[:2] == (".tmp", "e006"))
    )


def packet_category(member):
    if len(member.parts) == 1:
        return "metadata"
    return member.parts[0]


def packet_match(tag, member, direct, info, fingerprint, records, by_hash, review):
    if direct is not None:
        record = records[direct]
        actual = record.get("bytes"), record.get("sha256")
        if actual != fingerprint or record.get("file_state") != state(info):
            return direct, "conflict"
        return direct, "linked"
    if tag in review and packet_category(member) == "results":
        report = review[tag][0]
        expected = (report.parent / member).as_posix()
        if expected in records:
            record = records[expected]
            if (record.get("bytes"), record.get("sha256")) == fingerprint:
                return expected, "relative_path"
    candidates = by_hash.get(fingerprint, ())
    same_name = [label for label in candidates if PurePosixPath(label).name == member.name]
    matches = same_name or candidates
    if len(matches) == 1:
        return matches[0], "reused_content"
    if len(matches) > 1:
        return "", "ambiguous_content"
    return "", ""


def packet_inventory(manifest, records, source_paths, by_inode, by_hash, review, matches, unmatched, issues):
    tag = manifest.parent.name
    groups = defaultdict(lambda: [0, 0])
    seen = set()
    counters = Counter()
    signature = hashlib.sha256()
    try:
        with manifest.open("r", encoding="utf-8-sig", newline="") as file:
            initial = state(os.fstat(file.fileno()))
            reader = csv.reader(file, strict=True)
            header = next(reader, [])
            if sorted(header) != ["bytes", "file", "sha256"]:
                raise ValueError(f"unexpected manifest header {header!r}")
            name_col, size_col, hash_col = (header.index(field) for field in ("file", "bytes", "sha256"))
            for row in reader:
                if len(row) != len(header):
                    issues.append(("manifest_row_width", tag, "manifest.csv", str(reader.line_num)))
                    continue
                name, size, digest = row[name_col], row[size_col], row[hash_col]
                try:
                    member = safe_relative(name)
                    size = int(size)
                    if size < 0 or SHA256.fullmatch(digest) is None or name in seen:
                        raise ValueError(f"invalid size, hash or duplicate row {name!r}")
                except ValueError as exc:
                    issues.append(("manifest_row", tag, name, str(exc)))
                    continue
                seen.add(name)
                group = packet_category(member)
                if group != "metadata":
                    signature.update(f"{name} {digest}\n".encode())
                    counters["evidence"] += 1
                    counters[member.suffix] += 1
                path = manifest.parent / member
                try:
                    info = path.stat()
                    if not stat.S_ISREG(info.st_mode) or info.st_size != size:
                        raise ValueError(f"manifest bytes {size}, disk bytes {info.st_size}")
                    if group in {"results", "detail"}:
                        equivalent = by_inode.get((info.st_dev, info.st_ino), ())
                        target = path
                        direct = None
                        if group == "results" or len(equivalent) > 1:
                            if path.is_symlink():
                                target = path.resolve(strict=True)
                            direct = source_paths.get(target)
                        if direct is None and len(equivalent) == 1:
                            direct = equivalent[0]
                        label, method = packet_match(
                            tag, member, direct, info, (size, digest), records, by_hash, review
                        )
                        if method == "conflict":
                            issues.append(("public_hash_mismatch", tag, name, label))
                            unmatched.append(("packet", method, tag, name, label, 1, size, digest))
                            continue
                        if group == "results" and method != "linked":
                            raw = read_source(path, name, None, issues)
                            if (raw.get("bytes"), raw.get("sha256")) != (size, digest):
                                issues.append(("packet_result_hash_mismatch", tag, name, ""))
                                unmatched.append(("packet", "conflict", tag, name, label, 1, size, digest))
                                continue
                        if label:
                            matches[label].append((tag, name, method))
                            continue
                        if group == "results" or method:
                            status = method or "packet_only_hash_checked"
                            locator = evidence_path(target)
                            unmatched.append(("packet", status, tag, name, locator, 1, size, digest))
                            continue
                    groups[group][0] += 1
                    groups[group][1] += size
                except (OSError, ValueError) as exc:
                    issues.append(("packet_member", tag, name, str(exc)))
                    unmatched.append(("packet", "missing_or_wrong_size", tag, name, "", 1, size, digest))
            if initial != state(manifest.stat()):
                issues.append(("changed_during_read", tag, "manifest.csv", "manifest metadata changed"))
    except (OSError, UnicodeError, ValueError, csv.Error) as exc:
        issues.append(("manifest_read", tag, "manifest.csv", str(exc)))

    for group, (count, size) in sorted(groups.items()):
        unmatched.append(("packet", "packet_only_path_and_size_checked", tag, group, "", count, size, ""))
    if tag in review:
        path, total, csv_count, digest = review[tag]
        observed = counters["evidence"], counters[".csv"], signature.hexdigest()[:16]
        expected = total, csv_count, digest
        if observed != expected:
            issues.append(("review_receipt_mismatch", tag, path.as_posix(),
                           f"review {expected!r}, manifest {observed!r}"))
    if tag == "P46-mapping" and (counters["evidence"], signature.hexdigest()[:16]) != (
        24, "a03378318541975c"
    ):
        issues.append(("mapping_receipt_mismatch", tag, "manifest.csv", signature.hexdigest()))


def evidence_path(path):
    if path.is_relative_to(EVIDENCE):
        return (PurePosixPath(".tmp/e006") / path.relative_to(EVIDENCE)).as_posix()
    return path.as_posix()


def directory_rows(records, paths):
    totals = defaultdict(Counter)
    for label, record in records.items():
        parent = PurePosixPath(label).parent
        totals[parent.as_posix()]["direct_files"] += 1
        for ancestor in PurePosixPath(label).parents:
            total = totals[ancestor.as_posix()]
            total["files"] += 1
            total["bytes"] += record.get("bytes", 0)
            total["csv_files"] += record["format"] == "csv"
            total["csv_rows"] += record.get("rows", 0) if record["format"] == "csv" else 0
            total["csv_width_anomalies"] += record.get("width_anomalies", 0)
            total["read_issues"] += record["read_status"] != "read"
            total["matched_files"] += record["packet_count"] > 0
    for path in sorted(paths | totals.keys()):
        yield (path, *(totals[path][name] for name in DIRECTORIES_HEADER[1:]))


def write_csv(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def same_bytes(first, second):
    with first.open("rb") as a, second.open("rb") as b:
        while chunk := a.read(CHUNK):
            if chunk != b.read(CHUNK):
                return False
        return not b.read(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new directory outside the sources")
    parser.add_argument("--verify", type=Path, help="byte-compare all outputs to an earlier inventory")
    parser.add_argument("--expect-reviews", type=int, default=100, help="number of review rows, excluding the mapping packet")
    parser.add_argument("--supplement", action="append", default=[], type=Path,
                        help="additional formal evidence file or directory under .tmp/e006")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(SOURCE) or out.is_relative_to(EVIDENCE):
        parser.error("--out must be outside the extension and local evidence")
    if args.verify and out == args.verify.resolve():
        parser.error("--verify must point to a distinct prior inventory")
    for item in args.supplement:
        if not item.resolve().is_relative_to(EVIDENCE):
            parser.error(f"supplement outside local evidence: {item}")
    out.mkdir(parents=True)
    csv.field_size_limit(sys.maxsize)

    directories, files, issues, review = set(), {}, [], {}
    scan_tree(SOURCE, PurePosixPath(), files, directories, issues)
    for item in args.supplement:
        path = item.resolve(strict=True)
        prefix = PurePosixPath(evidence_path(path))
        if path.is_file():
            files[prefix.as_posix()] = path
        else:
            scan_tree(path, prefix, files, directories, issues)
    records = {}
    for number, (label, path) in enumerate(sorted(files.items()), 1):
        records[label] = read_source(path, label, review if label == "REVIEW.md" else None, issues)
        if number % 500 == 0:
            print(f"Read {number}/{len(files)} source files", flush=True)

    source_paths = {path: label for label, path in files.items()}
    by_hash = defaultdict(list)
    by_inode = defaultdict(list)
    for label, record in records.items():
        if result_file(label) and "sha256" in record:
            by_hash[(record["bytes"], record["sha256"])].append(label)
            by_inode[record["file_state"][:2]].append(label)

    matches = defaultdict(list)
    unmatched = []
    packets = EVIDENCE / "tmp" / "rounds"
    actual = {child.name for child in packets.iterdir() if child.is_dir()}
    expected = review.keys() | {"P46-mapping"}
    if len(review) != args.expect_reviews:
        issues.append(("review_count", "", "REVIEW.md", f"expected {args.expect_reviews}, found {len(review)}"))
    for tag in sorted(expected - actual):
        issues.append(("missing_packet", tag, "manifest.csv", ""))
    for tag in sorted(actual - expected):
        issues.append(("unindexed_packet", tag, "manifest.csv", ""))
    for number, tag in enumerate(sorted(actual), 1):
        packet_inventory(packets / tag / "manifest.csv", records, source_paths, by_inode, by_hash,
                         review, matches, unmatched, issues)
        if number % 10 == 0:
            print(f"Checked {number}/{len(actual)} packet manifests", flush=True)
    for label, record in records.items():
        connections = matches.get(label, ())
        record["packet_count"] = len({tag for tag, _, _ in connections})
        if connections:
            record["packet_matches"] = json.dumps(connections, ensure_ascii=False, separators=(",", ":"))
        else:
            if result_file(label):
                unmatched.append(("source", "outside_review_packets", "", "", label, 1,
                                  record.get("bytes", ""), record.get("sha256", "")))

    write_csv(out / "files.csv", FILES_HEADER, (
        [record.get(field, "") for field in FILES_HEADER] for record in records.values()
    ))
    write_csv(out / "directories.csv", DIRECTORIES_HEADER, directory_rows(records, directories))
    write_csv(out / "unmatched.csv", UNMATCHED_HEADER, sorted(unmatched))
    write_csv(out / "discrepancies.csv", DISCREPANCIES_HEADER, sorted(issues))
    print(f"{len(records)} sources, {len(directories)} directories, {len(actual)} packets, "
          f"{len(matches)} matched sources, {len(issues)} issues", flush=True)

    differences = []
    if args.verify:
        for output in sorted(out.iterdir()):
            previous = args.verify / output.name
            if not previous.is_file() or not same_bytes(previous, output):
                differences.append(output.name)
        print(f"Byte comparison: {', '.join(differences) or 'all four tables identical'}", flush=True)
    return int(bool(issues or differences))


if __name__ == "__main__":
    sys.exit(main())
