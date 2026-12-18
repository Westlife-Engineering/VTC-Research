"""Read-only verification for the selected E006 extension. Python 3.10+, no GPU."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
OVERVIEW = "results/overview/"
MANIFEST = OVERVIEW + "manifest.csv"
SOURCE_SHA = "12f93f7c9641536bb21946a4d5a2079a376ce04e198d206f69e85369990a42c6"
PLAN_SHA = "1abc5c96142d351597480445ed64cf8f4562d4c9"


def require(condition, label):
    if not condition:
        raise ValueError(str(label))


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked_file(root, name, size, sha):
    path = root / name
    require(path.resolve().is_relative_to(root) and not path.is_symlink(), name)
    require(path.is_file() and path.stat().st_size == int(size) and digest(path) == sha, name)


def indexed(rows, key):
    out = {row[key]: row for row in rows}
    require(len(rows) == len(out), f"duplicate {key}")
    return out


def sources():
    manifest = HERE / MANIFEST
    require(digest(manifest) == SOURCE_SHA, manifest)
    inventory = OVERVIEW + "inventory/files.csv"
    summary = indexed(read_rows(manifest), "path")
    checked_file(HERE, inventory, summary[inventory]["bytes"], summary[inventory]["sha256"])
    originals = indexed(read_rows(HERE / inventory) + list(summary.values()), "path")
    require(len(originals) == 6084 and MANIFEST not in originals, "source count")
    originals[MANIFEST] = {"bytes": manifest.stat().st_size, "sha256": SOURCE_SHA}
    require(sum(int(x["bytes"]) for x in originals.values()) == 2853783269, "source bytes")
    return originals


def verify_public(originals):
    delivery = indexed(read_rows(HERE / "archive.csv"), "path")
    require("archive.csv" not in delivery, "self-reference")
    for name, row in delivery.items():
        checked_file(HERE, name, row["bytes"], row["sha256"])
        expected = originals.get(name, {}).get("sha256", "")
        require(row["gpu41_sha256"] == expected, name)
        if expected and row["sha256"] != expected:
            require(name.endswith(".md") and row["category"] == "notes", name)
    kept = delivery.keys() & originals.keys()
    require(len(kept) == 2217, "selected originals")
    require(all(p in kept for p in originals if p.startswith(OVERVIEW)), "overview omitted")
    rounds = indexed(read_rows(HERE / OVERVIEW / "rounds.csv"), "stage")
    require(len(rounds) == 100, "study count")
    for stage, row in rounds.items():
        require(row["report"] in kept and row["protocol"] in kept, stage)
        folder = row["data"]
        require(folder + "README.md" in delivery, stage)
        tables = [p for p in kept if p.startswith(folder) and p.endswith(".csv")]
        require(len(tables) >= 2, stage)
    print(f"Verified {len(delivery)} archive members, 100 reports, protocols and table sets.", flush=True)


def verify_runs(full):
    old = {r["run_id"] for r in read_rows(HERE.parent / "results/run_index.csv")}
    runs = indexed(read_rows(HERE / "results/run_index.csv"), "run_id")
    require(not old.intersection(runs), "old run counted twice")
    require(Counter(r["status"] for r in runs.values()) == {"accepted": 687, "rejected": 3}, "runs")
    accepted_tags = {r["tag"] for r in runs.values() if r["status"] == "accepted"}
    require(len(accepted_tags) == 687, "accepted tag reused")
    rejected = set()
    for name, row in runs.items():
        require(row["artifact_root"] == ".tmp/e006/runs/" + name and Path(name).name == name, name)
        parents = row["parents"].split("|") if row["parents"] else []
        require(set(parents) <= runs.keys() | old, name)
        signature = row["accepted_sha256"]
        replacement = row["replaced_by"]
        if row["status"] == "rejected":
            require(not signature and not row["accepted_bytes"], name)
            new = runs[replacement]
            require(new["status"] == "accepted" and new["tag"] == row["tag"], name)
            require(new["dataset"] == row["dataset"] and new["created_utc"] >= row["created_utc"], name)
            rejected.add(row["tag"])
        else:
            require(not replacement and len(signature) == 64 and int(row["accepted_bytes"]) > 0, name)
        if full:
            directory = full.parents[5] / row["artifact_root"]
            require(directory.resolve().parent == (full.parents[5] / ".tmp/e006/runs").resolve(), name)
            checked_file(directory, "config.json", row["config_bytes"], row["config_sha256"])
            cfg = json.loads((directory / "config.json").read_bytes())
            require((cfg["run"], cfg["tag"], cfg["parents"], cfg["plan"]) ==
                    (name, row["tag"], parents, PLAN_SHA), name)
            created = datetime.fromtimestamp(cfg["created"], tz=timezone.utc)
            require(created.isoformat(timespec="microseconds").replace("+00:00", "Z") == row["created_utc"], name)
            receipt = directory / "accepted.json"
            record = {}
            if signature:
                checked_file(directory, "accepted.json", row["accepted_bytes"], signature)
                record = json.loads(receipt.read_bytes())
                require(record.get("run", name) == name, name)
            else:
                require(not receipt.exists(), name)
                base = full.parents[5] / ".tmp/e006"
                marker = row["tag"] + "-id"
                first = base / "extension/dual_scale/index-rejected-01" / marker
                require(first.read_text().strip() == name, marker)
                require((base / "control" / marker).read_text().strip() == replacement, marker)
            dataset = cfg["scope"].get("dataset", record.get("dataset", ""))
            require(dataset == record.get("dataset", dataset) == row["dataset"], name)
    require(rejected == {"dual-scale-index-" + d for d in ("KSDD2", "MVTec", "VisA")}, "P47")
    print("Verified 690 run references, including the three P47 replacements.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, help="also hash the full gpu41 extension and check its run receipts")
    args = parser.parse_args()
    require(__debug__, "do not use Python optimization flags")
    full = args.full.resolve(strict=True) if args.full else None
    originals = sources()
    verify_public(originals)
    verify_runs(full)
    if full:
        for name, row in originals.items():
            checked_file(full, name, row["bytes"], row["sha256"])
        print("Checked all 6085 original files, 690 configs and 687 receipts. Raw evidence packets excluded.",
              flush=True)
    commands = [
        ("../audit_public6.py",),
        ("operations/compare_results.py", "--verify"),
        ("operations/choice_tables.py", "--verify"),
        ("operations/check_overview.py", "--mode", "numbers"),
    ]
    for command in commands:
        subprocess.run([sys.executable, "-B", *command], cwd=HERE, check=True)


if __name__ == "__main__":
    main()
