"""Delete the run tree once everything that must survive is in the repository.

    python -m e007.cleanup            # say what is not ready yet, and what would be deleted
    python -m e007.cleanup --delete   # delete <worktree>/.tmp/e007 and write runs/cleanup.json

The plan asks for the whole run tree to go after the tables and the report are checked. This
refuses to delete unless every closeout check passed, the result tables and the report exist,
every number of the report is found in results/, runs/ or configs/, and the two Run records are
registered. The size and file count of every top-level folder are recorded before the deletion,
together with the free space of /home before and after. Scratch of this experiment that ended
up inside the experiment folder (an early rehearsal's tables under ``.tmp/``, byte-code caches)
goes with it; the deliverables are not touched.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

from .common import EXP, R, ROOT, log

RUNS, RESULTS = EXP / "runs", EXP / "results"
STRAY = EXP / ".tmp"  # an early rehearsal wrote its tables here, before the run tree moved to the worktree root
NOTE = RUNS / "cleanup.json"
NEEDED = ("table1_same_config.csv", "table2_native_internal.csv", "table2_mapping_variants.csv", "intervals_table1.csv",
          "intervals_table2.csv", "scores_VisA.csv", "scores_MVTec.csv", "thresholds.csv", "grids.csv", "REPORT.md",
          "reference672_sources.json")


def ready():
    """Why the run tree must stay, as a list; empty when it may go."""
    from .report import verify
    problems = []
    if NOTE.exists():
        problems.append("the run tree was already deleted")
    if not R.is_dir():
        problems.append(f"{R} does not exist")
        return problems
    if R.resolve() != (ROOT / ".tmp" / "e007").resolve() or R.is_symlink():
        problems.append(f"{R} is not the run tree of this worktree")
    with (RUNS / "checks.csv").open(newline="", encoding="utf-8") as fp:
        import csv
        failed = [r["check"] for r in csv.DictReader(fp) if r["status"] == "FAIL"]
    problems += [f"closeout check failed: {name}" for name in failed]
    problems += [f"missing in results/: {name}" for name in NEEDED if not (RESULTS / name).exists()]
    runs = sorted((RESULTS / "runs").glob("*.json"))
    if len(runs) < 2:
        problems.append("the Run records are not registered")
    if (RESULTS / "REPORT.md").exists():
        problems += [f"report number without a source: {token}" for token in verify(RESULTS / "REPORT.md")]
    return problems


def strays():
    """Scratch of this experiment inside the experiment folder, outside the deliverables."""
    found = [p for p in EXP.rglob("__pycache__") if p.is_dir()]
    return sorted(found + ([STRAY] if STRAY.is_dir() else []), key=str)


def sizes():
    """Bytes and file count of every top-level entry of the run tree."""
    out = {}
    for path in sorted(R.iterdir()):
        files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
        out[path.name] = dict(bytes=sum(p.stat().st_size for p in files), files=len(files))
    return out


def free():
    return shutil.disk_usage(ROOT).free


def main(delete):
    if not delete:
        problems = ready()
        log("run tree", R, "ready to delete" if not problems else "NOT ready")
        for name in problems:
            print("  ", name)
        if R.is_dir():
            used = sizes()
            for name, entry in used.items():
                print(f"   {entry['bytes'] / 1e9:8.2f} GB  {entry['files']:7d} files  {name}")
            print(f"   {sum(e['bytes'] for e in used.values()) / 1e9:8.2f} GB  {sum(e['files'] for e in used.values()):7d} files  total")
        for path in strays():
            print(f"   also removed: {path.relative_to(EXP)}")
        return 1 if problems else 0
    problems = ready()
    assert not problems, problems
    used, before = sizes(), free()
    began = time.time()
    shutil.rmtree(R)
    if not any((ROOT / ".tmp").iterdir()):
        (ROOT / ".tmp").rmdir()
    extra = strays()
    for path in extra:
        shutil.rmtree(path)
    after = free()
    record = dict(
        deleted_at=time.strftime("%Y-%m-%d %H:%M:%S %z"), seconds=round(time.time() - began, 1), path=str(R),
        host=os.uname().nodename, by="Claude Code session, on the user's instruction in the E007 plan",
        bytes=sum(e["bytes"] for e in used.values()), files=sum(e["files"] for e in used.values()),
        by_folder={name: dict(gib=round(entry["bytes"] / 2**30, 3), files=entry["files"]) for name, entry in used.items()},
        home_free_gib_before=round(before / 2**30, 2), home_free_gib_after=round(after / 2**30, 2),
        kept_in_repository=["results/", "runs/", "configs/", "e007/", "tests/"],
        also_removed=[str(path.relative_to(EXP)) for path in extra],
        checks_before_deletion="runs/checks.csv; python -m e007.report --verify found no unsourced number")
    NOTE.write_text(json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    log("run tree deleted", R, f"{record['bytes'] / 1e9:.2f} GB", record["files"], "files",
        f"/home free {record['home_free_gib_before']} -> {record['home_free_gib_after']} GiB",
        *(f"also removed {path.relative_to(EXP)}" for path in extra))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete", action="store_true")
    raise SystemExit(main(ap.parse_args().delete))
