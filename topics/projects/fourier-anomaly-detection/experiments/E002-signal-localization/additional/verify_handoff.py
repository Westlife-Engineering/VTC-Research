"""Check the gpu41 delivery in a fresh checkout. Python 3.8+, no CUDA, E001 or private files."""
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parents[1]
RESULTS = HERE / "results"
DEV = ("extension", "frequency", "mechanism", "sifting", "dispersion", "binding", "postmap", "regrid")
EXTRA = ("parent-final", "cross-weights", "fusion-check", "grid-loss", "readout-check", "migration")
PREFIX = PurePosixPath("topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization")


def read(path):
    return json.loads(path.read_bytes())


def checked(path, expected):
    if HERE not in path.resolve().parents or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"file or checksum mismatch: {path}")
    return path


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream)


def development(name):
    root = RESULTS / name
    pairs = Counter()
    status = Counter()
    for r in rows(root / "tables/paired.csv.gz"):
        key = r["arm"], r["method"], r["control"]
        pairs[key] += 1
        status[r["status"]] += 1
        assert int(r["bootstrap_valid"]) == 2000
        assert int(r["group_increased"]) + int(r["group_decreased"]) == int(r["change_groups"])
        assert r["expected_images"] == r["paired_images"] and r["expected_groups"] == r["paired_groups"]
        assert abs(float(r["candidate_mean"])-float(r["opponent_mean"])-float(r["delta"])) < 2e-12
    assert set(pairs.values()) == {12}
    assert pairs.keys() == {(r["arm"], r["method"], r["control"]) for r in rows(root / "contrasts.csv")}
    assert {k[0] for k in pairs} == set("LMHN")
    expected = (348, 175, 49, 444) if name in ("extension", "postmap", "regrid") else (926, 388, 212, 784)
    for r in rows(root / "main.csv"):
        assert tuple(int(r[k]) for k in ("images_available", "tiny_images_scored",
                     "tiny_groups_scored", "tiny_regions_scored")) == expected
    return len(pairs), status


def source_digest(study):
    # Rebuild the exact set used at closeout, independent of git, torch and run.sh.
    files = {HERE / "PLAN.md", *HERE.glob("*.py"), *HERE.glob("*.sh")}
    for directory in ("tests", "signalops"):
        files.update(p for p in (HERE / directory).iterdir() if p.suffix in (".py", ".cu", ".sh"))
    if study:
        folders = {"additional", "expansion"}
        if study in ("postmap", "regrid", "late-cross"):
            folders.add("postmap")
        elif study != "extension":
            folders.add("explore")
        if study in ("regrid", "binding", "sifting", "dispersion", "mechanism"):
            folders.add(study)
        for folder in folders:
            files.update(p for p in (HERE / folder).rglob("*") if p.suffix in (".py", ".md", ".cu", ".sh"))
        files.update(HERE / (s + ".md") for s in
                     ("ADDITIONAL-RUNS", "EXPLORATION", "HANDOFF", "MIGRATION", study.upper()))
    fingerprints = {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    return hashlib.sha256(json.dumps(fingerprints, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable the structural checks.")
    base = read(RESULTS / "evidence.json")
    totals = Counter()
    receipts = {}
    for name in ("", *DEV, "late-cross", *EXTRA):
        path = RESULTS / name / "evidence.json"
        item = read(path)
        files = item["published" if name else "published_sha256"]
        for filename, h in files.items():
            checked(path.parent / filename, h)
        for filename, h in item.get("code", {}).items():
            checked(HERE / filename, h)
        totals["tables"] += len(files)
        receipts[name] = item
    viewer = read(RESULTS / "frequency-view.json")
    assert viewer["development_only"] and set(viewer["sources"]) == set(DEV)
    checked(HERE / "additional/visual.py", viewer["script"])
    checked(HERE / "additional/decomposition.py", viewer["chart_script"])
    for filename, h in viewer["outputs"].items():
        checked(RESULTS / filename, h)
    for name, h in viewer["sources"].items():
        checked(RESULTS / name / "evidence.json", h)
        pairs, status = development(name)
        totals.update(status)
        totals["pairs"] += pairs
    assert totals["pairs"] == viewer["rows"] == 4020
    assert totals["eligible"] == 46229 and totals["too-few-change-groups"] == 2011
    runs = {receipts[n]["run"] for n in ("", *DEV, "late-cross")}
    assert len(runs) == 10 and all(item["run"] in runs for item in receipts.values())
    for name in ("", *DEV, "late-cross"):
        rec = receipts[name]
        run = read(RESULTS / "runs" / (rec["run"] + ".json"))
        assert run["experiment_id"] == "E002" and run["status"] == "passed"
        assert run["run_id"] == rec["run"] and run["config_hash"] == rec["protocol"]
        parents = [base["run"]] if name else []
        if name in DEV and name != "extension":
            parents.append(receipts["extension"]["run"])
        if name == "binding":
            parents.append(receipts["frequency"]["run"])
        assert run["parent_run_ids"] == parents
        assert source_digest(name) == run["working_tree_hash"], f"source mismatch: {name or 'P0-P3'}"
        assert run["dataset_revision"]["manifest"] == "1e6036696de82592c79fb371f28b7bfb4a45df0123e3726b4da4dc6413180ab8"
        assert rec["plan"] == base["plan"]
        assert set(run["source_records"]) == set(run["authored_source_sha256"])
        for src, h in run["authored_source_sha256"].items():
            checked(HERE / PurePosixPath(src).relative_to(PREFIX), h)
        for src, h in run["evaluator_revision"].items():
            checked((HERE if name else HERE / "signalops") / src, h)
    lock = read(RESULTS / "P3/lock-summary.json")
    assert lock["group_overlap"] == 0 and lock["m"] == 8
    frozen = list(rows(RESULTS / "P3/comparisons.csv"))
    assert len(frozen) == 8 and all(r["fixed_roster_complete"] == "True" for r in frozen)
    assert [(r["arm"], r["candidate"], r["opponent"]) for r in frozen
            if r["confirmation"] == "confirmed"] == [("M", "Q11", "Q01")]
    assert all(r["gate_result"] in ("coverage-area-or-false-open-criterion-failed",
               "fixed-comparison-unconfirmed") for r in frozen)
    cross = receipts["late-cross"]["counts"]
    assert cross["joint_success"] == cross["image_pairs"] == cross["spatial_pairs"] == 29632
    print(f"Verified {len(runs)} gpu41 records, {totals['tables']} published files and "
          f"{totals['pairs']} development comparisons. Frozen P3: 1/8 fixed, 0/8 gated.")


if __name__ == "__main__":
    main()
