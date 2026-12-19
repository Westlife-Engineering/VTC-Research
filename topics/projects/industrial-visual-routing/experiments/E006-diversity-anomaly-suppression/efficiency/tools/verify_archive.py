"""Verify the E006 efficiency archive offline with the Python standard library."""
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def check(ok, label):
    if not ok:
        raise ValueError(f"Archive mismatch: {label}")


def read_rows(name):
    with (RESULTS / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_file(folder, name, digest, size=None):
    check(Path(name).name == name, name)
    data = (folder / name).read_bytes()
    check(size is None or len(data) == int(size), name)
    check(hashlib.sha256(data).hexdigest() == digest, name)


def verify_files():
    meta = json.loads((RESULTS / "execution.json").read_text(encoding="utf-8"))
    check((meta["experiment_id"], meta["phase"]) == ("E006", "efficiency"), "run")
    plan = meta["plan"]
    verify_file(ROOT, "PLAN.md", plan["sha256"], plan["bytes"])
    check(len(meta["files"]) == 39, "registered results")
    for filename, digest in meta["files"].items():
        verify_file(RESULTS, filename, digest)
    config = json.loads((RESULTS / "config.json").read_text(encoding="utf-8"))
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    check(hashlib.sha256(canonical.encode()).hexdigest() == meta["config_sha256"], "config")
    source = read_rows("source")
    check(len(source) == len({r["file"] for r in source}) == 29, "source inventory")
    for row in source:
        verify_file(ROOT, row["file"], row["sha256"], row["bytes"])
    raw, evidence = meta["raw"], read_rows("evidence")
    check(meta["files"]["evidence.csv"] == raw["sha256"], "evidence digest")
    check(len(evidence) == len({r["path"] for r in evidence}) == raw["files"] == 415,
          "evidence inventory")
    check(sum(int(r["bytes"]) for r in evidence) == raw["bytes"], "evidence bytes")


def key(row):
    return row["method"], row["stage"], row["fixed"]


def verify_pairs():
    methods = {"P61-160510", "P61-36231", "P53-72463", "P24b"}
    expected = {(m, "main", n) for m in methods for n in ("0", "1", "16", "64")}
    expected.update((m, "segments", "0") for m in methods)
    missing = {("P53-72463", "main", "0"), ("P24b", "main", "1")}
    coverage, health = read_rows("coverage"), read_rows("health")
    check(len(coverage) == 20 and {key(r) for r in coverage} == expected, "matrix")
    check(len(health) == 34 and {key(r) for r in health} == expected, "attempts")
    rejected = [r for r in health if r["status"] == "rejected"]
    check(len(rejected) == 16 and rejected == read_rows("excluded"), "exclusions")
    for pair in coverage:
        k = key(pair)
        attempts = sorted((r for r in health if key(r) == k), key=lambda r: int(r["attempt"]))
        count = int(pair["attempts"])
        check(1 <= count <= 3 and [int(a["attempt"]) for a in attempts] == list(range(1, count + 1)), k)
        ok = k not in missing
        check(pair["status"] == ("accepted" if ok else "exhausted"), k)
        check(ok or count == 3, k)
        outcomes = ["rejected"] * (count - int(ok)) + (["accepted"] if ok else [])
        check([a["status"] for a in attempts] == outcomes, k)
        check(pair["accepted_run"] == (attempts[-1]["run"] if ok else ""), k)
        for suffix in ("", "_warm"):
            check(pair["eligible" + suffix] == (pair["expected" + suffix] if ok else "0"), k)
    check(sum(int(p["eligible"]) for p in coverage) == 6400, "formal requests")
    check(sum(int(p["eligible_warm"]) for p in coverage) == 1080, "warm-up requests")
    decisions = read_rows("decision")
    check(len(decisions) == 3 and {r["method"] for r in decisions} == methods - {"P53-72463"},
          "eligible natural decision baselines")
    for row in decisions:
        ratio = float(row["both_D_p50"]) / float(row["both_candidate_p50"])
        check(math.isclose(ratio, float(row["both_p50_ratio"])) and ratio < 1, row["method"])


if __name__ == "__main__":
    verify_files()
    verify_pairs()
    subprocess.run([sys.executable, "-B", "-I", "-X", "utf8",
                    str(ROOT / "report_tables.py"), "--check"], check=True)
    print("Verified 29 sources, 39 results, 415 evidence references and 18/20 accepted pairs.")
