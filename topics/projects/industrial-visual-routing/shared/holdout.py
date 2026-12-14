"""Pre-dispatch protocol seal for both model scales and all industrial work points."""

from __future__ import annotations
from shared.evidence import *
from shared.resources import stamp, status
from pathlib import Path
from collections import Counter
import argparse, time, hashlib, subprocess, os

T = Path(os.environ["T"])
LOCK = R / "inputs/industrial-lock.json"


def config_hash(obj):
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def modules():
    core = [
        "driver",
        "specs",
        "jobs",
        "worker",
        "routing",
        "engine",
        "statistics_utils",
        "scoring",
        "evidence",
        "holdout",
        "analyze",
        "resources",
    ]
    analysis = [
        "defects",
        "archives",
        "trodo",
        "inspect_pairs",
        "review_readings",
        "audit_inputs",
        "freeze_blocks",
        "extract",
        "quality",
        "analysis_core",
    ]
    bench = ["choose", "measure", "cohort", "dispatch"]
    for root, names in [
        (T / "shared", core),
        (Path(os.environ["E3"]), analysis),
        (Path(os.environ["E4"]), bench),
    ]:
        for f in names:
            yield root / f"{f}.py"
    for d in ("E1", "E2", "E3", "E4"):
        yield Path(os.environ[d]) / "PLAN.md"
    yield T / "environment.sh"
    yield from sorted((T / "tests").glob("test_*.py"))
    yield Path(os.environ["O"]) / "designs/06-GPU41-INDUSTRIAL-ROUTING/PLAN.md"


def inputs():
    for d in IND:
        for suffix in ("", ".blocks", ".audit", ".near"):
            yield R / "inputs" / (d + suffix + ".json")
    for f in [
        "3B-texts.json",
        "7B-texts.json",
        "timing.json",
        "outside-window.json",
        "TRODO.review.json",
        "audit-independent.json",
    ]:
        yield R / "inputs" / f
    for f in [
        "weights3b.sha256",
        "s2.diff",
        "public/model.log",
        "inference.env",
        "analysis.env",
        "extra.env",
        "inference-complete.env",
        "tools.env",
        "inputs/dataset-identity.json",
        "timing-sample.log",
        "pre-seal-extract.log",
        "union-unit-metrics.log",
        "union-unit-analysis.log",
        "union-cohort.log",
        "final-unit-clock.log",
        "lock-tests.log",
        "inputs/readings-review.log",
        "final-unit-metrics.log",
        "final-unit-analysis.log",
        "final-unit-selectors.log",
    ]:
        yield R / f


def matrix(scale, kind, extras):
    jobs = build(kind, scale, extras)
    counts = Counter()
    by_dataset = {}
    for j in jobs:
        d = j["source"]
        labels = j["labels"]
        assert by_dataset.setdefault(d, labels) == labels and j["split"] == kind
        counts[d] += len(j["ids"])
    for d, labels in by_dataset.items():
        assert set(MAIN) <= set(labels)
        if scale == "3B":
            assert labels == MAIN
        if scale == "7B":
            assert set(M2 + M3 + M4 + list(extras)) <= set(labels)
            assert (set(PRESSURE) <= set(labels)) == (d in ("KSDD2", "TRODO"))
            if d == "TRODO":
                assert set(EXTEND) <= set(labels)
        ids = [x for j in jobs if j["source"] == d for x in j["ids"]]
        assert len(ids) == len(set(ids)) == len(prepared(d, kind))
        assert set(ids) == {s["id"] for s in prepared(d, kind)}
    expected = {
        "test": dict(TRODO=1936, MVTec=1725, VisA=2162, KSDD2=1004),
        "cal": dict(MVTec=2908, VisA=6932, KSDD2=1668),
    }
    assert counts == expected[kind]
    arms = {l: spec(l).dump() for labels in by_dataset.values() for l in labels}
    return dict(
        jobs=config_hash(jobs),
        shards=len(jobs),
        images=dict(counts),
        labels=by_dataset,
        arms=arms,
        total=sum(j["predictions"] for j in jobs),
    )


def seal(iso, receipts):
    assert not LOCK.exists()
    runs = {x: idrun(x) for x in [*receipts, iso]}
    report = runs[iso] / "outputs/decision.json"
    assert (
        digest(report) == load(runs[iso] / "complete.json")["outputs"]["outputs/decision.json"]["sha"]
    )
    times = load(report)
    checks = {name: dict(run=d.name, receipt=digest(d / "complete.json")) for name, d in runs.items()}
    extra = times["extras"]
    assert all(l in map(zlabel, SIZES) for l in extra)
    assert load(R / "inputs/audit-independent.json")["groups"] and all(
        not a["groups_split"] and not a["exact_rgb_cross_split"]
        for a in load(R / "inputs/audit-independent.json")["groups"]
    )
    protocol = dict(
        seed=42,
        reps=2000,
        model=REV,
        precision="B1 BF16 eager",
        mask="binary nonzero, 8-connected components",
        prompt="immutable, see SHA-256 and per-row code points",
        readout="strict digit string, decimal optional, cap 32 invalid",
        cut="per model, arm, source and category: s > order statistic ceil(0.95*n) on train normal calibration",
        statistics="fixed-threshold cohort bootstrap, stratified by class and group. Additional recalibration bootstrap.",
        primary=["C-B", "C-L", "Q-N", "UD-UP", "LD-LP"],
        empty="retained",
        labels_access="no heldout outputs before this lock",
        pixel_tolerance="none",
        parity_tolerance="exact",
        timing_tolerance=0.05,
        iso=times,
        case_sampling="first five per source, category, arm, transition sorted by SHA256(42|case|id), then id",
    )
    matrices = {
        scale: {k: matrix(scale, k, extra if scale == "7B" else []) for k in ["cal", "test"]}
        for scale in REV
    }
    for scale, entries in matrices.items():
        for d in DEF:
            assert entries["cal"]["labels"][d] == entries["test"]["labels"][d]
    m = {str(f.relative_to(Path.cwd())): digest(f) for f in modules()}
    data = {str(p.relative_to(R)): digest(p) for p in inputs()}
    stage = dict(
        protocol=protocol,
        checks=checks,
        matrices=matrices,
        modules=m,
        inputs=data,
        decision=digest(report),
        timestamp=stamp(time.time()),
        resources=status(False),
    )
    atomic(LOCK, stage)
    print(digest(LOCK), extra, {s: {k: m["total"] for k, m in t.items()} for s, t in matrices.items()})


def check_seal():
    seal = load(LOCK)
    for f, h in seal["modules"].items():
        assert digest(Path(os.environ["ROOT"]) / f) == h, f
    for f, h in seal["inputs"].items():
        assert digest(R / f) == h, f
    return seal


def verify(scale, kind, jobs):
    seal = check_seal()
    q = seal["matrices"][scale][kind]
    assert config_hash(jobs) == q["jobs"] and len(jobs) == q["shards"]
    return digest(LOCK)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("decision")
    p.add_argument("parents", nargs="+")
    a = p.parse_args()
    seal(a.decision, a.parents)
