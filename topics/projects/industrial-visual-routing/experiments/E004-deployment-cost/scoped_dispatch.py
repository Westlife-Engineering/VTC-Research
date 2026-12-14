"""Segment-only launch and partial-pair retest, using the preregistered manifest."""

from __future__ import annotations
from dispatch import configure_timing, dispatch
from segment_scope import ADDENDUM, PATCHED_FILE, patch_info, patched, verify_patch
from retest import subset
from timing_health import labels, review
from shared.evidence import idrun, load, R, digest, atomic
from shared.holdout import check_seal, LOCK
from shared.driver import iso
from pathlib import Path
import argparse, os

HOME = Path(os.environ["E4"])
FILES = ("scoped_dispatch.py", "segment_scope.py", "timing_health.py", "retest.py", "check_scope.py")


def current():
    return dict(
        industrial_lock=digest(LOCK),
        amendment=patch_info(HOME / "measure.py"),
        modules={name: digest(HOME / name) for name in FILES},
        cpu_test=digest(R / "qa-scope.log"),
    )


def seal():
    assert not ADDENDUM.exists()
    assert not any(
        (R / (tag + "-id")).exists() for tag in ("parts7", "parts3", "test7", "test3", "time7", "time3")
    )
    check_seal()
    assert "PASS" in (R / "qa-scope.log").read_text()
    doc = dict(
        **current(),
        created=iso(),
        scope="Segments only. Release native layer 0/1 hook handles before generation.",
    )
    atomic(ADDENDUM, doc)
    print(digest(ADDENDUM), doc["amendment"]["generated"], doc["created"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("scale", choices=["7B", "3B"])
    parser.add_argument("--parents", nargs="+", required=True)
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("--devices", type=int, default=8, choices=range(1, 9))
    args = parser.parse_args()
    check_seal()
    proof = load(ADDENDUM)
    for k, v in current().items():
        assert proof[k] == v, k
    runs = [idrun(t) for t in args.parents]
    first = load(runs[0] / "config.json")
    assert first["scale"] == args.scale and first["kind"] == "timing"
    candidates = labels(args.scale)[1:]
    if args.retry:
        assert first["suite"] == "segments"
        ledger, missing = review(runs)
        if not missing:
            print("No eligible repeats remain.")
            return
        selected = subset(first["jobs"], missing)
        candidates = list(dict.fromkeys(t["labels"][1] for t in selected))
    else:
        assert first["suite"] == "main"
        assert all((p / "complete.json").is_file() for p in runs)
    run = configure_timing(args.tag, args.scale, "segments", args.parents, candidates)
    cfg = load(run / "config.json")
    amend = proof["amendment"]
    src = run / "snapshot/bench/measure.py"
    output = run / "snapshot" / PATCHED_FILE
    with output.open("x") as f:
        f.write(patched(src))
    cfg.update(worker=amend["worker"], amendment=amend)
    cfg["files"]["inputs/segment-scope.json"] = digest(ADDENDUM)
    cfg["code"][PATCHED_FILE] = digest(output)
    verify_patch(run, cfg)
    if args.retry:
        assert cfg["files"] == first["files"] and cfg["amendment"] == first["amendment"]
        cfg.update(
            jobs=selected,
            eligibility=ledger,
            retry_policy="first clean complete segment pair, with warm-up and a new process",
            parent_receipts={r.name: digest(r / "complete.json") for r in runs},
        )
    atomic(run / "config.json", cfg)
    print(iso(), run, len(cfg["jobs"]), sum(t["predictions"] for t in cfg["jobs"]), flush=True)
    dispatch(run, min(args.devices, len(cfg["jobs"])))


if __name__ == "__main__":
    main()
