"""Re-run an allowlisted frozen CPU analysis into an empty private temporary directory.

No register, fetch or GPU work is performed by the local comparison mode.
Use through shared.analyze when retaining a formal receipt.
"""

from __future__ import annotations
import tempfile, sys, gzip, hashlib, re, subprocess
from shared.evidence import R, idrun, parentruns, digest, load, atomic, os, Path
from shared.holdout import check_seal

TOOLS = {
    "rescore.py",
    "pressure.py",
    "rescore_ocr.py",
    "attention_effect.py",
    "comparison.py",
    "independent.py",
    "quality.py",
    "extract.py",
    "factors.py",
    "reading_errors.py",
    "robustness.py",
    "timing_results.py",
    "backend_score.py",
    "bridge_report.py",
    "threshold_precision.py",
    "backend_calibration.py",
    "load_effects.py",
    "target_coverage.py",
    "backend_timing.py",
    "backend_audit.py",
    "backend_stability.py",
    "backend_view.py",
    "backend_comparison.py",
    "backend_figures.py",
    "kernel_summary.py",
    "fronts.py",
    "audit_timing.py",
    "sensitivity.py",
    "development.py",
    "assets.py",
    "allocation_audit.py",
    "timing_anchor.py",
    "erc_alignment.py",
    "substitution.py",
    "substitution_figure.py",
    "operating.py",
    "quality_figures.py",
    "timing_figures.py",
}


def deflated_hash(path):
    h = hashlib.sha256()
    with gzip.open(path, "rb") as fd:
        for block in iter(lambda: fd.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def compare(run):
    cfg = load(run / "config.json")
    receipt = load(run / "complete.json")
    tag = cfg["tag"]
    assert (
        cfg["kind"] == "cpu" and run == idrun(tag) and receipt["config"] == digest(run / "config.json")
    )
    exe, flag, script, output = cfg["exec"]
    assert exe == cfg["interpreter"] and exe in (os.environ["AP"], os.environ["PY"])
    script = Path(script)
    snap = run / "snapshot"
    assert flag == "-u" and script.name in TOOLS and script.resolve().is_relative_to(snap)
    assert cfg["code"][str(script.relative_to(snap))] == digest(script)
    assert Path(output) == run / "outputs"
    for k, h in cfg["code"].items():
        assert digest(snap / k) == h, (tag, k)
    for k, h in cfg["files"].items():
        assert digest(R / k) == h, (tag, k)
    paths = [snap, *[q for q in sorted((snap / "experiments").iterdir()) if q.is_dir()]]
    if exe == os.environ["PY"]:
        paths.append(R / "extra")
    paths.append(Path(os.environ["SRC"]))
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PARENTS=",".join(cfg["parents"]),
        PYTHONPATH=os.pathsep.join(map(str, paths)),
    )
    counts = dict(byte_exact=0, inflated_exact=0, normalized_receipts=0)
    with tempfile.TemporaryDirectory(prefix="recheck-", dir=R / "tmp") as p:
        tmp = Path(p)
        # Replay the immutable config at its original path relative to the output folder.
        (tmp / "config.json").write_bytes((run / "config.json").read_bytes())
        assert digest(tmp / "config.json") == receipt["config"]
        dest = tmp / "outputs"
        dest.mkdir()
        print(tag, script.name, "CPU", flush=True)
        cp = subprocess.run(
            [exe, flag, str(script), str(dest)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if cp.returncode:
            print(cp.stdout[-3000:], file=sys.stderr)
            cp.check_returncode()
        assert set(receipt["outputs"]) == {
            str(f.relative_to(tmp)) for f in dest.rglob("*") if f.is_file()
        }
        for f, entry in sorted(receipt["outputs"].items()):
            old, new = run / f, tmp / f
            assert old.stat().st_size == entry["bytes"] and digest(old) == entry["sha"]
            if digest(new) == entry["sha"]:
                counts["byte_exact"] += 1
            elif f.endswith(".jsonl.gz"):
                assert deflated_hash(new) == deflated_hash(old), (tag, f)
                counts["inflated_exact"] += 1
            elif f.endswith(".checks.json") and script.name == "extract.py":
                a, b = load(old), load(new)
                for checks, path in [(a, old), (b, new)]:
                    counterpart = path.with_name(checks["source"] + ".jsonl.gz")
                    assert checks.pop("scored") == digest(counterpart)
                assert a == b, (tag, f)
                counts["normalized_receipts"] += 1
            else:
                raise AssertionError((tag, f, entry["sha"], digest(new)))
    result = dict(
        run=run.name,
        tag=tag,
        script=script.name,
        outputs=len(receipt["outputs"]),
        completion=digest(run / "complete.json"),
        **counts,
    )
    assert sum(counts.values()) == result["outputs"]
    print(result, flush=True)
    return result


def main():
    assert __debug__
    check_seal()
    local = sys.argv[1] == "--local"
    if local:
        assert len(sys.argv) > 2 and all(re.fullmatch(r"[a-z0-9_-]+", x) for x in sys.argv[2:])
        runs = [idrun(x) for x in sys.argv[2:]]
    else:
        runs = parentruns()
    comparisons = [compare(r) for r in runs]
    if not local:
        atomic(
            Path(sys.argv[1]) / "recheck.json",
            dict(
                compared=comparisons,
                passed=len(comparisons),
                outputs=sum(r["outputs"] for r in comparisons),
                differences=0,
            ),
        )


if __name__ == "__main__":
    main()
