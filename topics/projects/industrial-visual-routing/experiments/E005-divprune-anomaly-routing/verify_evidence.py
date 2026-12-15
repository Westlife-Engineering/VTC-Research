"""Local CPU-only evidence readback for E005 on gpu41, with optional table rebuild."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from protocol import HERE, hashfile, require, version
from summarize_results import ORDER, run, table


def load(path):
    return json.loads(path.read_bytes())


def local(uri, root):
    link = urlsplit(uri)
    require(link.scheme == "ssh" and link.netloc == "gpu41", "expected gpu41 evidence")
    path = Path(link.path).resolve(strict=True)
    require(root in path.parents, "outside private E005 root")
    return path


def validate(root, folder):
    db = {}
    files = size = 0
    for path in sorted((folder / "runs").glob("*.json")):
        record = load(path)
        tag = record["acceptance"]["tag"]
        require(
            tag not in db
            and record["run_id"] == path.stem
            and record["experiment_id"] == "E005",
            "invalid run identity",
        )
        db[tag] = record
        base = local(record["artifact_uri"], root)
        require(
            base.name == path.stem
            and (root / (tag + "-id")).read_text().strip() == path.stem,
            "wrong logical run",
        )
        for item in record["evidence"]:
            h = local(item["uri"], root)
            require(
                h.stat().st_size == item["size_bytes"]
                and hashfile(h) == item["sha256"],
                f"evidence drift {h}",
            )
        manifest = load(base / "artifacts.json")
        require(
            manifest["run"] == base.name
            and hashfile(base / "resolved.json") == record["config_hash"],
            "manifest mismatch",
        )
        known = set()
        for item in manifest["files"]:
            p = (base / item["path"]).resolve(strict=True)
            require(base in p.parents and p not in known, "invalid file path")
            require(
                p.stat().st_size == item["size_bytes"]
                and hashfile(p) == item["sha256"],
                f"raw artifact drift {p}",
            )
            files += 1
            size += item["size_bytes"]
            known.add(p)
        require(
            len(known) == record["acceptance"]["files"]
            and sum(i["size_bytes"] for i in manifest["files"])
            == manifest["bytes"]
            == record["acceptance"]["artifact_bytes"],
            "wrong private file totals",
        )
        if record["acceptance"].get("predictions"):
            rows = 0
            result = load(base / "result.json")
            for name, digest in result["shards"].items():
                raw = base / "shards" / name
                done = raw.with_name(name + ".done.json")
                require(
                    raw.resolve(strict=True) in known
                    and done.resolve(strict=True) in known,
                    "unregistered shard link",
                )
                receipt = load(done)
                require(
                    receipt["sha256"] == digest == hashfile(raw),
                    "inconsistent shard receipt",
                )
                rows += receipt["count"]
            require(rows == record["acceptance"]["predictions"], "shard row count")
        if tag != "temp":
            require(record["evaluator_revision"] == version(), "changed primary scorer")
        duration = sum(a.get("seconds", 0.0) for a in record["attempts"])
        require(abs(duration / 3600 - record["gpu_hours"]) < 1e-9, "time receipt drift")
        print(tag, len(known), "files verified", flush=True)
    snap = Path(os.environ["SNAP"]).resolve()
    for line in (snap / "sha256.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        p = (snap / name).resolve(strict=True)
        require(snap in p.parents and hashfile(p) == digest, "unrecognized snapshot")
        if name.startswith("e005/"):
            require(hashfile(HERE / p.name) == digest, f"changed source {name}")
    return db, files, size


def collect_checks(root, inputs, target):
    """Combine the supplemental outputs. The launch record is kept separate."""
    roles, checks = [], []
    for ds in ORDER:
        values = load(inputs / "stage-audits" / ds / "audit.json")
        expected = {"bank", "cal", "test"} | ({"dev"} if ds == "KSDD2" else set())
        require(
            len(values) == len(expected) and {v["role"] for v in values} == expected,
            "bad roles",
        )
        for item in values:
            require(
                item["dataset"] == ds
                and sum(item.pop("categories").values()) == item["images"],
                "bad audit denominator",
            )
            roles.append(item)
        with (inputs / (ds + "-checks.csv")).open(newline="") as f:
            entries = list(csv.DictReader(f))
        expected_products = set(load(run(root, "cal-" + ds) / "result.json")["cuts"])
        pairs = {("DY", "ST"), ("ST", "V"), ("AN", "V"), ("A_max", "AN")}
        expected_keys = {
            (ds, category, left, right, metric)
            for category in expected_products | {"ALL"}
            for left, right in (pairs if category == "ALL" else {("DY", "ST")})
            for metric in ("micro_recall", "recall", "fpr", "micro_at_05")
        }
        fields = ("dataset", "category", "left", "right", "metric")
        require(
            len(entries) == len(expected_keys)
            and {tuple(x[k] for k in fields) for x in entries} == expected_keys,
            "missing paired contrast",
        )
        checks.extend(entries)
    table(target / "roles.csv", roles)
    table(target / "paired_checks.csv", checks)
    freeze = run(root, "dev") / "result.json"
    require(
        hashfile(freeze) == load(target / "study.json")["dev_sha256"], "freeze drift"
    )
    with (target / "freeze.json").open("xb") as stream:
        stream.write(freeze.read_bytes())


def check_history(root):
    """Revalidate the historical inputs without writing to the earlier worktree."""
    from validate_stage import archive

    scored, _, scored_files = archive("sdscore7")
    verified = 0
    for phase in ("cal", "test"):
        base, _, old_files = archive("sd" + phase + "7")
        for ds in ORDER:
            stage = run(root, phase + "-" + ds)
            previous = load(stage / "regression.json")
            info = previous["summary"]
            require(
                info["historical_run"] == base.name
                and info["historical_score_run"] == scored.name,
                "unmatched historical source",
            )
            key = "outputs/" + ds + "-" + phase + ".jsonl.gz"
            require(
                hashfile(scored / key) == scored_files[key] == info["score_sha256"],
                "changed historical scores",
            )
            verified += 1
            for key, digest in previous["historical_file_sha256"].items():
                require(
                    hashfile(base / key) == old_files[key] == digest,
                    "changed historical shard",
                )
                verified += 1
    print(f"Verified {verified} historic scoring and prediction files.", flush=True)


def rebuild_checks(root, tmp, target):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    for ds in ORDER:
        audit = tmp / "stage-audits" / ds
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(HERE / "audit_inputs.py"),
                "--dataset",
                ds,
                "--cal-run",
                str(run(root, "cal-" + ds)),
                "--out",
                str(audit),
            ],
            check=True,
            env=env,
            stdout=subprocess.DEVNULL,
        )
        for name in ("audit.json", "roles.json"):
            expected = run(root, "synthesis") / "stage-audits" / ds / name
            require(hashfile(audit / name) == hashfile(expected), "role check drift")
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(HERE / "paired_checks.py"),
                "--dataset",
                ds,
                "--out",
                str(tmp / (ds + "-checks.csv")),
            ],
            check=True,
            env=env,
        )
    collect_checks(root, tmp, target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args()
    root = Path(os.environ["R"]).resolve(strict=True)
    folder = HERE / "results"
    db, files, size = validate(root, folder)
    study = load(folder / "study.json")
    resources = load(folder / "resources.json")
    require(
        len(db) == 15 and all(x["status"] == "passed" for x in db.values()),
        "incomplete study",
    )
    require(
        sum(r["acceptance"].get("predictions", 0) for r in db.values())
        == resources["predictions"]
        == 111789,
        "row accounting",
    )
    gpu = sum(r["gpu_hours"] for r in db.values())
    require(abs(gpu - resources["gpu_hours"]) < 1e-8 and gpu < 96, "billing mismatch")
    require(
        study["dev_sha256"] == db["dev"]["acceptance"]["result_sha256"]
        and study["version"] == version(),
        "freeze or version drift",
    )
    for ds, src in study["sources"].items():
        for key, phase in (
            ("calibration", "cal"),
            ("test", "test"),
            ("intervals", "analysis"),
        ):
            require(
                src[key] == db[phase + "-" + ds]["run_id"],
                "table and Run mapping differ",
            )
        require(
            db["test-" + ds]["acceptance"]["cuts_sha256"] == src["cuts_sha256"]
            and db["analysis-" + ds]["acceptance"]["sha256"] == src["interval_sha256"],
            "stage hash drift",
        )
    syn = local(db["synthesis"]["artifact_uri"], root)
    require(
        hashfile(syn / "case-index.json") == study["case_index_sha256"],
        "case index drift",
    )
    public = load(syn / "sources.json")
    for name, digest in public.items():
        path = (HERE / name).resolve(strict=True)
        require(
            HERE in path.parents and hashfile(path) == digest,
            f"public source differs {name}",
        )
    require(
        hashfile(root / "resources.jsonl") == resources["resource_monitor_sha256"],
        "monitor changed",
    )
    if args.rebuild:
        check_history(root)
        with TemporaryDirectory(dir=root / "tmp") as tmp:
            target = Path(tmp) / "tables"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(HERE / "summarize_results.py"),
                    "--out",
                    str(target),
                    "--private",
                    str(Path(tmp) / "audit"),
                ],
                check=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
            rebuild_checks(root, Path(tmp), target)
            for f in target.iterdir():
                require(
                    hashfile(f) == hashfile(folder / f.name), f"table drift {f.name}"
                )
            print("Rebuilt tables match byte for byte.")
    print(
        f"{len(db)} Runs, {files} files, {size} bytes, {gpu:.6f} GPU hours verified on gpu41"
    )


if __name__ == "__main__":
    main()
