"""Replay a settled quality receipt and prepare an unregistered CPU Run."""
import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal
import gzip
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
from uuid import uuid4

from run_record import archive, digest, read, store


HERE = Path(__file__).resolve().parent
METHODS = {"quality.py", "formal_stats.py", "diagnostics.py"}
RAW = {"arms.json", "done.json", "layouts.jsonl.gz", "pred.jsonl", "resolved.json", "scores.json"}
REPORTS = {"arms.csv", "controls.json", "interactions.json", "paired.json.gz", "thresholds.json"}
COUNTS = (
    "visible_joint", "normal_fpr", "invisible_fpr", "visible_recall",
    "threshold_normal_fpr", "threshold_invisible_fpr", "threshold_visible_recall",
    "visible_type_without_none", "visible_loc_without_none",
)
FLOAT_COLUMNS = {
    "auroc", "threshold", "norm_ratio", "mean_abs_offset", "collision_fraction", "ci_lo", "ci_hi",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified(path, expected):
    require(isinstance(expected, str) and re.fullmatch("[a-f0-9]{64}", expected),
            f"missing or invalid SHA-256 for {path}")
    require(digest(path) == expected, f"SHA-256 mismatch for {path}")


def sealed(path, info):
    verified(path, info["sha256"])
    require(path.stat().st_size == info["size_bytes"], f"size mismatch for {path}")


def quota(root):
    ops = root / ".ops-20270101"
    require(not (ops / "LOW").exists() and read(ops / "latest.json")["remaining"] > 1,
            f"CPU replay paused by quota at {ops}")


def receipt_inputs(path, split):
    original = read(path)
    require(original["split"] == split, f"receipt split differs from explicit scope {split}")
    design = dict(pairs=original["contrasts"], groups=original["groups"],
                  controls=original["controls"], coverage=original["coverage"])
    expected = REPORTS | ({"pairs.csv"} if design["pairs"] else set())
    if design["coverage"]:
        expected.add("coverage.json.gz")
    require(set(original["outputs"]) == expected, "incomplete report output digests")
    require(set(original["analysis"]) == METHODS, "incomplete quality method digests")
    for name, sha in original["analysis"].items():
        verified(HERE / name, sha)
    return original, design


def parent_attempt(attempt, parent, parent_record, split):
    config_path = attempt / "config.json"
    cfg = read(config_path)
    require(parent["kind"] in {"evaluation", "inference"} and parent["status"] == "passed"
            and parent["acceptance"]["passed"] is True and parent["experiment_id"] == "E003"
            and cfg["run_id"] == parent["run_id"] == attempt.parent.name
            and Path(parent["artifact_uri"]).resolve() == attempt.parent,
            f"parent Run is not a passed E003 inference/evaluation: {parent_record}")
    closed = parent["attempts"]
    require(closed and closed[-1]["status"] == "passed"
            and closed[-1]["config"] == parent["config_hash"]
            and closed[-1]["source"] == parent["working_tree_hash"]
            and {f"attempt-{item['index']:02d}" for item in closed}
            == {p.name for p in attempt.parent.glob("attempt-*") if p.is_dir()},
            f"parent Run has unclosed attempts: {parent_record}")
    match = [item for item in closed if item["index"] == cfg["attempt"]]
    config_sha = digest(config_path)
    require(attempt.name == f"attempt-{cfg['attempt']:02d}" and len(match) == 1
            and match[0]["status"] == "passed" and match[0]["ended"]
            and match[0]["config"] == config_sha and match[0]["source"] == cfg["source_sha"]
            and (cfg["e001"], cfg["model"], cfg["data"])
            == (parent["evaluator_revision"], parent["model_revision"], parent["dataset_revision"]),
            f"parent attempt/configuration mismatch: {attempt}")

    manifest = attempt / "evidence.json"
    seal = [item for item in parent["evidence"] if item["uri"] == str(manifest)]
    require(len(seal) == 1 and seal[0]["state"] in {"available", "persisted"},
            f"missing parent attempt evidence seal: {attempt}")
    sealed(manifest, seal[0])
    inventory = read(manifest)
    for name in ("config.json", "source.json", "dispatch.json"):
        sealed(attempt / name, inventory[name])
    verified(attempt / "source.json", cfg["source_sha"])
    dispatch = read(attempt / "dispatch.json")
    jobs = cfg["spec"]["jobs"]
    require(dispatch["passed"] is True and len(jobs) == len(dispatch["results"]),
            f"unaccepted attempt: {attempt}")
    for rank, (job, result) in enumerate(zip(jobs, dispatch["results"], strict=True)):
        require(job["module"] == "study" and job["split"] == split,
                f"quality job differs from split {split} in {attempt}")
        worker = attempt / f"worker-{rank}"
        required = ["dispatch.json", "resolved.json", "done.json"]
        if job["reorder"]:
            required.append("rotated-main.jsonl")
        for name in required:
            sealed(worker / name, inventory[f"{worker.name}/{name}"])
        require(read(worker / "dispatch.json") == result
                and result["accepted"] is True and result["rc"] == 0,
                f"unaccepted worker: {worker}")
    for name in cfg["manifests"]:
        require(re.fullmatch(rf"{split}(?:-seed(?:42|2027))?(?:-(?:main|router|4shot-router))?\.jsonl", name),
                f"manifest outside split {split} in {attempt}: {name}")
    return cfg, config_sha, inventory, seal[0]


def check_sources(root, sources, split, *, require_registered=False):
    parents, attempts, locks, workers = {}, {}, {}, set()
    runs = root / "runs"
    for source in sources:
        worker = Path(source["path"])
        require(worker.is_absolute() and worker == worker.resolve()
                and worker.is_relative_to(runs) and len(worker.relative_to(runs).parts) == 3
                and re.fullmatch(r"worker-(?:0|[1-9][0-9]*)", worker.name)
                and worker not in workers, f"invalid or duplicate receipt worker {worker}")
        workers.add(worker)
        attempt = worker.parent
        run_id = attempt.parent.name
        parent_record = attempt.parent / "run-record.json"
        if run_id not in parents:
            parent = read(parent_record)
            registered = HERE / "results" / "runs" / f"{run_id}.json"
            require(not require_registered or registered.is_file(), f"parent Run is unregistered: {run_id}")
            if registered.is_file():
                require(parent == read(registered), f"registered parent differs: {run_id}")
            parents[run_id] = dict(record=parent, path=str(parent_record), sha256=digest(parent_record))
        if attempt not in attempts:
            attempts[attempt] = parent_attempt(attempt, parents[run_id]["record"], parent_record, split)
            if split == "dev2":
                locks[str(attempt)] = [
                    locked_thresholds(root, job, parents[run_id]["record"]["parent_run_ids"])
                    for job in attempts[attempt][0]["spec"]["jobs"]
                ]
        cfg, config_sha, inventory, _ = attempts[attempt]
        rank = int(worker.name.removeprefix("worker-"))
        require(rank < len(cfg["spec"]["jobs"]) and source["config"] == config_sha
                and set(source["files"]) == RAW, f"incomplete or inconsistent receipt source {worker}")
        for name, expected in source["files"].items():
            entry = inventory[f"{worker.name}/{name}"]
            require(entry["sha256"] == expected, f"receipt and parent disagree for {worker / name}")
            sealed(worker / name, entry)
    require(attempts, "receipt has no source attempts")
    return parents, attempts, locks


def locked_thresholds(root, job, registered_parent_ids):
    """Use only the dev1 selection hash already sealed in the dev2 parent config."""
    require("freeze" in job and "freeze_hash" in job, "dev2 job lacks a frozen dev1 lock")
    path = Path(job["freeze"])
    require(path.is_absolute() and path == path.resolve(), "invalid dev1 lock path")
    verified(path, job["freeze_hash"])
    frozen = read(path)
    lock_condition = (frozen["support_seed"], frozen["reorder"], frozen.get("batch", 3))
    require(lock_condition == (job["support_seed"], job["reorder"], job.get("batch", 3))
            and frozen["decision"].strip(), "dev1 lock condition or decision differs")
    parents, attempts, _ = check_sources(root, frozen["sources"], "dev1", require_registered=True)
    require(parents.keys() <= set(registered_parent_ids),
            "dev1 lock sources are absent from the registered dev2 parent's lineage")
    sources = {}
    for source in frozen["sources"]:
        worker = Path(source["path"])
        rank = int(worker.name.removeprefix("worker-"))
        source_job = attempts[worker.parent][0]["spec"]["jobs"][rank]
        require(lock_condition == (source_job["support_seed"], source_job["reorder"],
                                   source_job.get("batch", 3)), "dev1 lock source condition differs")
        specs = {arm["name"]: arm for arm in source_job["arms"]}
        for name in source["arms"]:
            require(name in specs and name not in sources, f"invalid dev1 lock source arm: {name}")
            sources[name] = specs[name]
    specs = {arm["name"]: arm for arm in frozen["arms"]}
    thresholds = frozen["thresholds"]
    require(len(specs) == len(frozen["arms"]) and specs.keys() == thresholds.keys()
            and all(sources.get(name) == spec for name, spec in specs.items()),
            "dev1 lock arms differ from their source configuration")
    selected = {}
    for arm in job["arms"]:
        name = arm["name"]
        require(specs.get(name) == arm, f"unfrozen dev2 arm: {name}")
        threshold = thresholds[name]
        value = threshold["value"]
        require(threshold["operator"] == ">" and threshold["target_fpr"] == 0.1
                and type(value) in (float, int) and math.isfinite(value), f"invalid dev1 threshold: {name}")
        selected[name] = threshold
    return dict(path=str(path), sha256=job["freeze_hash"], parent_run_ids=sorted(parents),
                thresholds=selected)


def validate_panel_inputs(engine, original, attempts):
    for config, _, _, _ in attempts.values():
        for name, expected in config["manifests"].items():
            verified(engine.MAN / name, expected)
    split, seed = original["split"], original["seed"]
    require(seed in (42, 2027), "unexpected support seed")
    lock_path = engine.ROOT / "data-prep" / "manifest-lock.json"
    lock = read(lock_path)["four_shot"][f"{split}-seed{seed}"]["files"]
    panel, *parts = engine.file_names(split, seed, four=True)
    expected = {panel: engine.LOCK[split], **{name: lock[name]["sha256"] for name in parts}}
    if original["coverage"]:
        mask_lock = engine.ROOT / "data-prep" / "mask-lock.json"
        name = f"{split}-masks.jsonl"
        expected[name] = read(mask_lock)["files"][name]["sha256"]
    for name, sha in expected.items():
        verified(engine.MAN / name, sha)
    return expected


def numeric_equal(left, right):
    return (math.isfinite(left) and math.isfinite(right)
            and math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-15))


def compare_json(left, right, locator):
    require(type(left) is type(right), f"changed type at {locator}")
    if isinstance(left, dict):
        require(left.keys() == right.keys(), f"changed fields at {locator}")
        for key in left:
            compare_json(left[key], right[key], f"{locator}.{key}")
    elif isinstance(left, list):
        require(len(left) == len(right), f"changed list length at {locator}")
        for index, (first, second) in enumerate(zip(left, right, strict=True)):
            compare_json(first, second, f"{locator}[{index}]")
    else:
        equal = numeric_equal(left, right) if isinstance(left, (float, Decimal)) else left == right
        require(equal, f"changed value at {locator}: {left!r} vs {right!r}")


def csv_rows(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        require(fields and len(fields) == len(set(fields)), f"invalid header in {path}")
        rows = []
        for row in reader:
            require(set(row) == set(fields) and None not in row.values(), f"malformed row in {path}")
            for name in row.keys() & FLOAT_COLUMNS:
                if row[name]:
                    row[name] = Decimal(row[name])
            rows.append(row)
    return fields, rows


def compare_report(original, replay, names):
    for name in sorted(names):
        first, second = original / name, replay / name
        if name.endswith(".csv"):
            first_fields, first_rows = csv_rows(first)
            second_fields, second_rows = csv_rows(second)
            require(first_fields == second_fields, f"changed CSV columns in {name}")
            compare_json(first_rows, second_rows, name)
        elif name.endswith(".gz"):
            with gzip.open(first, "rt") as left, gzip.open(second, "rt") as right:
                compare_json(json.load(left), json.load(right), name)
        else:
            compare_json(read(first), read(second), name)


def score_metrics(arms_csv, split, names):
    _, rows = csv_rows(arms_csv)
    for row in rows:
        arm = row["arm"]
        if arm not in names:
            continue
        for name in (*COUNTS, "threshold"):
            unit = "Yes-No logit margin" if name == "threshold" else "workpiece count"
            value = float(row[name]) if name == "threshold" else int(row[name])
            yield dict(name=name, value=value, unit=unit, task="inspection QA",
                       split=split, arm=arm, source=str(arms_csv))


def snapshot(out):
    src = out / "src"
    src.mkdir()
    files = sorted(HERE.glob("*.py")) + [HERE / "with-e001.sh"]
    for path in files:
        shutil.copyfile(path, src / path.name)
    manifest = {path.name: digest(src / path.name) for path in files}
    store(out / "source.json", manifest)
    diff = subprocess.check_output(["git", "diff", "HEAD", "--", "*.py", "with-e001.sh"], cwd=HERE)
    (out / "tracked.diff").write_bytes(diff)
    return manifest


def replay_record(receipt_path, out, arms, root, split):
    started = datetime.now(timezone.utc)
    clock = time.perf_counter()
    require(all(not out.is_relative_to(path) for path in
                (root / "runs", root / "scores", receipt_path.parent, HERE)),
            "choose a new analysis output directory outside runs, scores and existing receipt data")
    quota(root)
    original_sha = digest(receipt_path)
    original, design = receipt_inputs(receipt_path, split)
    names = set(original["arms"])
    metric_arms = set(arms) if arms else names
    require(metric_arms <= names and len(set(arms)) == len(arms), "unknown or duplicate --arm")
    parents, attempts, locks = check_sources(root, original["sources"], split,
                                             require_registered=split == "dev2")
    for name, sha in original["outputs"].items():
        verified(receipt_path.parent / name, sha)
    revisions = {tuple(parent["record"][field] for field in
                       ("model_revision", "dataset_revision", "evaluator_revision"))
                 for parent in parents.values()}
    require(len(revisions) == 1, "parent model, dataset or evaluator revision drift")
    model, dataset, evaluator = revisions.pop()
    e001 = Path(os.environ["E001_EXP"])
    actual_evaluator = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=e001, text=True).strip()
    require(evaluator == actual_evaluator, "E001 evaluator revision drift")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import quality

    manifest_inputs = validate_panel_inputs(quality.e, original, attempts)
    require(quality.e.ROOT.resolve() == root, "wrong E003 evidence root")
    verified(receipt_path, original_sha)
    quota(root)
    out.mkdir()
    source = snapshot(out)
    require(all(source[name] == sha for name, sha in original["analysis"].items()),
            "quality source changed during snapshot")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "-gpu41-" + uuid4().hex
    receipt_copy = out / "original-receipt.json"
    shutil.copyfile(receipt_path, receipt_copy)
    verified(receipt_copy, original_sha)
    config = dict(
        run_id=run_id, original_receipt=str(receipt_path), original_receipt_sha256=original_sha,
        split=original["split"], seed=original["seed"], reorder=original["reorder"],
        batch=original["batch"], n=original["n"], names=sorted(names), metric_arms=sorted(metric_arms),
        design=design, manifests=manifest_inputs, methods=original["analysis"],
        parents={key: {k: v for k, v in value.items() if k != "record"} for key, value in parents.items()},
        attempts={str(path): dict(config_sha256=value[1], evidence=value[3])
                  for path, value in attempts.items()},
        dev1_locks=locks,
    )
    store(out / "config.json", config)
    panel = quality.collect(attempts, names=names)
    require((panel.split, panel.seed, panel.reorder, panel.batch, len(panel.rows))
            == (original["split"], original["seed"], original["reorder"], original["batch"], original["n"])
            and panel.specs == original["arms"] and panel.sources == original["sources"],
            "replayed quality inputs differ from receipt")
    if split == "dev2":
        thresholds = {}
        for worker in original["sources"]:
            path = Path(worker["path"])
            rank = int(path.name.removeprefix("worker-"))
            lock = locks[str(path.parent)][rank]
            verified(Path(lock["path"]), lock["sha256"])
            thresholds.update({name: lock["thresholds"][name] for name in worker["arms"]})
        require(panel.thresholds == thresholds, "dev2 replay did not use the pinned dev1 thresholds")
    quota(root)
    replay = out / "replay"
    quality.report(panel, replay, **design)
    rescored = read(replay / "receipt.json")
    require(rescored.keys() == original.keys() and all(
        rescored[name] == value for name, value in original.items() if name != "outputs"
    ) and set(rescored["outputs"]) == set(original["outputs"]), "replayed receipt differs from original")
    for name, expected in original["outputs"].items():
        verified(receipt_path.parent / name, expected)
        verified(replay / name, rescored["outputs"][name])
    compare_report(receipt_path.parent, replay, original["outputs"])
    loaded = set()
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename and Path(filename).resolve().parent == HERE:
            loaded.add(Path(filename).name)
    for name in loaded | METHODS | {Path(__file__).name, "with-e001.sh"}:
        verified(HERE / name, source[name])
    verified(receipt_path, original_sha)
    acceptance = dict(passed=True, report_files=sorted(original["outputs"]),
                      replayed_arms=len(names), registered_metric_arms=sorted(metric_arms),
                      panel_workpieces=original["n"], parent_runs=len(parents),
                      numeric_tolerance=dict(relative=1e-12, absolute=1e-15))
    store(out / "acceptance.json", acceptance)
    environment = {package: metadata.version(package) for package in ("numpy", "Pillow", "torch")}
    environment.update(python=sys.version.split()[0], executable=sys.executable)
    command = f"cd {shlex.quote(str(HERE))} && " + shlex.join([
        "env", "CUDA_VISIBLE_DEVICES=", "bash", "with-e001.sh", "-m", "analysis_record",
        str(receipt_path), str(out), "--split", split,
        *(argument for arm in arms for argument in ("--arm", arm)),
    ])
    record = dict(
        experiment_id="E003", run_id=run_id, parent_run_ids=sorted(parents),
        label=f"CPU quality replay: {receipt_path.parent.name}", kind="score-only", status="passed",
        artifact_uri=str(out), git_commit=commit, working_tree_hash=digest(out / "source.json"),
        snapshot_uri=str(out / "src"), config_hash=digest(out / "config.json"), command=command,
        model_revision=model, dataset_revision=dataset, evaluator_revision=evaluator,
        hardware=dict(host=platform.node(), device="CPU", gpus=[]), environment=environment,
        gpu_hours=0, started=started.isoformat(), ended=datetime.now(timezone.utc).isoformat(),
        wall_seconds=round(time.perf_counter() - clock, 4), acceptance=acceptance,
        metrics=list(score_metrics(replay / "arms.csv", original["split"], metric_arms)),
        evidence=[archive(out)],
    )
    store(out / "run-record.json", record)
    return out / "run-record.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path, help="Original quality.report receipt.json")
    parser.add_argument("out", type=Path, help="New analysis directory")
    parser.add_argument("--split", choices=("dev1", "dev2"), default="dev1",
                        help="Scope of this replay. dev2 requires already registered dev1 locks and parents.")
    parser.add_argument("--arm", action="append", default=[],
                        help="Include one arm in the Run metrics. Repeat for a subset (default: all).")
    args = parser.parse_args()
    try:
        print(replay_record(args.receipt.resolve(), args.out.resolve(), args.arm,
                            Path(os.environ["LT_ROOT"]).resolve(), args.split))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
