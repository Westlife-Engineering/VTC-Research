"""Read-only E006 expert evidence and cost tables, sourced from accepted CPU runs."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from math import fsum, isfinite
from pathlib import Path
import struct

import numpy as np

from common6 import DS, HERE, cohort, digest, grouped, hashfile, keyset, load, require, run_dir, sha
from expert_assets import fingerprint, verify_assets
from industrial6 import ASSETS, index, tag


BACKBONES = {
    "WideResNet50": ("patchcore", "patchcore_reference_encode", "patchcore_index", 224, 28),
    "DINOv2-S-14": ("dino", "dino_reference_encode", "dino_index", 672, 48),
}
ARMS = {
    "PatchCore224": ("WideResNet50", None),
    "AnomalyDINO672": ("DINOv2-S-14", None),
    "DINO192": ("DINOv2-S-14", "dino192"),
    "PC_MAP_1": ("WideResNet50", "pc_map_1"),
    "PC_MAP_5": ("WideResNet50", "pc_map_5"),
}
BANK_TIMINGS = {
    "wall", "patchcore_reference_encode", "patchcore_index", "dino_reference_encode", "dino_index",
}
QUERY_TIMINGS = {
    "load_rgb", "patchcore_encode", "patchcore_search", "dino_encode", "dino_search",
    "map_select_readout", "total_with_output",
}
BANK_FILES = {"patchcore.index", "dino.index", "patchcore_coreset_rows.npy"}
IDENTITY_KEYS = ("id", "sha256", "pixel_sha")


def _within(root, relative):
    relative = Path(relative)
    require(not relative.is_absolute() and ".." not in relative.parts, f"unsafe evidence path {relative}")
    path = (root / relative).resolve(strict=True)
    require(root.resolve() in path.parents and path.is_file(), f"misplaced evidence {path}")
    return path


def _times(record, keys):
    require(record.keys() == keys and all(isfinite(v) and v >= 0 for v in record.values()),
            "expert timing schema")


def _image_key(row):
    return {k: row[k] for k in IDENTITY_KEYS}


def _image_matches(actual, known):
    require(_image_key(actual) == _image_key(known)
            and Path(actual["path"]).resolve() == Path(known["image_path"]).resolve(),
            f"expert image identity {known['id']}")
    if "size" in actual:
        require(actual["size"] == known["size"] and actual["exif_orientation"] == known["orientation"],
                f"expert image geometry {known['id']}")


@lru_cache(maxsize=1)
def _area_weights():
    # Each source patch spans 24 units and each target cell spans 28 on a common axis.
    weights = np.zeros((24, 28), dtype=np.int64)
    for target, patch in np.ndindex(weights.shape):
        weights[target, patch] = len(range(max(target * 28, patch * 24),
                                           min((target + 1) * 28, (patch + 1) * 24)))
    require(np.all(weights.sum(axis=1) == 28), "misaligned PatchCore and Qwen grids")
    return weights


def _outputs(pc, dino):
    """Rebuild the frozen decisions from raw distances, without the adapter's map helpers."""
    require(pc.shape == (28, 28, 5) and dino.shape == (48, 48)
            and np.isfinite(pc).all() and np.isfinite(dino).all()
            and np.all(pc >= 0) and np.all(dino >= 0)
            and np.all(pc[:, :, 1:] >= pc[:, :, :-1]), "invalid expert distance grid")
    pooled = np.maximum.reduce([dino[r::2, c::2] for r in (0, 1) for c in (0, 1)])
    weights = _area_weights()
    heatmaps = {
        "dino192": pooled,
        "pc_map_1": weights @ pc[:, :, 0].astype(np.float64) @ weights.T / 784,
        "pc_map_5": weights @ (pc.sum(axis=-1, dtype=np.float64) / 5) @ weights.T / 784,
    }
    top = np.sort(dino.ravel().astype(np.float64))[:-24:-1]
    scores = {"PatchCore224": float(pc[:, :, 0].max()), "AnomalyDINO672": float(top.mean())}
    orders = {arm: np.argsort(-array.ravel(), kind="stable")[:192] for arm, array in heatmaps.items()}
    return scores, heatmaps, orders


def _audit_arrays(file, row, shapes):
    require(hashfile(file) == row["npz"]["sha256"], f"expert NPZ SHA {file}")
    with np.load(file, allow_pickle=False) as data:
        pc, dino = data["pc_neighbors"], data["dino_raw"]
        require(pc.dtype == dino.dtype == np.float32, f"expert distance precision {file}")
        scores, heatmaps, orders = _outputs(pc, dino)
        require(scores == row["scores"], f"expert direct score mismatch {file}")
        fields = {"pc_neighbors", "pc_neighbor_ids", "dino_raw", "dino_neighbor_ids"}
        for arm, heat in heatmaps.items():
            heat_key, order_key = f"{arm}_heatmap", f"{arm}_order"
            fields.update((heat_key, order_key))
            require(heat.dtype == data[heat_key].dtype and np.array_equal(heat, data[heat_key])
                    and data[order_key].dtype == np.int32 and np.array_equal(orders[arm], data[order_key]),
                    f"expert selector replay {arm} {file}")
        for backbone, distances, key in (("patchcore", pc, "pc_neighbor_ids"),
                                          ("dino", dino, "dino_neighbor_ids")):
            ids = data[key]
            require(ids.shape == distances.shape and ids.dtype == np.int32 and ids.min() >= 0
                    and ids.max() < shapes[backbone][0], f"expert neighbor address {file}")
        require(set(data.files) == fields, f"wrong expert NPZ fields {file}")


def _audit_bank(report, category, refs, prefix, verify, checked_files):
    ds, protocol = report["dataset"], report["protocol_sha256"]
    bank = report["bank"]
    root = ASSETS / "banks" / prefix / ds / category
    file = root / "bank.json"
    saved = load(file)
    require(Path(bank["path"]) == file and bank["sha256"] == hashfile(file)
            and saved == {k: v for k, v in bank.items() if k not in ("path", "sha256", "reused")},
            f"expert bank receipt {file}")
    binding = dict(dataset=ds, product=category, protocol_sha256=protocol, references=list(map(_image_key, refs)))
    require(saved["binding"] == binding and saved["binding_sha256"] == fingerprint(binding),
            f"expert bank binding {file}")
    require(saved["shapes"] == {"dino": [len(refs) * 2304, 384], "patchcore": [len(refs) * 784 // 10, 1024]}
            and set(saved["files"]) == BANK_FILES, f"expert bank dimensions {file}")
    _times(saved["timings_s"], BANK_TIMINGS)
    require(fsum(v for k, v in saved["timings_s"].items() if k != "wall") <= saved["timings_s"]["wall"],
            f"expert bank timing sums {file}")
    for actual, known in zip(saved["references"], refs, strict=True):
        _image_matches(actual, known)
    for name, entry in saved["files"].items():
        asset = _within(root, name)
        stat = asset.stat()
        require(stat.st_size == entry["bytes"], f"expert bank bytes {asset}")
        identity = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, entry["sha256"]
        if identity in checked_files:
            continue
        if verify:
            require(hashfile(asset) == entry["sha256"], f"expert bank SHA {asset}")
        if name.endswith(".index"):
            n, dim = saved["shapes"][name.removesuffix(".index")]
            with asset.open("rb") as handle:
                signature, width, count = struct.unpack("<4siq", handle.read(16))
            require((signature, width, count) == (b"IxF2", dim, n) and stat.st_size == 45 + n * dim * 4,
                    f"unexpected FAISS index format {asset}")
        else:
            chosen = np.load(asset, allow_pickle=False)
            require(chosen.shape == (saved["shapes"]["patchcore"][0],) and chosen.dtype == np.int64
                    and chosen.min() >= 0 and chosen.max() < len(refs) * 784, f"expert coreset indexing {asset}")
        checked_files.add(identity)
    return bank


def _audit_shard(file, receipt, stage, ds, phase, refs, expected, protocol, verify, checked_files):
    report = load(file)
    category = report["product"]
    require(receipt["sha256"] == hashfile(file) and receipt["manifest"] == str(file)
            and report["run_id"] == receipt["src"] == stage.name and report["schema"] == 1
            and report["dataset"] == receipt["dataset"] == ds and report["phase"] == receipt["phase"] == phase
            and report["product"] == receipt["product"] and report["placement"]["CUDA_VISIBLE_DEVICES"] == ""
            and report["protocol_sha256"] == receipt["protocol"] == fingerprint(report["protocol"]) == protocol,
            f"expert shard identity {file}")
    require(report["protocol"]["runtime"]["device"] == "cpu"
            and report["protocol"]["runtime"]["cpu_threads"] == 4, "expert shard CPU binding")
    bank = _audit_bank(report, category, refs[category], "smoke" if phase == "smoke" else "formal", verify,
                       checked_files)
    require(receipt["bank"] == bank["sha256"] and report["references"] == bank["references"], "expert bank join")
    input_file = stage / "input.json" if phase == "smoke" else file.parents[2] / "input.json"
    require(report["input"]["path"] == str(input_file) and report["input"]["sha256"] == hashfile(input_file),
            "expert shard input SHA")
    inputs = load(input_file)
    require(inputs.get("dataset", ds) == ds and inputs.get("phase", phase) == phase
            and inputs["product"] == category, "expert input phase")
    for actual, known in zip(inputs["references"], refs[category], strict=True):
        _image_matches(actual, known)
    accepted = {}
    for offset, (row, input_row) in enumerate(zip(report["queries"], inputs["queries"], strict=True)):
        sid = row["id"]
        sample = expected[sid]
        require(sample["category"] == category and sid not in accepted, "expert shard product or duplicate")
        _image_matches(row, sample)
        _image_matches(input_row, sample)
        path = _within(file.parent, row["npz"]["path"])
        require(path == file.parent / "queries" / f"{offset:06d}.npz"
                and path.stat().st_size == row["npz"]["bytes"], f"expert NPZ identity {path}")
        require(set(row["scores"]) == {"PatchCore224", "AnomalyDINO672"}
                and all(isfinite(x) for x in row["scores"].values()), f"invalid expert scores {path}")
        timing = row["timings_s"]
        _times(timing, QUERY_TIMINGS)
        require(fsum(v for k, v in timing.items() if k != "total_with_output") <= timing["total_with_output"],
                f"expert query timing sums {sid}")
        if verify:
            _audit_arrays(path, row, bank["shapes"])
        accepted[sid] = dict(path=str(path), sha256=row["npz"]["sha256"], scores=row["scores"], index=offset,
                             source=stage.name, bank=bank["sha256"], image=sample["sha256"],
                             product=category, timings=timing)
    require(accepted and accepted == receipt["records"] and receipt["keys"] == keyset([expected[s] for s in accepted]),
            f"expert receipt coverage or ordering {file}")
    return report, accepted


def _smoke(verify, checked_files):
    stage = run_dir("expert-smoke")
    rec = load(stage / "accepted.json")
    attempt = stage / rec["attempt"]
    file = attempt / "out/manifest.json"
    refs, rows = cohort("KSDD2", "smoke")
    report, accepted = _audit_shard(file, rec, stage, "KSDD2", "smoke", refs,
                                    {r["id"]: r for r in rows}, rec["protocol"], verify, checked_files)
    require(len(rows) == len(accepted) == rec["count"] == 16 and rec["keys"] == keyset(rows)
            and list(accepted) == [r["id"] for r in rows], "expert smoke population")
    source = attempt / "source"
    adapter = report["protocol"]["adapter_sha256"]
    require(set(adapter) == {"expert.py", "expert_assets.py", "expert_maps.py", "expert_verify.py"}
            and set(rec["hashes"]) == {*adapter, "experts/assets.json"}
            and all(rec["hashes"][name] == hashfile(source / name) == hashfile(HERE / name)
                    for name in rec["hashes"])
            and all(rec["hashes"][name] == value for name, value in adapter.items()), "expert frozen source")
    lock = load(source / "experts/assets.json")
    require(report["protocol"]["assets"] == lock, "expert asset lock")
    if verify:
        require(verify_assets(ASSETS) == lock, "expert asset audit")
        for name, upstream in lock["repositories"].items():
            commit = load(ASSETS / "api" / f"{name}.commit.json")
            require(commit["sha"] == upstream["commit"] and commit["commit"]["tree"]["sha"] == upstream["tree"]
                    and commit["url"] == f"https://api.github.com/repos/{upstream['repository']}/commits/{upstream['commit']}",
                    f"expert source origin {name}")
    require(report["upstream_regression"] == rec["regression"]
            and (attempt / "rc").read_text().strip() == "0", "expert smoke process receipt")
    regression = _regression(file.parent, report, verify)
    return attempt, file, report, accepted, regression


def _regression(out, report, verify):
    entry = report["upstream_regression"]
    file = _within(out, entry["path"])
    evidence = load(file)
    require(hashfile(file) == entry["sha256"] and evidence["passed"] is True
            and evidence["patchcore_same_coreset_rows"] is True and evidence["device"] == "cpu"
            and evidence["protocol_sha256"] == report["protocol_sha256"]
            and evidence["reference_ids"] == [row["id"] for row in report["references"]]
            and evidence["diff_tolerance"] == {"dino": 1e-7, "patchcore": 1e-5},
            "expert upstream comparison receipt")
    queries = [report["queries"][i] for i in (0, len(report["queries"]) // 2)]
    rows = []
    for i, (check, query) in enumerate(zip(evidence["checks"], queries, strict=True)):
        require(check["id"] == query["id"] and query["scores"] == check["scores_adapter"]
                and query["npz"]["sha256"] == check["adapter_arrays_sha256"], "expert regression sample binding")
        pc_name = f"pc-upstream-{i:04d}.npz"
        dino_name = f"anomaly_maps/seed=42/{report['product']}/test/good/{i:04d}.npy"
        files = check["upstream_arrays"]
        require(set(files) == {pc_name, dino_name}, "upstream array roster")
        paths = {name: _within(file.parent, name) for name in files}
        if verify:
            require(all(hashfile(paths[k]) == value for k, value in files.items()), "upstream array SHA")
            with np.load(paths[pc_name], allow_pickle=False) as values:
                pc1, pc5 = values["patchcore_1nn"], values["patchcore_5nn"]
            dino = np.load(paths[dino_name], allow_pickle=False)
            readouts, _, orders = _outputs(pc5, dino)
            readouts["PatchCore224"] = float(pc1.max())
            with np.load(_within(out, query["npz"]["path"]), allow_pickle=False) as raw:
                pairs = {
                    "patchcore_1nn_max_abs_diff": (raw["pc_neighbors"][:, :, 0], pc1),
                    "patchcore_5nn_max_abs_diff": (raw["pc_neighbors"], pc5),
                    "dino_map_max_abs_diff": (raw["dino_raw"], dino),
                }
                require(all(np.shape(a) == np.shape(b)
                            and float(np.max(np.abs(a.astype(np.float64) - b))) == check[k]
                            for k, (a, b) in pairs.items()), "upstream raw error replay")
                require(all(np.array_equal(raw[f"{name}_order"], value) for name, value in orders.items()),
                        "upstream selector replay")
            require(readouts == check["scores_upstream"], "upstream direct readout replay")
        errors = {
            key: check[key]
            for key in ("patchcore_1nn_max_abs_diff", "patchcore_5nn_max_abs_diff", "dino_map_max_abs_diff",
                        "patchcore_score_abs_diff", "dino_score_abs_diff")
        }
        require(check["order_equal"] == {"dino192": True, "pc_map_1": True, "pc_map_5": True}
                and all(0 <= err <= evidence["diff_tolerance"][k.split("_")[0]] for k, err in errors.items())
                and errors["patchcore_score_abs_diff"] == abs(query["scores"]["PatchCore224"]
                                                           - check["scores_upstream"]["PatchCore224"])
                and errors["dino_score_abs_diff"] == abs(query["scores"]["AnomalyDINO672"]
                                                      - check["scores_upstream"]["AnomalyDINO672"]),
                "upstream numeric limits")
        rows.append(dict(source_dataset="KSDD2", source_category=report["product"], source_phase="smoke",
                         source_run=report["run_id"], sample_id=query["id"],
                         reference_images=len(evidence["reference_ids"]), all_orders_equal=True,
                         patchcore_coreset_equal=True, evidence_sha256=entry["sha256"], **errors))
    if verify:
        from PIL import Image
        identities = {name: records for name, records in (("references", report["references"]), ("queries", queries))}
        canonical = evidence["dino_canonical_inputs"]
        require(len(canonical) == len(report["references"]) + len(queries), "upstream canonical input roster")
        for role, records in identities.items():
            split = "train" if role == "references" else "test"
            for i, row in enumerate(records):
                name = f"{i:04d}.png"
                key = canonical[f"{role}/{name}"]
                fixture = _within(file.parent, f"dino_inputs/{report['product']}/{split}/good/{name}")
                with Image.open(fixture) as image:
                    require(image.mode == "RGB" and image.size == (672, 672)
                            and key["id"] == row["id"] and sha(image.tobytes()) == key["rgb_sha256"],
                            "upstream DINO fixture replay")
    return rows


def _interval_seconds(intervals):
    """Union of observed worker intervals, including overlap across shard processes."""
    elapsed = 0.
    last = float("-inf")
    for start, end in sorted(intervals):
        elapsed += max(0., end - max(start, last))
        last = max(end, last)
    return elapsed


def _attempts(job, chosen, product, source, report, stage_window):
    rows = []
    for attempt in sorted(job.glob("attempt-*")):
        launch_path, exit_path = attempt / "launch.json", attempt / "exit.json"
        if not launch_path.is_file():
            require(attempt != chosen and not exit_path.exists(), f"missing expert launch {attempt}")
            rows.append(dict(category=product, run_id=report["run_id"], source_phase=report["phase"],
                             shard=job.name, attempt=attempt.name, elected=False, rc=None,
                             start_utc_unix_s=None, end_utc_unix_s=None, worker_wall_s=None,
                             thread_limit=4, launch_sha256=None, exit_sha256=None))
            continue
        launch = load(launch_path)
        args = launch["cmd"]
        config = {"--device": "cpu", "--threads": "4", "--assets": str(ASSETS),
                  "--dataset": report["dataset"], "--phase": report["phase"], "--run-id": report["run_id"],
                  "--output-dir": str(attempt / "out"), "--manifest": str(job / "input.json")}
        require(str(source / "expert.py") in args and all(args[args.index(k) + 1] == v for k, v in config.items())
                and launch["env"]["CUDA_VISIBLE_DEVICES"] == ""
                and launch["env"]["OMP_NUM_THREADS"] == launch["env"]["MKL_NUM_THREADS"]
                == launch["env"]["OPENBLAS_NUM_THREADS"] == "4", f"expert attempt invocation {attempt}")
        start = launch["start"]
        finish = load(exit_path) if exit_path.exists() else {}
        end, rc = finish.get("end"), finish.get("rc")
        require(isfinite(start) and stage_window[0] <= start <= stage_window[1]
                and (end is None or isfinite(end) and start <= end <= stage_window[1])
                and (attempt != chosen or rc == 0 and end is not None), f"expert attempt clocks {attempt}")
        rows.append(dict(category=product, run_id=report["run_id"], source_phase=report["phase"],
                         shard=job.name, attempt=attempt.name, elected=attempt == chosen, rc=rc,
                         start_utc_unix_s=start, end_utc_unix_s=end,
                         worker_wall_s=None if end is None else end - start, thread_limit=4,
                         launch_sha256=hashfile(launch_path), exit_sha256=hashfile(exit_path) if finish else None))
    require(sum(item["elected"] for item in rows) == 1, f"elected expert attempt {job}")
    return rows


def _shard_row(file, report, records, elected, source_phase):
    timing = report["timings_s"]
    _times(timing, {"model_load", "bank_build_or_reuse", "before_regression"}
           | ({"upstream_regression"} if source_phase == "smoke" else set()))
    spent = fsum(q["timings"]["total_with_output"] for q in records.values())
    require(timing["model_load"] + timing["bank_build_or_reuse"] + spent <= timing["before_regression"]
            and timing["before_regression"] + timing.get("upstream_regression", 0) <= elected["worker_wall_s"],
            "expert shard timing sums")
    return dict(category=report["product"], run_id=report["run_id"], source_phase=source_phase,
                shard=elected["shard"], attempt=elected["attempt"], queries=len(records),
                query_output_bytes=sum(r["npz"]["bytes"] for r in report["queries"]),
                bank_reused=report["bank"]["reused"], bank_sha256=report["bank"]["sha256"],
                input_sha256=report["input"]["sha256"], manifest_sha256=hashfile(file),
                manifest_path=str(file), protocol_sha256=report["protocol_sha256"],
                query_sequence_sha256=digest([[sid, r["image"], r["sha256"]] for sid, r in records.items()]),
                model_load_worker_s=timing["model_load"], bank_open_worker_s=timing["bank_build_or_reuse"],
                upstream_regression_worker_s=timing.get("upstream_regression", 0.),
                query_worker_s=spent, worker_wall_s=elected["worker_wall_s"])


def _smoke_attempt(attempt, report):
    start, end = [float((attempt / key).read_text()) for key in ("start", "end")]
    require(isfinite(start) and isfinite(end) and start <= end, "expert smoke clocks")
    return dict(category=report["product"], run_id=report["run_id"], source_phase="smoke", shard="smoke",
                attempt=attempt.name, elected=True, rc=0, start_utc_unix_s=start, end_utc_unix_s=end,
                worker_wall_s=end - start, thread_limit=4, launch_sha256=hashfile(attempt / "command"),
                exit_sha256=hashfile(attempt / "rc"))


def _expected_jobs(query, reused, chunk):
    require(isinstance(chunk, int) and chunk > 0, "invalid expert chunk size")
    jobs = {}
    for product, rows in grouped([row for row in query if row["id"] not in reused]).items():
        partitions = (len(rows) + chunk - 1) // chunk
        for i in range(partitions):
            part = rows[len(rows) * i // partitions:len(rows) * (i + 1) // partitions]
            jobs[f"{product}-{i:03}"] = [row["id"] for row in part]
    return jobs


def _audit_stage(ds, phase, smoke, verify, checked_files):
    attempt, smoke_file, smoke_report, smoke_records, _ = smoke
    stage = run_dir(tag(ds, phase))
    summary, config = index(ds, phase), load(stage / "config.json")
    refs, query = cohort(ds, phase)
    expected = {row["id"]: row for row in query}
    protocol = smoke_report["protocol_sha256"]
    require(summary == load(stage / "accepted.json") and len(expected) == len(query) == summary["count"]
            and config["run"] == stage.name and config["tag"] == tag(ds, phase)
            and config["scope"]["inputs"] == summary["keys"] == keyset(query)
            and config["scope"]["dataset"] == summary["dataset"] == ds
            and config["scope"]["phase"] == summary["phase"] == phase
            and config["scope"]["expert"] == summary["protocol"] == protocol
            and config["scope"]["cuts"] == summary["cuts"] and config["scope"]["threads"] == 4
            and config["created"] <= summary["start"] <= summary["end"], "expert stage binding")
    inputs = load(run_dir("inputs" if phase != "test" else f"inputs-test-{ds}") / "accepted.json")
    require(inputs["roles"][f"{ds}/{phase}"] == dict(n=len(query), keys=summary["keys"]), "expert RGB cohort")
    if phase == "test":
        cal = run_dir(f"cal-{ds}")
        cal_expert = run_dir(tag(ds, "cal"))
        require(load(cal / "accepted.json")["cuts_sha256"] == hashfile(cal / "cuts.json") == summary["cuts"]
                and {cal.name, cal_expert.name}.issubset(config["parents"])
                and index(ds, "cal")["banks"] == summary["banks"], "expert test gate")
    else:
        previous = run_dir("expert-smoke" if phase == "dev" else tag("KSDD2", "dev"))
        require(previous.name in config["parents"] and summary["cuts"] is None, "expert stage parent")

    merged, banks, shards, attempts = {}, {}, [], []
    if phase == "dev":
        require(set(smoke_records) <= set(expected), "expert smoke outside development cohort")
        merged.update(smoke_records)
        item = _smoke_attempt(attempt, smoke_report)
        attempts.append(item)
        shards.append(_shard_row(smoke_file, smoke_report, smoke_records, item, "smoke"))

    expected_jobs = _expected_jobs(query, merged, config["scope"]["chunk"])
    paths = {Path(name) for name in summary["manifests"]}
    job_receipts = list((stage / "jobs").glob("*/accepted.json"))
    require(paths and len(job_receipts) == len(paths) and len({rec.parent for rec in job_receipts}) == len(paths)
            and {Path(load(rec)["manifest"]) for rec in job_receipts} == paths, "expert shard roster")
    require({path.name for path in (stage / "jobs").iterdir() if path.is_dir()} ==
            {rec.parent.name for rec in job_receipts} == set(expected_jobs), "expert canonical shard roster")
    for file in sorted(paths):
        path = file.relative_to(stage)
        require(len(path.parts) == 5 and path.parts[0] == "jobs" and path.parts[2].startswith("attempt-")
                and path.parts[3:] == ("out", "manifest.json") and _within(stage, path) == file,
                f"unexpected expert artifact path {file}")
        job = file.parents[2]
        receipt = load(job / "accepted.json")
        require(receipt["sha256"] == summary["manifests"][str(file)], "expert index shard SHA")
        report, records = _audit_shard(file, receipt, stage, ds, phase, refs, expected, protocol,
                                       verify, checked_files)
        require(report["protocol"] == smoke_report["protocol"] and not set(merged).intersection(records)
                and list(records) == expected_jobs[job.name], "expert canonical shard order or duplicate query")
        category = report["product"]
        bank = report["bank"]
        first = banks.setdefault(category, bank)
        require(first["sha256"] == bank["sha256"] == summary["banks"][category],
                "expert bank changes across shards")
        job_attempts = _attempts(job, file.parents[1], category, attempt / "source", report,
                                 (config["created"], summary["end"]))
        attempts.extend(job_attempts)
        shards.append(_shard_row(file, report, records, next(x for x in job_attempts if x["elected"]), phase))
        merged.update(records)
    require(set(expected) == set(merged) and merged == summary["records"]
            and set(banks) == set(summary["banks"]) == {row["category"] for row in query},
            "expert accepted predictions do not reconstruct")
    require(all(record["bank"] == banks[expected[sid]["category"]]["sha256"] for sid, record in merged.items()),
            "expert row-specific bank binding")
    if ds == "KSDD2":
        require(summary["banks"] == {"surface": smoke_report["bank"]["sha256"]}, "expert smoke bank SHA")
        for name in BANK_FILES | {"bank.json"}:
            require((Path(banks["surface"]["path"]).parent / name).samefile(Path(smoke_report["bank"]["path"]).parent / name),
                    f"expert smoke bank alias {name}")
    return summary, merged, banks, shards, attempts


def _bank_rows(ds, phase, banks, shards):
    result = []
    for category, bank in sorted(banks.items()):
        fresh = sum(row["category"] == category and row["source_phase"] == phase and not row["bank_reused"]
                    for row in shards)
        source_phase = "smoke" if ds == "KSDD2" else "cal"
        charge_once = phase == "dev" or (phase == "cal" and ds != "KSDD2")
        require(fresh <= int(phase == source_phase), "unexpected expert bank rebuild")
        result.append(dict(
            category=category, bank_sha256=bank["sha256"], binding_sha256=bank["binding_sha256"],
            bank_path=bank["path"], bank_source_phase=source_phase, bank_build_charged=charge_once,
            elected_build_attempts_current=fresh, reference_images=len(bank["references"]),
            patchcore_bank_vectors=bank["shapes"]["patchcore"][0], dino_bank_vectors=bank["shapes"]["dino"][0],
            bank_asset_bytes=sum(entry["bytes"] for entry in bank["files"].values()),
            bank_build_wall_s=bank["timings_s"]["wall"],
            patchcore_index_sha256=bank["files"]["patchcore.index"]["sha256"],
            dino_index_sha256=bank["files"]["dino.index"]["sha256"],
            coreset_rows_sha256=bank["files"]["patchcore_coreset_rows.npy"]["sha256"],
        ))
    return result


def _query_time(rows, key):
    return fsum(row["timings"][key] for row in rows)


def _cost_rows(summary, merged, banks, bank_rows, shards, attempts):
    phase = summary["phase"]
    source = next(r["run_id"] for r in shards if r["source_phase"] == phase)
    queries_by_product, attempts_by_product, shards_by_product = (defaultdict(list) for _ in range(3))
    for row in merged.values():
        queries_by_product[row["product"]].append(row)
    for row in attempts:
        attempts_by_product[row["category"]].append(row)
    for row in shards:
        shards_by_product[row["category"]].append(row)
    phase_cost, backbone_cost, system_cost = [], [], []
    for category in (*sorted(banks), "ALL"):
        categories = list(banks) if category == "ALL" else [category]
        query = [q for name in categories for q in queries_by_product[name]]
        fresh = [row for row in query if row["source"] == source]
        current = [row for name in categories for row in attempts_by_product[name] if row["source_phase"] == phase]
        completed = [row for row in current if row["end_utc_unix_s"] is not None]
        elected = [s for name in categories for s in shards_by_product[name] if s["source_phase"] == phase]
        inherited = [s for name in categories for s in shards_by_product[name] if s["source_phase"] == "smoke"]
        bank_scope = [row for row in bank_rows if row["category"] in categories]
        charged = [row for row in bank_scope if row["bank_build_charged"]]
        worker_wall = fsum(a["worker_wall_s"] for a in completed)
        smoke_wall = fsum(s["worker_wall_s"] for s in inherited)
        counts = dict(category=category, queries=len(query), queries_new=len(fresh), queries_reused=len(query)-len(fresh),
                      products=len(categories), reference_images=sum(b["reference_images"] for b in bank_scope))
        phase_cost.append(dict(
            **counts, phase_elapsed_wall_s=summary["end"] - summary["start"] if category == "ALL" else None,
            worker_active_wall_s=_interval_seconds((a["start_utc_unix_s"], a["end_utc_unix_s"]) for a in completed),
            worker_process_wall_s=worker_wall,
            worker_process_wall_with_smoke_s=worker_wall + smoke_wall,
            smoke_worker_wall_s=smoke_wall, actual_cpu_core_hours=None,
            configured_thread_hours=worker_wall * 4 / 3600,
            configured_thread_hours_with_smoke=(worker_wall + smoke_wall) * 4 / 3600,
            attempts=len(current), incomplete_attempts=len(current)-len(completed),
            unlaunched_attempts=sum(a["launch_sha256"] is None for a in current),
            failed_attempts=sum(a["rc"] != 0 for a in completed),
            failed_worker_wall_s=fsum(a["worker_wall_s"] for a in completed if a["rc"] != 0),
            model_load_worker_s=fsum(s["model_load_worker_s"] for s in elected),
            bank_open_worker_s=fsum(s["bank_open_worker_s"] for s in elected),
            upstream_regression_worker_s=fsum(s["upstream_regression_worker_s"] for s in inherited),
            bank_builds_charged=len(charged), bank_build_worker_s=fsum(b["bank_build_wall_s"] for b in charged),
            query_rgb_worker_s=_query_time(fresh, "load_rgb"),
            query_map_and_readout_worker_s=_query_time(fresh, "map_select_readout"),
            query_total_worker_s=_query_time(fresh, "total_with_output"),
            query_total_with_reuse_worker_s=_query_time(query, "total_with_output"),
            query_backbone_forwards_new=2 * len(fresh),
            reference_backbone_forwards_charged=2 * sum(b["reference_images"] for b in charged),
            distinct_maps_selected_per_query=3, direct_scores_per_query=2,
            query_artifact_bytes=sum(s["query_output_bytes"] for s in elected + inherited),
        ))
        for backbone, (key, ref_encode, build, side, grid) in BACKBONES.items():
            component = dict(
                **counts, backbone=backbone, side=side, raw_grid_side=grid, input_pixels_per_image=side**2,
                query_encode_worker_s=_query_time(query, f"{key}_encode"),
                query_search_worker_s=_query_time(query, f"{key}_search"),
                query_encode_new_worker_s=_query_time(fresh, f"{key}_encode"),
                query_search_new_worker_s=_query_time(fresh, f"{key}_search"),
                reference_encode_worker_s=fsum(banks[b["category"]]["timings_s"][ref_encode] for b in bank_scope),
                bank_index_worker_s=fsum(banks[b["category"]]["timings_s"][build] for b in bank_scope),
                reference_encode_charged_worker_s=fsum(banks[b["category"]]["timings_s"][ref_encode] for b in charged),
                bank_index_charged_worker_s=fsum(banks[b["category"]]["timings_s"][build] for b in charged),
                bank_vectors=sum(banks[name]["shapes"][key][0] for name in categories),
            )
            backbone_cost.append(component)
            for arm, (source_backbone, selection) in ARMS.items():
                if backbone != source_backbone:
                    continue
                system_cost.append(dict(
                    **component, arm=arm, qwen_queries=len(query) if selection else 0,
                    qwen_rows_per_query=192 if selection else 0, qwen_time_included=False,
                    direct_image_scores=len(query) if selection is None else 0,
                    external_query_encodes=len(query), external_reference_encodes=counts["reference_images"],
                    isolated_map_and_readout_worker_s=None,
                    joint_map_and_readout_context_worker_s=_query_time(query, "map_select_readout"),
                    accounting="standalone_components_projected_from_shared_execution",
                ))
    return phase_cost, backbone_cost, system_cost


def _asset_rows(lock):
    result = []
    for name, repo in lock["repositories"].items():
        result.append(dict(asset=name, kind="source", locator=f"https://github.com/{repo['repository']}",
                           revision=repo["commit"], tree_sha1=repo["tree"], weights_sha256=None,
                           weights_bytes=None, license=repo["license"]))
    for name, checkpoint in lock["weights"].items():
        result.append(dict(asset=name, kind="checkpoint", locator=checkpoint["url"], revision=checkpoint["revision"],
                           tree_sha1=None, weights_sha256=checkpoint["sha256"], weights_bytes=checkpoint["bytes"],
                           license=checkpoint.get("license")))
    return result


def tables(ds, phase, verify=True):
    """Return mergeable rows; verify=False omits reading payload and upstream source bytes."""
    require(ds in DS and phase in ("dev", "cal", "test") and (phase != "dev" or ds == "KSDD2"),
            "unsupported expert dataset/stage")
    checked_files = set()
    smoke = _smoke(verify, checked_files)
    summary, merged, banks, shards, attempts = _audit_stage(ds, phase, smoke, verify, checked_files)
    bank_rows = _bank_rows(ds, phase, banks, shards)
    phase_cost, backbone_cost, system_cost = _cost_rows(summary, merged, banks, bank_rows, shards, attempts)
    stage = run_dir(tag(ds, phase))
    receipt_sha = hashfile(stage / "accepted.json")
    for row in phase_cost:
        row.update(run_id=stage.name, accepted_sha256=receipt_sha, cohort_sha256=summary["keys"])
    output = dict(expert_phase_cost=phase_cost, expert_backbone_cost=backbone_cost, expert_system_cost=system_cost,
                  expert_shards=shards, expert_attempts=attempts, expert_banks=bank_rows,
                  expert_regression=smoke[-1], expert_assets=_asset_rows(smoke[2]["protocol"]["assets"]))
    return {name: [dict(dataset=ds, phase=phase, verified=verify, **row) for row in rows]
            for name, rows in output.items()}
