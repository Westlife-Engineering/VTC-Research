"""Read-only CPU audit of the accepted, fixed E003 R3 training checkpoints."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from socket import gethostname
import sys
from tempfile import mkdtemp
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from lt.host import Host, tensor_hash
import bridge_results as bridge
import diagnostics
import engine as e
import panels
import quality
import r3_train
import routing
import routing_extra as rx


_RUNS = {
    "train": "20261231T201541Z-gpu41-56c4385d19394ccfb89f68b7e190d512",
    "cache": "20261231T201147Z-gpu41-95bbcd36c0444e5381075a26b02d84f6",
    "bridge": "20261231T204650Z-gpu41-6a8d01a4adf441db91406a7853ddd06e",
    "main16": "20261231T204650Z-gpu41-eb7ff65c7276497bb907f8b91a1fa55c",
    "main64": "20261231T204758Z-gpu41-2482ac55ecc04c86839ba7ce1d5a69e5",
}
_MODES = ("r2", "r2_center", "wide")
_SCORE = ("min", "equal", "step96", "final")
_CELL = ("weight_abs_minus_half", "reference_score_gap", "weight_logit_gap", "score_abs_delta",
         "reference_input_gap_l2")
_GPU_ARMS = {
    "r2": {"min": "r2_ab", "equal": "r2_mean", "final": "r3_r2"},
    "r2_center": {"min": "r2_ab", "equal": "r2_mean", "final": "r3_r2_center"},
    "wide": {"min": "wide_ab", "equal": "average", "final": "r3_wide"},
}


def check_quota():
    ops = e.ROOT / ".ops-20270101"
    if (ops / "LOW").exists():
        raise SystemExit("R3 CPU audit stopped at LOW")
    latest = e.read(ops / "latest.json")
    remaining = min(latest["remaining"], latest.get("session", {}).get("remaining", latest["remaining"]))
    if (ops / "LOW").exists() or not np.isfinite(remaining) or remaining <= 1:
        raise SystemExit("R3 CPU audit stopped at 1% quota")


def _source(path, source):
    source[str(path)] = e.digest(path)


def _attempt(kind, source):
    path = e.ROOT / "runs" / _RUNS[kind] / "attempt-01"
    for name in ("config.json", "dispatch.json", "source.json"):
        _source(path / name, source)
    config = e.read(path / "config.json")
    e.check(e.read(path / "dispatch.json")["passed"] and e.digest(path / "source.json") == config["source_sha"],
            f"attempt unaccepted or source inventory changed: {path}")
    return path, config


class SealedCache:
    def __init__(self, source):
        path, config = _attempt("cache", source)
        self.host = SimpleNamespace(cache_dir=e.ROOT / "cache/vision-448", device="cpu", side=448, taps=(16,), hits=0)
        verify = e.read(path / "cpu-verified.json")
        _source(path / "cpu-verified.json", source)
        e.check(verify["splits"] == [e.TRAIN, "dev1"], "cache receipt has unexpected scope")
        self.receipts = {}
        for i in range(verify["shards"]):
            worker = path / f"worker-{i}"
            receipt = e.read(worker / "dispatch.json")
            _source(worker / "dispatch.json", source)
            e.check(receipt["accepted"] and receipt["rc"] == 0, "unaccepted cache shard")
            e.check(e.read(worker / "resolved.json")["parent_config"] == e.digest(path / "config.json"),
                    "cache shard configuration changed")
            records = worker / "cache.jsonl"
            _source(records, source)
            for row in e.lines(records):
                vid = row["view_id"]
                e.check(vid not in self.receipts, "duplicate cache key")
                self.receipts[vid] = row
        e.check(len(self.receipts) == verify["views"], "cache receipt count changed")
        self.refs = {}
        self.manifests = config["manifests"]

    def fetch(self, vid, sha):
        receipt = self.receipts[vid]
        e.check(receipt["sha256"] == sha, f"cache source digest changed: {vid}")
        item = Host.features(self.host, None, vid, sha, must_hit=True)
        for key, shape in (("h16", (256, 4, 1280)), ("z", (256, 3584))):
            tensor = item[key]
            e.check(tensor.shape == shape and tensor.dtype == torch.bfloat16 and
                    tensor_hash(tensor) == receipt[key], f"cached feature differs from receipt: {vid}/{key}")
        return item["h16"]

    def inputs(self, row):
        refs = []
        for _, vid, sha in row["refs"][:2]:
            if (vid, sha) not in self.refs:
                prepared = routing.prepare(self.fetch(vid, sha))
                self.refs[vid, sha] = prepared, rx.prepare_periphery(prepared)
            refs.append(self.refs[vid, sha])
        q = routing.prepare(self.fetch(row["view_id"], row["image_sha256"]))
        prepared, periphery = zip(*refs)
        r2 = rx.r3_inputs(q, prepared, ref_peripheries=periphery)
        wide = rx.r3_inputs(q, prepared, "wide")
        return dict(r2=r2, r2_center=r2.without_geometry(), wide=wide)


def _pinned_masks(name, source):
    lock = e.ROOT / "data-prep/mask-lock.json"
    _source(lock, source)
    path = e.MAN / name
    _source(path, source)
    e.check(source[str(path)] == e.read(lock)["files"][name]["sha256"], "mask manifest differs from lock")
    return path


def _training(cache, source):
    attempt, config = _attempt("train", source)
    worker = attempt / "worker-7"
    resolved, done, accepted = (e.read(worker / f"{f}.json") for f in ("resolved", "done", "dispatch"))
    for f in ("resolved", "done", "dispatch"):
        _source(worker / f"{f}.json", source)
    e.check(accepted["accepted"] and accepted["rc"] == 0 and done["r3"] and done["cache_writes"] == 0 and
            resolved["job"] == {"module": "full", "action": "r3"} and
            resolved["parent_config"] == e.digest(attempt / "config.json"), "R3 receipt differs")
    directory = worker / "r3"
    receipt = directory / "r3.json"
    _source(receipt, source)
    metadata = e.read(receipt)
    e.check(metadata["steps"] == 192 and metadata["full_batch"] == 8 and metadata["eligible_images"] == 1536
            and metadata["skipped_images"] == 0 and metadata["seed"] == 42, "unexpected R3 training protocol")
    for name in ("inputs", "steps"):
        _source(directory / f"{name}.jsonl", source)
    e.check(source[str(directory / "inputs.jsonl")] == metadata["mask_stream_sha256"] and
            source[str(directory / "steps.jsonl")] == metadata["steps_sha256"], "R3 stream digest changed")
    for name in e.file_names(e.TRAIN):
        _source(e.MAN / name, source)
        e.check(source[str(e.MAN / name)] == config["manifests"][name] == cache.manifests[name],
                f"training panel lock changed: {name}")
    path = _pinned_masks(e.TRAIN + "-masks.jsonl", source)
    e.check(source[str(path)] == metadata["mask_manifest"]["sha256"] == config["manifests"][path.name],
            "training masks differ from R3 fit")
    mask_rows = r3_train._ordered_masks(e.panel(e.TRAIN), path)
    exposure = list(e.lines(directory / "inputs.jsonl"))
    heads = {}
    for mode in _MODES:
        records = metadata["heads"][mode]["checkpoints"]
        e.check([r["step"] for r in records] == [0, 96, 192]
                and records[-1] == metadata["heads"][mode]["final"], "checkpoint schedule differs")
        heads[mode] = {}
        for record in records:
            _source(Path(record["path"]), source)
            heads[mode][record["step"]] = r3_train.load_head(record, "cpu")
    return list(zip(mask_rows, exposure, strict=True)), heads, list(e.lines(directory / "steps.jsonl")), metadata


def _dev1(metadata, source):
    attempts = [_attempt(name, source) for name in ("main16", "main64")]
    for _, config in attempts:
        e.check(all(j["module"] == "study" and j["split"] == "dev1" and j["support_seed"] == 42
                    and not j["reorder"] for j in config["spec"]["jobs"]), "quality outside locked dev1")
    names = {f"k{k}.{name}" for k in (16, 64) for arms in _GPU_ARMS.values() for name in arms.values()}
    panel = quality.collect([p for p, _ in attempts], names)
    for item in panel.sources:
        source.update({str(Path(item["path"]) / name): pin for name, pin in item["files"].items()})
    for k in (16, 64):
        for mode in _MODES:
            name = f"k{k}.{_GPU_ARMS[mode]['final']}"
            e.check(panel.specs[name]["router_head"] == metadata["heads"][mode]["final"],
                    f"R3 prediction head changed: {name}")
    mask_path = _pinned_masks("dev1-masks.jsonl", source)
    masks, _ = diagnostics._locked_masks(panel.rows, mask_path)
    path, _ = _attempt("bridge", source)
    worker, = bridge.workers(path, "extensions")
    bridge.check_ready(worker, "routing bridge")
    bridge.locked_manifests(worker, e.MAN, bridge.DEV)
    e.check(worker["job"]["r3"] == metadata["heads"]["r2"]["final"], "bridge R3 head changed")
    path = worker["path"] / "neighbors.jsonl.gz"
    _source(path, source)
    neighbors = bridge.indexed(bridge.records(path), lambda r: r["group_id"], "nearest group")
    e.check(neighbors.keys() == {r["group_id"] for r in panel.rows}, "bridge denominator changed")
    return panel, masks, neighbors


def _mask(record, exposure, row, index):
    grid = torch.as_tensor(panels.training_mask_grid(record)).flatten()
    e.check(all(exposure[key] == row[key] for key in ("group_id", "view_id", "image_sha256", "mask_sha256", "mask_pixels"))
            and exposure["eligible"] and exposure["step"] == index // 8 + 1
            and exposure["router_support_ids"] == [r[1] for r in row["refs"]]
            and tensor_hash(grid) == exposure["mask_grid_sha256"], "training exposure drift")
    count = int(grid.sum())
    e.check(0 < count < 256 and exposure["positive_cells"] == count and
            exposure["negative_cells"] == 256-count and exposure["cell_pairs"] == count*(256-count),
            "training mask counts changed")
    return grid


def metrics(inputs, heads, mask):
    e.check(inputs.distances.shape == (2, len(mask)) and 0 < int(mask.sum()) < len(mask), "invalid pair-loss inputs")
    equal = inputs.distances.mean(0)
    initial, w0 = heads[0](inputs, return_weights=True)
    e.check(torch.equal(initial, equal) and torch.equal(w0, torch.full_like(w0, .5)), "step-zero lost equal-weight identity")
    mid = heads[96](inputs)
    final, weights = heads[192](inputs, return_weights=True)
    score = dict(zip(_SCORE, (inputs.distances.amin(0), equal, mid, final)))
    losses = {name: float(rx.pair_loss(value, mask)) for name, value in score.items()}
    ranks = {k: {name: routing.select(value, k) for name, value in score.items()} for k in (16, 64) if k <= len(mask)}
    logit = heads[192].network(inputs.features).squeeze(-1)
    anchored = (weights[0] - .5) * (inputs.distances[0] - inputs.distances[1])
    error = float(((final - equal) - anchored).abs().max())
    e.check(error <= 5e-7, "two-reference score perturbation decomposition differs")
    evidence = torch.stack(((weights[0] - .5).abs(), (inputs.distances[0] - inputs.distances[1]).abs(),
                           (logit[0] - logit[1]).abs(), (final - equal).abs(),
                           (inputs.features[0] - inputs.features[1]).norm(dim=-1)), dim=-1)
    top = {}
    for k, indexed in ranks.items():
        selected = {name: idx.tolist() for name, idx in indexed.items()}
        equal_set, final_set = set(selected["equal"]), set(selected["final"])
        enter, drop = sorted(final_set-equal_set), sorted(equal_set-final_set)
        top[str(k)] = dict(idx=selected, exchanged=len(enter), positive={
            name: int(mask[idx].sum()) for name, idx in indexed.items()
        }, added_positive=int(mask[enter].sum()), removed_positive=int(mask[drop].sum()))
    return dict(losses=losses, top_k=top, decomposition_error_max=error), evidence


def distribution(values):
    data = np.asarray(values, dtype=np.float64)
    return dict(mean=float(data.mean()), p50=float(np.quantile(data,.5)), p95=float(np.quantile(data,.95)),
                p99=float(np.quantile(data,.99)), max=float(data.max()))


def _gpu_dev1(row, results, evidence, panel, nearest):
    gid = row["group_id"]
    ids = [r[1] for r in row["refs"][:2]]
    e.check(nearest["view_id"] == row["view_id"] and nearest["router_support_ids"] == ids, "bridge query identity")
    x = evidence["r2"]
    delta = {
        "r2_mean_weight_departure_abs_error": abs(float(x[:,0].mean()) - nearest["r3_mean_abs_weight_change"]),
        "r2_max_weight_departure_abs_error": abs(float(x[:,0].max()) - nearest["r3_max_abs_weight_change"]),
        "r2_mean_score_change_abs_error": abs(float(x[:,3].mean()) - nearest["r3_mean_score_change"]),
    }
    for mode, result in results.items():
        for k, top in result["top_k"].items():
            for name, arm_suffix in _GPU_ARMS[mode].items():
                arm = f"k{k}.{arm_suffix}"
                layout = panel.layout[arm][gid]
                e.check(layout["router_support_ids"] == ids and layout["view_id"] == row["view_id"], "GPU arm identity")
                if mode == "r2":
                    mode_name = {"min":"r2", "equal":"equal", "final":"r3"}[name]
                    e.check(layout["idx"] == nearest["budgets"][k]["idx"][mode_name]
                            and (mode_name == "equal" or layout["score_sha"] == nearest[mode_name]),
                            "GPU bridge and dev1 selection or score hash disagree")
                delta[f"{mode}:K{k}:{name}:exchanged_slots"] = len(set(top["idx"][name])-set(layout["idx"]))
    return delta


def summarize(records, arrays):
    result = {}
    for mode in _MODES:
        rows = [r["modes"][mode] for r in records]
        data = arrays[mode].reshape(-1, len(_CELL))
        weights, distance = data[:,0], data[:,1]
        positive_denominator = sum(r["positive_cells"] for r in records)
        train_changes = np.array([r["losses"]["final"]-r["losses"]["equal"] for r in rows])
        bands = {}
        for name, group in (("gap_le_0.01", distance <= .01), ("gap_0.01_to_0.03", (distance > .01) & (distance <= .03)),
                            ("gap_gt_0.03", distance > .03)):
            bands[name] = dict(cells=int(group.sum()),
                weight_departure_mean=float(weights[group].mean()) if group.any() else None,
                score_delta_mean=float(data[group,3].mean()) if group.any() else None)
        result[mode] = dict(
            mean_image_pair_loss={name: float(np.mean([r["losses"][name] for r in rows])) for name in _SCORE},
            final_vs_equal=dict(mean_delta=float(train_changes.mean()),
                               decreased=int((train_changes < 0).sum()), increased=int((train_changes > 0).sum()),
                               equal=int((train_changes == 0).sum()), images=len(rows)),
            cells={name: distribution(data[:,i]) for i, name in enumerate(_CELL)},
            reference_distance_strata=bands, decomposition_error_max=max(r["decomposition_error_max"] for r in rows),
            top_k={},
        )
        for k in (16, 64):
            top = [r["top_k"][str(k)] for r in rows]
            positives = {name: sum(t["positive"][name] for t in top) for name in _SCORE}
            gained = sum(t["added_positive"] for t in top)
            lost = sum(t["removed_positive"] for t in top)
            e.check(positives["final"]-positives["equal"] == gained-lost, "positive selection accounting")
            result[mode]["top_k"][k] = dict(
                images_changed=sum(t["exchanged"] > 0 for t in top), exchanged_slots=sum(t["exchanged"] for t in top),
                positive_denominator=positive_denominator, positive=positives,
                pooled_recall={name: count/positive_denominator for name, count in positives.items()},
                final_added_positive=gained, final_removed_positive=lost,
            )
    return result


@torch.inference_mode()
def run(out, threads, with_dev1):
    start = perf_counter()
    check_quota()
    source = {}
    for module in (sys.modules[__name__], r3_train, rx, routing, e, diagnostics):
        _source(Path(module.__file__).resolve(), source)
    cache = SealedCache(source)
    train, heads, steps, metadata = _training(cache, source)
    check_quota()
    if with_dev1:
        panel, masks, neighbors = _dev1(metadata, source)
        dev = [row for row in panel.rows if row["visibility"] == "visible"]
        e.check(len(dev) == len(masks) == 96, "unexpected dev1 visible denominator")
    else:
        dev = []
    report = dict(threads=threads, torch=str(torch.__version__), source=source, split={}, empirical_gpu_cpu={})
    sections = [("train", train)]
    if dev:
        sections.append(("dev1_visible_posthoc", dev))
    for split, entries in sections:
        check_quota()
        phase = perf_counter()
        data, records = defaultdict(list), []
        with (out / f"{split}.jsonl").open("x") as stream:
            for i, entry in enumerate(entries):
                if i % 32 == 0:
                    check_quota()
                if split == "train":
                    (row, mask_record), exposure = entry
                    target = _mask(mask_record, exposure, row, i)
                else:
                    row = entry
                    target = torch.zeros(256, dtype=torch.bool)
                    target[list(masks[row["group_id"]]["cells"])] = True
                inputs = cache.inputs(row)
                row_results = {}
                for head in _MODES:
                    measure, cells = metrics(inputs[head], heads[head], target)
                    row_results[head] = measure
                    data[head].append(cells.numpy())
                rec = dict(group_id=row["group_id"], view_id=row["view_id"], mask_pixels=row["mask_pixels"],
                           positive_cells=int(target.sum()), modes=row_results)
                if split != "train":
                    rec["gpu_cpu"] = _gpu_dev1(row, row_results, {key: data[key][-1] for key in _MODES}, panel,
                                               neighbors[row["group_id"]])
                records.append(rec)
                e.log(stream, **rec)
                if (i + 1) % 32 == 0:
                    stream.flush()
                    print(f"{split} {i+1}/{len(entries)} {perf_counter()-phase:.1f}s", flush=True)
        check_quota()
        array = {mode: np.stack(data[mode]) for mode in _MODES}
        np.savez_compressed(out / f"{split}-cells.npz", columns=np.array(_CELL),
                            group_ids=np.array([r["group_id"] for r in records]), **array)
        report["split"][split] = dict(images=len(records), seconds=perf_counter()-phase,
                                      modes=summarize(records, array))
        if split == "train":
            comparison = {}
            for i, label in ((0, "equal"), (96, "step96")):
                batch, gpu = records[i*8:(i+1)*8], steps[i]
                e.check(gpu["step"] == i+1 and gpu["images"] == 8, "step loss denominator")
                pairs = {}
                for head in _MODES:
                    a = float(np.mean([r["modes"][head]["losses"][label] for r in batch]))
                    b = gpu["modes"][head]["loss"]
                    pairs[head] = dict(cpu=a, gpu=b, abs_error=abs(a-b))
                comparison[gpu["step"]] = pairs
            report["empirical_gpu_cpu"]["train_batch_mean_loss_at_identical_weights"] = comparison
            report["online_gpu_training"] = {
                mode: dict(mean=metadata["heads"][mode]["mean_loss"],
                           first_16_mean=float(np.mean([s["modes"][mode]["loss"] for s in steps[:16]])),
                           last_16_mean=float(np.mean([s["modes"][mode]["loss"] for s in steps[-16:]])),
                           grad_min=min(s["modes"][mode]["grad_norm"] for s in steps),
                           grad_max=max(s["modes"][mode]["grad_norm"] for s in steps))
                for mode in _MODES
            }
        else:
            gap = {key: distribution([r["gpu_cpu"][key] for r in records]) for key in records[0]["gpu_cpu"]}
            report["empirical_gpu_cpu"][split] = gap
    check_quota()
    report.update(
        wall_s=perf_counter()-start, unique_verified_cache_views=cache.host.hits,
        outputs={p.name:e.digest(p) for p in sorted(out.glob("*")) if p.suffix in (".jsonl", ".npz")},
        command=sys.argv, gpu_error_scope="Training batch means at checkpoints 0/96 and dev1 aggregate bridge summaries and raster overlap only.",
    )
    e.write(out / "summary.json", report)
    print(json.dumps(dict(out=str(out), wall_s=report["wall_s"], sha256=e.digest(out / "summary.json")), sort_keys=True))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--threads", type=int, choices=(2,3,4), default=4)
    cli.add_argument("--train-only", action="store_true")
    args = cli.parse_args()
    e.check(gethostname() == "gpu41" and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
            Path(__file__).resolve().is_relative_to(Path.home()/"VTC-Research-lt-e003"),
            "r3_audit is restricted to CPU on the gpu41 E003 worktree")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    check_quota()
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(mkdtemp(prefix=f"r3-audit-{tag}-", dir=e.ROOT / "tmp"))
    print(f"output {out}", flush=True)
    run(out, args.threads, not args.train_only)


if __name__ == "__main__":
    main()
