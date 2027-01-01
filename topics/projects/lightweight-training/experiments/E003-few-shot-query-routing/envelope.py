"""Post-hoc oracle bounds for E003's two-reference scores on train and dev1."""

import argparse
import csv
import os
from pathlib import Path
from socket import gethostname
import sys
from time import perf_counter

import numpy as np
import torch

import engine as e
import r3_audit as audit
import routing


MODES = ("r2", "wide")
BUDGETS = (16, 64)
BASELINES = ("min", "equal", "r3")
METHODS = (*BASELINES, "image_best", "convex_oracle", "free_oracle")
COMPARISONS = {
    "r3": ("min", "equal"),
    "image_best": BASELINES,
    "convex_oracle": (*BASELINES, "image_best"),
    "free_oracle": (*BASELINES, "convex_oracle"),
}
DEV = "dev1_visible_posthoc"


def selections(distances, r3_scores, positive, k):
    """Maximize selected positives with the production stable raster tie rule."""
    minimum = distances.amin(0)
    scores = {
        "min": minimum,
        "equal": distances.mean(0),
        "r3": r3_scores,
        # Increasing positive scores and decreasing negative scores can only
        # improve positive ranks, including under the fixed ordering of ties.
        "convex_oracle": torch.where(positive, distances.amax(0), minimum),
        "free_oracle": positive.float(),
    }
    indices = {name: routing.select(score, k) for name, score in scores.items()}
    counts = {name: int(positive[idx].sum()) for name, idx in indices.items()}
    # Both choices have identical coverage on a hit-count tie. Keep minimum
    # as the deterministic selection when their chosen cells differ.
    better = "equal" if counts["equal"] > counts["min"] else "min"
    indices["image_best"] = indices[better]
    counts["image_best"] = counts[better]
    e.check(max(counts["image_best"], counts["r3"]) <= counts["convex_oracle"]
            <= counts["free_oracle"] == min(k, int(positive.sum())), "oracle bound violated")
    return dict(idx={name: indices[name].tolist() for name in METHODS},
                positive=counts, image_best_rule=better)


def aggregate(split, records):
    summary, comparisons = [], []
    images = len(records)
    denominator = sum(r["positive_cells"] for r in records)
    for mode in MODES:
        for k in BUDGETS:
            rows = [r["modes"][mode][str(k)] for r in records]
            common = dict(split=split, matching=mode, k=k, workpieces=images,
                          annotated_positive_cells=denominator)
            for name in METHODS:
                hits = [r["positive"][name] for r in rows]
                summary.append(dict(
                    **common, method=name, hit_workpieces=sum(h > 0 for h in hits),
                    hit_workpiece_rate=sum(h > 0 for h in hits) / images,
                    positive_hits=sum(hits), positive_recall=sum(hits) / denominator,
                ))
            for method, baselines in COMPARISONS.items():
                for baseline in baselines:
                    paired = [(r["positive"][baseline], r["positive"][method]) for r in rows]
                    new = [b for a, b in paired if a == 0 < b]
                    lost = [a for a, b in paired if b == 0 < a]
                    deepen = [b - a for a, b in paired if 0 < a < b]
                    shallower = [a - b for a, b in paired if 0 < b < a]
                    delta = sum(b - a for a, b in paired)
                    e.check(delta == sum(new) - sum(lost) + sum(deepen) - sum(shallower),
                            "paired positive count accounting")
                    comparisons.append(dict(
                        **common, method=method, baseline=baseline,
                        new_workpieces=len(new), lost_workpieces=len(lost),
                        net_workpieces=len(new) - len(lost),
                        positive_hits_in_new_workpieces=sum(new),
                        positive_hits_in_lost_workpieces=sum(lost),
                        workpieces_with_more_hits_after_already_covered=len(deepen),
                        workpieces_with_fewer_hits_still_covered=len(shallower),
                        additional_hits_in_already_covered_workpieces=sum(deepen),
                        fewer_hits_in_still_covered_workpieces=sum(shallower),
                        net_positive_hits=delta,
                    ))
    return summary, comparisons


def _check_inputs(source):
    # The reused loader hashes each configured manifest. Check its allowlist
    # before passing it any paths, even if an accepted run config has drifted.
    allowed = set(e.file_names(e.TRAIN)) | {e.TRAIN + "-masks.jsonl"}
    for seed in (42, 2027):
        allowed.update(e.file_names("dev1", seed, four=True))
    allowed.update(e.file_names("dev1"))
    for name in audit._RUNS:
        _, config = audit._attempt(name, source)
        permitted = (set(e.file_names(e.TRAIN)) | {e.TRAIN + "-masks.jsonl"}
                     if name == "train" else allowed)
        e.check(config["manifests"].keys() <= permitted, f"unexpected input manifests for {name}")


def _prior_records(split, source):
    directory = e.ROOT / "scores/r3-audit-v1"
    summary = directory / "summary.json"
    path = directory / f"{split}.jsonl"
    audit._source(summary, source)
    audit._source(path, source)
    e.check(source[str(path)] == e.read(summary)["outputs"][path.name],
            f"prior R3 audit digest changed for {split}")
    return e.lines(path)


def _verify_prior(result, prior, positive, gid):
    for name, old_name in (("min", "min"), ("equal", "equal"), ("r3", "final")):
        idx = result["idx"][name]
        e.check(idx == prior["idx"][old_name]
                and result["positive"][name] == prior["positive"][old_name]
                == int(positive[idx].sum()), f"prior R3 selection differs for {gid}/{name}")


def _verify_gpu(row, panel, nearest, mode, k, result, min_sha):
    gid = row["group_id"]
    expected_ids = [r[1] for r in row["refs"][:2]]
    e.check(nearest["view_id"] == row["view_id"] and nearest["router_support_ids"] == expected_ids,
            f"bridge identity differs for {gid}")
    result["gpu"] = {}
    for name, old_name in (("min", "min"), ("equal", "equal"), ("r3", "final")):
        arm = f"k{k}.{audit._GPU_ARMS[mode][old_name]}"
        layout = panel.layout[arm][gid]
        e.check(layout["view_id"] == row["view_id"] and layout["router_support_ids"] == expected_ids
                and layout["idx"] == result["idx"][name],
                f"GPU main-arm selection differs for {gid}/{arm}")
        bridge_name = mode if name == "min" else {"equal": "equal", "r3": "r3"}[name]
        if name == "min" or mode == "r2":
            e.check(layout["idx"] == nearest["budgets"][str(k)]["idx"][bridge_name]
                    and (name == "equal" or layout["score_sha"] == nearest[bridge_name]),
                    f"GPU bridge disagrees for {gid}/{arm}")
        result["gpu"][name] = dict(arm=arm, layout_id=layout["layout_id"], score_sha=layout["score_sha"])
    result["gpu_min_sha_matches_cpu"] = min_sha == result["gpu"]["min"]["score_sha"]


def _split(out, split, entries, prior, cache, heads, panel, masks, neighbors):
    records = []
    scores = {mode: [] for mode in MODES}
    started = perf_counter()
    with (out / f"{split}.jsonl").open("x") as stream:
        for i, (entry, old) in enumerate(zip(entries, prior, strict=True)):
            audit.check_quota()
            if split == "train":
                (row, mask_record), exposure = entry
                positive = audit._mask(mask_record, exposure, row, i)
            else:
                row = entry
                positive = torch.zeros(256, dtype=torch.bool)
                positive[list(masks[row["group_id"]]["cells"])] = True
            gid = row["group_id"]
            count = int(positive.sum())
            e.check(0 < count < 256 and old["positive_cells"] == count and
                    all(old[key] == row[key] for key in ("group_id", "view_id", "mask_pixels")),
                    f"prior R3 sample or mask differs for {gid}")
            record = dict(group_id=gid, view_id=row["view_id"], positive_cells=count, modes={})
            inputs = cache.inputs(row)
            for mode in MODES:
                distances = inputs[mode].distances
                actual = heads[mode][192](inputs[mode])
                e.check(distances.shape == (2, 256) and actual.shape == (256,)
                        and torch.isfinite(distances).all() and torch.isfinite(actual).all(),
                        f"nonfinite or invalid score shape for {gid}/{mode}")
                record["modes"][mode] = {}
                if split == DEV:
                    minimum = distances.amin(0)
                    scores[mode].append(minimum.numpy())
                    min_sha = e.tensor_hash(minimum)
                for k in BUDGETS:
                    result = selections(distances, actual, positive, k)
                    _verify_prior(result, old["modes"][mode]["top_k"][str(k)], positive, gid)
                    if split == DEV:
                        _verify_gpu(row, panel, neighbors[gid], mode, k, result, min_sha)
                        result["cpu_min_score_sha"] = min_sha
                    record["modes"][mode][str(k)] = result
            records.append(record)
            e.log(stream, **record)
            if (i + 1) % 32 == 0:
                print(f"{split} {i+1}/{len(entries)} {perf_counter()-started:.1f}s", flush=True)
    audit.check_quota()
    if split == DEV:
        # Publish atomically for the independent position audit.
        temporary = out / "dev1-minimum-scores.tmp.npz"
        np.savez_compressed(temporary, group_ids=np.array([r["group_id"] for r in records]),
                            view_ids=np.array([r["view_id"] for r in records]),
                            **{mode: np.stack(scores[mode]) for mode in MODES})
        audit.check_quota()
        temporary.rename(out / "dev1-minimum-scores.npz")
        print(f"dev1 verified minimum scores {out / 'dev1-minimum-scores.npz'}", flush=True)
    return records


def _csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def run(out, threads):
    start = perf_counter()
    audit.check_quota()
    source = {}
    for path in (Path(__file__), Path("with-e001.sh"), Path("records/DECISIONS.md"),
                 Path(audit.__file__), Path(audit.rx.__file__), Path(routing.__file__),
                 Path(audit.r3_train.__file__), Path(e.__file__), Path(audit.diagnostics.__file__),
                 Path(audit.panels.__file__), Path(audit.quality.__file__), Path(audit.bridge.__file__)):
        audit._source(path.resolve(), source)
    _check_inputs(source)
    cache = audit.SealedCache(source)
    train, heads, _, metadata = audit._training(cache, source)
    audit.check_quota()
    panel, masks, neighbors = audit._dev1(metadata, source)
    dev = [row for row in panel.rows if row["visibility"] == "visible"]
    e.check(len(train) == 1536 and len(dev) == len(masks) == 96, "locked denominators changed")

    totals, comparisons = [], []
    checks = {}
    for split, entries in ((DEV, dev), ("train", train)):
        audit.check_quota()
        rows = _split(out, split, entries, _prior_records(split, source), cache, heads, panel, masks, neighbors)
        base, transitions = aggregate(split, rows)
        totals.extend(base)
        comparisons.extend(transitions)
        checks[split] = dict(workpieces=len(rows), prior_selected_layouts_verified=len(rows)*12)
        if split == DEV:
            checks[split]["gpu_selected_layouts_verified"] = len(rows)*12
            checks[split]["cpu_min_scores_matching_gpu_sha"] = {
                mode: {str(k): sum(r["modes"][mode][str(k)]["gpu_min_sha_matches_cpu"] for r in rows)
                       for k in BUDGETS} for mode in MODES
            }
    audit.check_quota()
    _csv(out / "summary.csv", totals)
    _csv(out / "comparisons.csv", comparisons)
    audit.check_quota()
    outputs = {p.name: e.digest(p) for p in sorted(out.iterdir()) if p.suffix in (".csv", ".jsonl", ".npz")}
    e.write(out / "receipt.json", dict(
        command=["CUDA_VISIBLE_DEVICES=''", "bash", "with-e001.sh", "-m", "envelope", *sys.argv[1:]],
        evidence_kind="local-measurement",
        device="cpu", host=gethostname(), torch=str(torch.__version__), threads=threads,
        wall_s=perf_counter()-start, unique_verified_cache_reads=cache.host.hits,
        input_sha256=source, output_sha256=outputs, checks=checks,
        scope="Locked mask-visible train and dev1, support A+B seed 42. No QA, training, or deploy evaluation.",
        tie_rule="Higher score first, lower raster index on ties. Per-image selector uses minimum on count ties.",
        dense_scores="CPU FP32 minimum of the two fixed reference scores. GPU layouts verified by exact raster indices.",
        oracles="Post-hoc maxima use the reference mask. They bound mask coverage, not actual QA quality.",
    ))
    print(f"completed {out} receipt_sha256={e.digest(out / 'receipt.json')}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--threads", type=int, choices=(2, 3, 4), default=4)
    args = cli.parse_args()
    e.check(gethostname() == "gpu41" and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and Path(__file__).resolve().is_relative_to(Path.home() / "VTC-Research-lt-e003"),
            "envelope audit requires CPU on the gpu41 E003 worktree")
    audit.check_quota()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out = e.ROOT / "scores/envelope-v1"
    out.mkdir(mode=0o700)
    run(out, args.threads)


if __name__ == "__main__":
    main()
