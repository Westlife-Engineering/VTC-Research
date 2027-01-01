"""Audit E003 R4's free and nearest convex-feasible selections on CPU."""

import argparse
import os
from pathlib import Path
import re
from socket import gethostname
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

import engine as e
import envelope as env
import r3_audit as audit
import r3_train
import routing
import routing_extra as rx


FREE, PROJECTED = "r4_free", "r4_projected"
METHODS = (*env.BASELINES, FREE, PROJECTED)
PAIRS = [(name, baseline) for name in (FREE, PROJECTED) for baseline in env.BASELINES]
PAIRS.append((FREE, PROJECTED))


def evaluate(distances, r3, free, positive, k):
    ranks = env.selections(distances, r3, positive, k)
    idx = {name: ranks["idx"][name] for name in env.BASELINES}
    idx[FREE] = routing.select(free, k).tolist()
    projected = rx.closest_feasible(distances, free, k)
    idx[PROJECTED] = routing.select(projected, k).tolist()
    minimum, maximum = distances.amin(0), distances.amax(0)
    member = torch.zeros_like(positive)
    member[idx[FREE]] = True
    e.check(torch.equal(projected, torch.where(member, maximum, minimum)), "projection endpoints differ")
    counts = {name: int(positive[selection].sum()) for name, selection in idx.items()}
    e.check(counts[PROJECTED] <= ranks["positive"]["convex_oracle"]
            and counts[FREE] <= ranks["positive"]["free_oracle"], "R4 selection exceeded mask upper bound")
    return dict(
        idx=idx,
        positive=counts,
        minimum_replacements=len(set(idx[FREE]) - set(idx[PROJECTED])),
        free_scores_below_min=int((free < minimum).sum()),
        free_scores_above_max=int((free > maximum).sum()),
        free_score_sha256=e.tensor_hash(free),
        projected_score_sha256=e.tensor_hash(projected),
    )


def aggregate(split, records):
    summary, comparisons = [], []
    for stratum, subset in (("visible", records), ("tiny", [r for r in records if r["tiny"]])):
        for mode in env.MODES:
            for k in env.BUDGETS:
                rows = [r["modes"][mode][str(k)] for r in subset]
                denominator = sum(len(r["positive_cells"]) for r in subset)
                common = dict(split=split, stratum=stratum, matching=mode, k=k,
                              workpieces=len(rows), annotated_positive_cells=denominator)
                for name in METHODS:
                    hits = [r["positive"][name] for r in rows]
                    summary.append(dict(
                        **common, method=name, hit_workpieces=sum(h > 0 for h in hits),
                        positive_hits=sum(hits),
                        hit_workpiece_rate=sum(h > 0 for h in hits) / len(rows) if rows else None,
                        positive_recall=sum(hits) / denominator if denominator else None,
                        out_of_interval_score_cells=(
                            sum(r["free_scores_below_min"] + r["free_scores_above_max"] for r in rows)
                            if name == FREE else None
                        ),
                    ))
                for name, baseline in PAIRS:
                    gains = [(r["positive"][baseline], r["positive"][name]) for r in rows]
                    exchanges = [set(r["idx"][name])-set(r["idx"][baseline]) for r in rows]
                    e.check(name != FREE or baseline != PROJECTED or
                            all(len(added) == r["minimum_replacements"] for added, r in zip(exchanges, rows, strict=True)),
                            "minimum replacement accounting differs")
                    rescued = sum(a == 0 < b for a, b in gains)
                    lost = sum(b == 0 < a for a, b in gains)
                    comparisons.append(dict(
                        **common, method=name, baseline=baseline,
                        changed_workpieces=sum(bool(x) for x in exchanges),
                        replaced_slots=sum(map(len, exchanges)),
                        rescued_workpieces=rescued, lost_workpieces=lost,
                        net_hit_workpieces=rescued - lost,
                        net_positive_hits=sum(b - a for a, b in gains),
                        positives_in_rescued_workpieces=sum(b for a, b in gains if a == 0 < b),
                        positives_in_lost_workpieces=sum(a for a, b in gains if b == 0 < a),
                        additional_hits_in_already_covered_workpieces=sum(b-a for a, b in gains if 0 < a < b),
                        fewer_hits_in_still_covered_workpieces=sum(a-b for a, b in gains if 0 < b < a),
                        selected_positive_gains=sum(
                            len(added.intersection(item["positive_cells"]))
                            for added, item in zip(exchanges, subset, strict=True)
                        ),
                        selected_positive_losses=sum(
                            len((set(r["idx"][baseline]) - set(r["idx"][name])).intersection(item["positive_cells"]))
                            for r, item in zip(rows, subset, strict=True)
                        ),
                    ))
    return summary, comparisons


def _r4_heads(attempt, original, source):
    root = e.ROOT.resolve() / "runs"
    e.check(attempt.parent.parent == root and re.fullmatch(r"attempt-\d+", attempt.name),
            "R4 attempt must be under the E003 run directory")
    worker = attempt / "worker-0"
    directory = worker / "r4"
    paths = (attempt / "config.json", attempt / "source.json", attempt / "dispatch.json",
             worker / "resolved.json", worker / "dispatch.json", worker / "done.json",
             directory / "r4.json", directory / "inputs.jsonl", directory / "steps.jsonl")
    e.check(all(path.resolve().is_relative_to(attempt) for path in paths), "R4 input escapes attempt directory")
    for path in paths:
        audit._source(path, source)
    config, inventory, dispatch, resolved, worker_dispatch, done, metadata, inputs, steps = paths
    run = e.read(config)
    allowed = set(e.file_names(e.TRAIN)) | {e.TRAIN + "-masks.jsonl"}
    job = e.read(resolved)
    e.check(run["spec"]["jobs"] == [job["job"]] and job["job"] == {"module": "full", "action": "r4"}
            and run["manifests"].keys() == allowed and run["source_sha"] == source[str(inventory)]
            and job["parent_config"] == source[str(config)], "R4 parent run lock differs")
    e.check(e.read(dispatch)["passed"] and e.read(worker_dispatch)["accepted"]
            and e.read(worker_dispatch)["rc"] == 0, "R4 training attempt was not accepted")
    completed = e.read(done)
    e.check(completed["r4"] and completed["cache_writes"] == 0, "R4 worker did not complete read-only training")
    e.check(all(run["manifests"][name] == source[str(e.MAN / name)] for name in allowed),
            "R4 training manifest differs from R3")
    receipt = e.read(metadata)
    matched = ("seed", "role", "panel", "panel_rows", "mask_manifest", "masks_read", "eligible_images",
               "skipped_images", "steps", "full_batch", "tail_images", "positive_cells", "negative_cells",
               "positive_negative_pairs", "optimizer", "lr", "weight_decay", "cached_query_hits")
    e.check(receipt["family"] == "r4" and receipt["heads"].keys() == set(env.MODES)
            and all(receipt[key] == original[key] for key in matched),
            "R4 fit settings or training exposure differ from R3")
    e.check(source[str(inputs)] == receipt["mask_stream_sha256"] == original["mask_stream_sha256"]
            and source[str(steps)] == receipt["steps_sha256"], "R4 fit stream digest differs")
    step_rows = list(e.lines(steps))
    e.check(len(step_rows) == receipt["steps"] and all(
        row["step"] == i and row["images"] == receipt["full_batch"] and row["modes"].keys() == set(env.MODES)
        for i, row in enumerate(step_rows, 1)
    ), "R4 fit steps differ from locked schedule")
    heads = {}
    for mode in env.MODES:
        saved = receipt["heads"][mode]
        checkpoints = saved["checkpoints"]
        e.check([r["step"] for r in checkpoints] == [0, 96, 192]
                and checkpoints[-1] == saved["final"] and saved["frozen"]
                and checkpoints[0]["weights"] == original["heads"][mode]["checkpoints"][0]["weights"]
                and checkpoints[-1]["weights"] != checkpoints[0]["weights"],
                f"R4 {mode} checkpoint schedule, initialization or update differs")
        for record in checkpoints:
            path = Path(record["path"]).resolve()
            e.check(path.parent == directory / mode and record["family"] == "r4"
                    and record["mode"] == mode and record["seed"] == receipt["seed"],
                    f"R4 {mode} checkpoint identity differs")
            audit._source(path, source)
            e.check(source[str(path)] == record["sha256"], f"R4 {mode} checkpoint digest differs")
        initial, final = (r3_train.load_head(record, "cpu") for record in (checkpoints[0], checkpoints[-1]))
        e.check(all(type(head) is rx.R4Head for head in (initial, final)), f"wrong model family for {mode}")
        heads[mode] = (initial, final)
    return heads


def _tiny(row):
    return row["mask_pixels"] * 400 < audit.diagnostics._SOURCE**2


def _smoke_indices(rows):
    sizes = set()
    for i, row in enumerate(rows):
        small = _tiny(row)
        if small not in sizes:
            yield i
            sizes.add(small)
        if len(sizes) == 2:
            return


def _smoke_dev(source):
    rows = [r for r in e.panel("dev1", 42, True) if r["visibility"] == "visible"]
    examples = [rows[i] for i in _smoke_indices(rows)]
    groups = {row["group_id"] for row in examples}
    source_path = audit._pinned_masks("dev1-masks.jsonl", source)
    with TemporaryDirectory(prefix="e003-r4-smoke-") as directory:
        path = Path(directory) / "masks.jsonl"
        with path.open("x") as stream:
            for record in e.lines(source_path):
                if record["group_id"] in groups:
                    e.log(stream, **record)
        masks, _ = audit.diagnostics._locked_masks(examples, path)
    return examples, masks


def _smoke_heads(old):
    heads = {}
    for mode in env.MODES:
        initial = rx.R4Head().eval()
        initial.load_state_dict(old[mode][0].state_dict(), strict=True)
        final = rx.R4Head().eval()
        final.load_state_dict(initial.state_dict(), strict=True)
        final.network[-1].weight[0, 0] = .2
        heads[mode] = (initial, final)
    return heads


def _replay(split, entries, previous, cache, r3, r4, masks, out, panel, neighbors):
    rows = []
    with (out / f"{split}.jsonl").open("x") as stream:
        for i, entry in entries:
            audit.check_quota()
            if split == "train":
                (row, record), exposure = entry
                mask = audit._mask(record, exposure, row, i)
            else:
                row = entry
                mask = torch.zeros(256, dtype=torch.bool)
                mask[list(masks[row["group_id"]]["cells"])] = True
            gid = row["group_id"]
            old = previous[gid]
            e.check(all(row[key] == old[key] for key in ("view_id", "mask_pixels"))
                    and int(mask.sum()) == old["positive_cells"], f"prior mask or view differs for {gid}")
            item = dict(group_id=gid, view_id=row["view_id"], mask_pixels=row["mask_pixels"],
                        tiny=_tiny(row), positive_cells=mask.nonzero().flatten().tolist(), modes={})
            evidence = cache.inputs(row)
            for mode in env.MODES:
                data = evidence[mode]
                distances = data.distances
                start, final = r4[mode]
                r3_scores = r3[mode][192](data)
                r4_scores = final(data)
                e.check(torch.equal(start(data), distances.mean(0)) and distances.shape == (2, 256)
                        and r3_scores.shape == r4_scores.shape == (256,)
                        and all(torch.isfinite(x).all() for x in (distances, r3_scores, r4_scores)),
                        f"R4 scores, mean initialization or inputs differ for {gid}/{mode}")
                item["modes"][mode] = {}
                for k in env.BUDGETS:
                    case = evaluate(distances, r3_scores, r4_scores, mask, k)
                    env._verify_prior(case, old["modes"][mode]["top_k"][str(k)], mask, gid)
                    if panel is not None:
                        env._verify_gpu(row, panel, neighbors[gid], mode, k, case, e.tensor_hash(distances.amin(0)))
                    item["modes"][mode][str(k)] = case
            e.log(stream, **item)
            rows.append(item)
            if len(rows) % 64 == 0:
                print(f"{split} {len(rows)}", flush=True)
    return rows


@torch.inference_mode()
def run(attempt, out, threads):
    started = perf_counter()
    audit.check_quota()
    source = {}
    for module in (sys.modules[__name__], env, audit, e, r3_train, rx, routing, audit.quality,
                   audit.panels, audit.diagnostics, audit.bridge):
        audit._source(Path(module.__file__).resolve(), source)
    for name in ("with-e001.sh", "records/DECISIONS.md"):
        audit._source(Path(name).resolve(), source)
    env._check_inputs(source)
    cache = audit.SealedCache(source)
    train, old, _, metadata = audit._training(cache, source)
    audit.check_quota()
    if attempt is None:
        heads = _smoke_heads(old)
        train_indices = list(_smoke_indices([entry[0][0] for entry in train]))
        train_entries = [(i, train[i]) for i in train_indices]
        dev, masks = _smoke_dev(source)
        panel, neighbors = None, None
        label = "smoke_synthetic_weights"
    else:
        heads = _r4_heads(attempt, metadata, source)
        panel, masks, neighbors = audit._dev1(metadata, source)
        dev = [row for row in panel.rows if row["visibility"] == "visible"]
        e.check(len(train) == 1536 and len(dev) == len(masks) == 96, "locked denominators changed")
        train_entries = list(enumerate(train))
        label = "r4_trained_checkpoint"
    out.mkdir(mode=0o700, parents=True)
    summary, comparisons = [], []
    samples = {}
    for split, entries in ((env.DEV, list(enumerate(dev))), ("train", train_entries)):
        audit.check_quota()
        expected = {entry[0][0]["group_id"] if split == "train" else entry["group_id"] for _, entry in entries}
        prior = {r["group_id"]: r for r in env._prior_records(split, source) if r["group_id"] in expected}
        e.check(prior.keys() == expected and len(expected) == len(entries), f"prior coverage differs for {split}")
        rows = _replay(split, entries, prior, cache, old, heads, masks, out,
                       panel if split == env.DEV else None, neighbors)
        a, b = aggregate(split, rows)
        summary.extend(a)
        comparisons.extend(b)
        samples[split] = dict(workpieces=len(rows), tiny=sum(r["tiny"] for r in rows),
                              r3_layouts_verified=12 * len(rows),
                              gpu_r3_layouts_verified=12 * len(rows) if panel is not None and split == env.DEV else 0)
    audit.check_quota()
    env._csv(out / "summary.csv", [dict(audit_scope=label, **r) for r in summary])
    env._csv(out / "comparisons.csv", [dict(audit_scope=label, **r) for r in comparisons])
    outputs = {p.name: e.digest(p) for p in sorted(out.iterdir())}
    audit.check_quota()
    e.write(out / "receipt.json", dict(
        command=["CUDA_VISIBLE_DEVICES=''", "bash", "with-e001.sh", "-m", "r4_audit", *sys.argv[1:]],
        scope=label, r4_attempt=str(attempt) if attempt is not None else None,
        evidence_kind="local-measurement", device="cpu", host=gethostname(),
        torch=str(torch.__version__), threads=threads, wall_s=perf_counter() - started,
        eligible_panels="Locked mask-visible train and dev1 on unchanged seed 42 A+B. No QA outcomes.",
        projection="Prediction-only endpoints with maximal top-K overlap. Lower raster index breaks ties.",
        tiny_rule="Mask foreground occupies less than 0.25 percent of the original image.",
        input_sha256=source, output_sha256=outputs, samples=samples,
        verified_r4_initial_weights={mode: e.weights(heads[mode][0]) for mode in env.MODES},
        r4_weight_sha256={mode: e.weights(heads[mode][1]) for mode in env.MODES},
    ))
    print(f"completed {out} receipt_sha256={e.digest(out / 'receipt.json')}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    use = cli.add_mutually_exclusive_group(required=True)
    use.add_argument("--attempt", type=Path, help="accepted R4 training attempt directory")
    use.add_argument("--smoke", action="store_true", help="two workpieces per split with synthetic weights")
    cli.add_argument("--threads", type=int, choices=(2, 3, 4), default=4)
    args = cli.parse_args()
    e.check(gethostname() == "gpu41" and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and Path(__file__).resolve().is_relative_to(Path.home() / "VTC-Research-lt-e003"),
            "R4 audit requires CPU on the gpu41 E003 worktree")
    audit.check_quota()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    attempt = None if args.smoke else args.attempt.resolve()
    out = e.ROOT / "scores" / "r4-audit-v1"
    out /= "smoke" if attempt is None else f"{attempt.parent.name}-{attempt.name}"
    run(attempt, out, args.threads)


if __name__ == "__main__":
    main()
