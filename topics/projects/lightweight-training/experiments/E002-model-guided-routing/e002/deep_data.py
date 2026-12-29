"""Freeze the E002 discovery extension while retaining the pilot question rows."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import time

import PIL

from . import catalog, materialize, prepare, questions, split
from .cohort import Sample, read_lines
from .config import PILOT, REALIAD_DATA, digest, load_pilot, run_dir
from .runlog import now, write_json

PAIR_CAP = 10
BATCHES = ("deep_1", "deep_2")


def extend_category(category, product_index, views, frozen, existing, config, excluded):
    """Choose disjoint additions, favoring opposite requested area bins in the two deep batches."""
    groups = defaultdict(list)
    for row in views:
        groups[row["group_id"]].append(row)
    excluded_groups = set(frozen["rejected_groups"])
    for entries in frozen["reserved"].values():
        excluded_groups.update(entries)
    excluded_groups.update(info["group_id"] for info in frozen["support"].values())
    excluded_groups.update(pair[side]["group_id"] for pair in existing for side in ("visible", "normal"))
    pool = [view for group, rows in groups.items() if group not in excluded_groups for view in rows]
    seed = config["seed"]
    tiny_lt = config["data"]["tiny_fraction_lt"]
    found = {kind: split.candidates(pool, kind, tiny_lt, seed, excluded) for kind in ("normal", "visible")}
    refs = defaultdict(dict)
    for label, info in frozen["support"].items():
        for view in groups[info["group_id"]]:
            if view["object_id"] == info["object_id"] and view["visibility"] == "normal":
                refs[view["camera"]][label] = view["view_id"]
    normal_by_camera = defaultdict(list)
    for normal in found["normal"]:
        normal_by_camera[normal["camera"]].append(normal)
    options = [(visible, normal) for visible in found["visible"] for normal in normal_by_camera[visible["camera"]]]
    edges = [(visible["group_id"], normal["group_id"]) for visible, normal in options]
    goal = split.capacity(edges, PAIR_CAP - len(existing))
    ids = split.pair_ids(seed, options)
    remaining = list(range(len(options)))
    counts = Counter(pair["visible"]["area_bin"] for pair in existing)
    cameras = Counter(pair["camera"] for pair in existing)
    requested = ("tiny", "larger") if product_index % 2 == 0 else ("larger", "tiny")
    additions = []
    for slot in range(goal):
        def priority(index):
            visible, _ = options[index]
            area, camera = visible["area_bin"], visible["camera"]
            size_rank = area != requested[slot] if slot < len(requested) else counts[area]
            return size_rank, cameras[camera], ids[index]

        for index in sorted(remaining, key=priority):
            chosen = set(edges[index])
            tail = [other for other in remaining if chosen.isdisjoint(edges[other])]
            still_needed = goal - slot - 1
            if split.capacity([edges[other] for other in tail], still_needed) == still_needed:
                break
        else:
            raise ValueError(f"failed to realize matched pair capacity for {category}")
        visible, normal = options[index]
        camera = visible["camera"]
        if set(refs[camera]) != set(split.LABELS):
            raise ValueError(f"{category} has no two frozen normal supports on {camera}")
        additions.append(dict(pair_id=ids[index].hex(), product=category, camera=camera,
                              order=len(existing) + slot, visible=split.summary(visible),
                              normal=split.summary(normal), support=refs[camera], small_batch=slot < len(BATCHES)))
        counts[visible["area_bin"]] += 1
        cameras[camera] += 1
        remaining = tail
    return additions, dict(capacity=len(existing) + goal,
                           candidates={kind: len(entries) for kind, entries in found.items()},
                           deep_requested_area=dict(zip(BATCHES, requested)))


def select_product(job):
    return extend_category(*job)


def plan_extension(book, pilot_sample, config, excluded, workers):
    products = pilot_sample.manifest["products"]
    per_product = pilot_sample.manifest["per_product"]
    by_product = defaultdict(list)
    existing = defaultdict(list)
    for row in book["rows"]:
        if row["category"] in per_product:
            by_product[row["category"]].append(row)
    for pair in pilot_sample.pairs:
        existing[pair["product"]].append(pair)
    jobs = [(category, index, by_product[category], per_product[category], existing[category], config, excluded)
            for index, category in enumerate(products["discovery"])]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        choices = list(pool.map(select_product, jobs))
    plan = dict(products=products, per_product={}, small_batch=list(pilot_sample.manifest["small_batch_pairs"]))
    cohorts = dict(pilot=[pair["pair_id"] for pair in pilot_sample.pairs], added=[], deep_1=[], deep_2=[])
    for category, (additions, info) in zip(products["discovery"], choices):
        cohorts["added"].extend(pair["pair_id"] for pair in additions)
        for batch, pair in zip(BATCHES, additions):
            cohorts[batch].append(pair["pair_id"])
        plan["per_product"][category] = dict(per_product[category], **info, pairs=existing[category] + additions)
    plan["small_batch"].extend(pair_id for batch in BATCHES for pair_id in cohorts[batch])
    return plan, cohorts


def verify_seals(plan, book, config):
    rows = book["rows"]
    roles = split.roles(plan)
    roles["same_product_reserve"] = roles.pop("reserve")
    roles["cross_product_reserve"] = {
        row["group_id"] for row in rows if row["category"] in plan["products"]["reserved"]
    }
    return split.check_isolation(rows, roles) | {"selected_queries": split.check_queries(plan, rows, config["seed"])}


def assemble(plan, pilot_sample, lookup, checked, conflicts, report, config):
    pairs = split.pairs_of(plan)
    pilot_ids = {pair["pair_id"] for pair in pilot_sample.pairs}
    alignment = {row["a"]: row for row in report["comparisons"] if row["relation"] == "query-vs-R1-support"}
    items, asks, gaps = [], [], []
    for pair in pairs:
        if pair["pair_id"] in pilot_ids:
            for name in ("normal", "visible"):
                view_id = pair[name]["view_id"]
                item = pilot_sample.items[view_id]
                if any(item[key] != checked[view_id][key] for key in prepare.VIEWS):
                    raise ValueError(f"pilot pixel provenance changed for {view_id}")
                items.append(item)
            asks.extend(pilot_sample.by_pair[pair["pair_id"]])
            gaps.extend(row for row in pilot_sample.gaps if row["pair_id"] == pair["pair_id"])
            continue
        menus = {kind: questions.menu_for(pair["pair_id"], kind, config["seed"]) for kind in questions.KINDS}
        for side in ("normal", "visible"):
            item, truth, unavailable = prepare.describe(pair, pair[side], lookup, checked, conflicts,
                                                        plan["small_batch"], alignment)
            items.append(item)
            for kind in questions.KINDS:
                if kind in truth:
                    asks.append(questions.make_question(item, pair["pair_id"], kind, truth, menus[kind], config))
                else:
                    gaps.append(dict(view_id=item["view_id"], pair_id=pair["pair_id"], kind=kind,
                                     product=pair["product"], role=item["role"], reason=unavailable[kind]))
    supports = [prepare.describe_support(use, lookup, checked) for use in sorted(
        split.support_views(plan).values(), key=lambda use: (use["product"], use["camera"], use["label"]))]
    for support in supports:
        prior = pilot_sample.support_rows.get(support["view_id"])
        if prior:
            if any(prior[key] != value for key, value in support.items() if key != "pairs"):
                raise ValueError(f"pilot support metadata changed for {support['view_id']}")
            if not set(prior["pairs"]) <= set(support["pairs"]):
                raise ValueError(f"pilot support users changed for {support['view_id']}")
    prepare.check_files(items + supports, lookup)
    return pairs, items, asks, gaps, supports


def freeze(run, pilot_run, workers):
    start = time.perf_counter()
    config = load_pilot()
    pilot_sample = Sample(pilot_run)
    old_manifest = pilot_sample.manifest
    book = catalog.load(REALIAD_DATA, config)
    expected_inputs = dict(pilot_sha256=digest(PILOT), lock_sha256=book["hashes"]["lock.json"],
                           catalog_sha256=book["hashes"]["catalog.jsonl"],
                           splits_sha256=book["hashes"]["splits.json"],
                           dataset_revision=config["revisions"]["real_iad"],
                           catalog_role=config["data"]["catalog_role"], s0_train_views=book["s0_train"])
    if old_manifest["inputs"] != expected_inputs:
        raise ValueError("pilot run and extended freeze inputs disagree")
    if old_manifest["resize"]["pillow"] != PIL.__version__:
        raise ValueError("Pillow revision differs from the frozen pilot")
    if len(pilot_sample.pairs) != 36 or len(pilot_sample.questions) != 213:
        raise ValueError("expected the completed 36-pair pilot")
    for product, frozen in old_manifest["per_product"].items():
        if len(frozen["pairs"]) != 2 or frozen["missing"]:
            raise ValueError(f"pilot pair/support count differs for {product}")
    staging = run / ".deep-data-staging"
    output = staging / "data"
    if (run / "data").exists() or staging.exists():
        raise FileExistsError("data already exists or a previous attempt needs inspection")
    output.mkdir(parents=True)
    lookup = catalog.index(book["rows"])
    conflicts = questions.code_conflicts(book["rows"])
    checked, history = {}, []
    extracted = set()
    excluded = dict(old_manifest["excluded_views"])
    original_ids = set(pilot_sample.items)
    while True:
        plan, cohorts = plan_extension(book, pilot_sample, config, frozenset(excluded), workers)
        needed = {side["view_id"] for side in split.query_views(plan)} | set(split.support_views(plan))
        fresh = needed - checked.keys()
        if fresh:
            materialize.extract(fresh, output / "originals", book["hashes"]["lock.json"],
                                config["data"]["catalog_role"])
            extracted.update(fresh)
        for view_id in sorted(fresh):
            record, rgb, foreground = materialize.inspect(lookup[view_id], output, config["model"]["edge"])
            checked[view_id] = record | dict(rgb=rgb, foreground=foreground)
        report = prepare.screen(plan, lookup, checked)
        quarantine = {}
        for row in report["comparisons"]:
            if "near-duplicate" not in row["flags"]:
                continue
            group = {row["a"], row["b"]}
            if group <= original_ids:
                raise ValueError(f"pilot queries unexpectedly fail screening: {sorted(group)}")
            if row["a"] in original_ids and row["b"] in split.support_views(plan):
                raise ValueError(f"pilot query unexpectedly duplicates its support: {row['a']}")
            target = row["b"] if row["a"] in original_ids else row["a"]
            if target in split.support_views(plan):
                raise ValueError(f"screening must never quarantine a support: {target}")
            other = row["a"] if target == row["b"] else row["b"]
            quarantine.setdefault(target, []).append(f"{row['relation']} with {other} (mad {row['mad']})")
        history.append(dict(iteration=len(history) + 1, pairs=len(split.pairs_of(plan)),
                            comparisons=len(report["comparisons"]), quarantined=quarantine))
        print(json.dumps(history[-1]), flush=True)
        if not quarantine:
            break
        if len(history) >= 8 or quarantine.keys() & excluded.keys():
            raise ValueError("quarantine did not converge")
        excluded.update(quarantine)

    isolation = verify_seals(plan, book, config)
    pairs, items, asks, gaps, supports = assemble(plan, pilot_sample, lookup, checked, conflicts, report, config)
    for view_id in extracted - needed:
        for key in ("image", "mask"):
            path = checked[view_id][key]
            if path:
                (output / path).unlink()
    pairs_by_id = {row["pair_id"]: row for row in pairs}
    sizes = {batch: prepare.tally((pairs_by_id[key] for key in ids), lambda row: row["visible"]["area_bin"])
             for batch, ids in cohorts.items()}
    same_product_deficits = {category: PAIR_CAP - entry["capacity"] for category, entry in plan["per_product"].items()
                             if entry["capacity"] < PAIR_CAP}
    counts = dict(pairs=len(pairs), items=len(items), supports=len(supports), questions=len(asks), gaps=len(gaps),
                  products_with_pairs=len(plan["products"]["discovery"]),
                  s0_exposed_items=sum(row["s0_exposed"] for row in items))
    provenance = dict(frozen_utc=now(), command=[sys.executable, "-B", "-m", "e002.deep_data", *sys.argv[1:]],
                      seconds=round(time.perf_counter() - start, 3), pilot_run=str(pilot_run),
                      pilot_manifest_sha256=pilot_sample.manifest_sha256,
                      source_sha256={name: digest(Path(__file__).with_name(name))
                                     for name in ("deep_data.py", "prepare.py", "split.py", "materialize.py",
                                                  "questions.py", "cohort.py", "catalog.py", "config.py")},
                      materializer_sha256={name: digest(materialize.LEGACY / "realiad" / name)
                                           for name in ("freeze.py", "materialize.py")})
    manifest = dict(old_manifest, run_id=run.name, phase="deep-discovery",
                    parent=dict(run_id=pilot_run.name, manifest_sha256=pilot_sample.manifest_sha256),
                    limits=dict(old_manifest["limits"], per_product_pair_cap=PAIR_CAP, nested_pair_cap=len(plan["small_batch"])),
                    cohorts=cohorts, cohort_area_bins=sizes, small_batch_pairs=plan["small_batch"],
                    per_product={product: dict(entry, pairs=[pair["pair_id"] for pair in entry["pairs"]])
                                 for product, entry in plan["per_product"].items()},
                    per_product_pair_deficits=same_product_deficits, excluded_views=excluded, isolation=isolation,
                    queries=isolation["selected_queries"], counts=counts,
                    coverage=prepare.coverage(pairs, items, asks, gaps, questions.KINDS))
    write_json(output / "manifest.json", manifest)
    for name, records in (("pairs", pairs), ("items", items), ("supports", supports),
                          ("questions", asks), ("gaps", gaps)):
        prepare.write_lines(output / f"{name}.jsonl", records)
    write_json(output / "qc.json", dict(thresholds=materialize.QC, history=history, quarantine=excluded,
                                       comparisons=report["comparisons"]))
    write_json(output / "deep_data_provenance.json", provenance)
    names = (*prepare.FILES, "deep_data_provenance.json")
    (output / "MANIFEST.sha256").write_text("".join(f"{digest(output / name)}  {name}\n" for name in sorted(names)))
    verified = Sample(staging)
    for name, rows, old_rows in (
        ("pairs", verified.pairs, pilot_sample.pairs),
        ("items", verified.items.values(), pilot_sample.items.values()),
        ("questions", verified.questions, pilot_sample.questions),
        ("gaps", verified.gaps, pilot_sample.gaps),
    ):
        if [row for row in rows if row["pair_id"] in set(cohorts["pilot"])] != list(old_rows):
            raise ValueError(f"extended sample changed a frozen pilot {name} row or its order")
    output.rename(run / "data")
    staging.rmdir()
    return dict(counts=counts, cohort_area_bins=sizes, history=history,
                manifest_sha256=verified.manifest_sha256, seconds=round(time.perf_counter() - start, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-run", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    result = freeze(run_dir(), args.pilot_run.resolve(), args.workers)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
