"""Freeze the E002 pilot sample: split, extract, re-verify, screen, question and hash it."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
from PIL import Image
import PIL

from . import catalog, materialize, questions, split
from .config import PILOT, REALIAD_DATA, digest, load_pilot, run_dir
from .runlog import Ledger, now, progress, write_json

FILES = ("manifest.json", "pairs.jsonl", "items.jsonl", "supports.jsonl", "questions.jsonl", "gaps.jsonl", "qc.json")
SCHEMA = "lt-e002/manifest-v1"
VIEWS = ("image", "image_sha256", "rgb_sha256", "resized_sha256", "mask", "mask_sha256")
PRODUCT_KEYS = ("groups", "rejected_groups", "normal_groups", "abnormal_groups", "support", "reserved",
                "reserved_count", "pool_count", "candidates", "capacity", "missing")
ALIGNED = ("ncc", "shift_cells", "ncc_aligned")
LIMITS = ("per_product_pair_cap", "nested_pair_cap", "same_product_reserve_divisor", "tiny_fraction_lt",
          "quadrant_fraction_min", "primary_support", "nested_alternate_support", "supports_per_request")


def line(row) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


def write_lines(path: Path, rows) -> None:
    path.write_text("".join(line(row) for row in rows), encoding="utf-8")


def tally(rows, key):
    return dict(sorted(Counter(key(row) for row in rows).items()))


def screen(plan, lookup, checked):
    """Every query against its supports, both items of each pair, and every two queries of a product."""
    rank = {side["view_id"]: index for index, side in enumerate(split.query_views(plan))}
    comparisons = []

    def add(left, right, relation, same_camera=True):
        measures = materialize.comparison(checked[left]["rgb"], checked[right]["rgb"], same_camera)
        comparisons.append(dict(a=left, b=right, relation=relation, same_camera=same_camera,
                                **measures, flags=materialize.flags(measures)))

    for pair in split.pairs_of(plan):
        normal, visible = pair["normal"]["view_id"], pair["visible"]["view_id"]
        for side in (normal, visible):
            for label, view_id in pair["support"].items():
                if view_id is not None:
                    add(side, view_id, f"query-vs-{label}-support")
        add(visible, normal, "pair-visible-vs-normal")
    for category in plan["products"]["discovery"]:
        views = [side["view_id"] for pair in plan["per_product"][category]["pairs"]
                 for side in (pair["normal"], pair["visible"])]
        for index, first in enumerate(views):
            for other in range(index + 1, len(views)):
                if other // 2 != index // 2:
                    add(views[other], first, "query-vs-query",
                        lookup[first]["camera"] == lookup[views[other]]["camera"])
    quarantine = {}
    for item in comparisons:
        if "near-duplicate" not in item["flags"]:
            continue
        first, second = item["a"], item["b"]
        culprit = max((first, second), key=lambda view_id: rank.get(view_id, -1))
        other = second if culprit == first else first
        quarantine.setdefault(culprit, []).append(f"{item['relation']} with {other} (mad {item['mad']})")
    return dict(comparisons=comparisons, quarantine=quarantine)


def describe(pair, side, lookup, checked, conflicts, small, alignment):
    """One query item with its label geometry and verified file locations, plus its truth and gaps."""
    row, view = lookup[side["view_id"]], checked[side["view_id"]]
    truth, unavailable, counts, location = questions.labels(
        row, view["foreground"], conflicting_group=row["group_id"] in conflicts)
    visible = side["visibility"] == "visible"
    item = dict(
        view_id=side["view_id"], pair_id=pair["pair_id"], product=pair["product"], camera=pair["camera"],
        role="visible" if visible else "normal", small_batch=pair["pair_id"] in small,
        object_id=side["object_id"], group_id=side["group_id"], defect_code=row["official_view_code"],
        defect_type=row.get("defect_type"), area_bin=side["area_bin"], mask_pixels=side["mask_pixels"],
        fg_fraction=round(side["mask_pixels"] / split.NATIVE_PIXELS, 8) if visible else None,
        quadrant=location, quadrant_counts=counts,
        coverage=materialize.cell_coverage(view["foreground"]) if visible else None,
        s0_exposed=side["s0_exposed"], alignment={key: alignment[side["view_id"]][key] for key in ALIGNED},
        **{key: view[key] for key in VIEWS})
    return item, truth, unavailable


def describe_support(use, lookup, checked):
    """One support view: who it is, which pairs use it, and its own verified file locations."""
    row, view = lookup[use["view_id"]], checked[use["view_id"]]
    return dict(view_id=use["view_id"], label=use["label"], product=use["product"], camera=use["camera"],
                object_id=row["object_id"], group_id=row["group_id"], visibility=row["visibility"],
                pairs=use["pairs"], s0_exposed=row["s0_exposed"], **{key: view[key] for key in VIEWS})


def check_files(records, lookup):
    """A record's path, member hash and decoded-RGB digest must be its own view's, from the catalog row."""
    for record in records:
        row = lookup[record["view_id"]]
        mask = "originals/" + row["mask_member"] if row["mask_member"] else None
        if (record["image"] != "originals/" + row["image_member"]
                or record["image_sha256"] != row["source_sha256"] or record["rgb_sha256"] != row["rgb_sha256"]
                or record["mask"] != mask or record["mask_sha256"] != row["mask_sha256"]):
            raise ValueError(f"file fields do not belong to the record's view: {record['view_id']}")


def coverage(pairs, items, asks, gaps, kinds):
    def by_kind(rows):
        return {kind: sum(row["kind"] == kind for row in rows) for kind in kinds}

    def under(rows, key):
        return {name: dict(items=sum(key(row) == name for row in items),
                           questions=by_kind([row for row in rows if key(row) == name]))
                for name in sorted({str(key(row)) for row in rows})}

    def asked(field, role=None):
        return {kind: tally([row for row in asks if row["kind"] == kind
                             and (role is None or row["role"] == role)], lambda row: row[field])
                for kind in kinds}

    return dict(
        items_by_role=tally(items, lambda row: row["role"]),
        questions={kind: tally([row for row in asks if row["kind"] == kind], lambda row: row["role"])
                   for kind in kinds},
        by_category={category: dict(
            pairs=sum(pair["product"] == category for pair in pairs),
            items=tally([row for row in items if row["product"] == category], lambda row: row["role"]),
            questions=by_kind([row for row in asks if row["product"] == category]),
            gaps=tally([row for row in gaps if row["product"] == category], lambda row: row["reason"]))
            for category in sorted({pair["product"] for pair in pairs})},
        by_camera={camera: dict(
            pairs=sum(pair["camera"] == camera for pair in pairs),
            questions=by_kind([row for row in asks if row["camera"] == camera]))
            for camera in sorted({pair["camera"] for pair in pairs})},
        by_defect_code={code: dict(
            items=sum(row["defect_code"] == code for row in items),
            questions=by_kind([row for row in asks if row["defect_code"] == code]))
            for code in sorted({row["defect_code"] for row in items})},
        by_area_bin=under(asks, lambda row: row["area_bin"]),
        by_truth=asked("truth_semantic"),
        by_role_truth={kind: {role: asked("truth_semantic", role)[kind] for role in ("normal", "visible")}
                       for kind in kinds},
        by_correct_letter=asked("truth_letter"),
        by_role_correct_letter={kind: {role: asked("truth_letter", role)[kind] for role in ("normal", "visible")}
                                for kind in kinds},
        gaps=tally(gaps, lambda row: row["reason"]))


def draw(plan, lookup, checked, small, output, edge):
    """One panel per pair: same-camera R1 support, normal item, visible item with the 24×24 grid."""
    folder = output / "overlays"
    folder.mkdir(exist_ok=True)
    for stale in folder.glob("*.jpg"):
        stale.unlink()
    written, sheets = [], []
    for pair in split.pairs_of(plan):
        normal, visible = pair["normal"], pair["visible"]
        row = lookup[visible["view_id"]]
        note = f"{row['official_view_code']} · {row['mask_pixels']} px · {visible['area_bin']}"
        tiles = [
            materialize.tile(checked[pair["support"]["R1"]]["rgb"], edge, note="R1 support, same camera"),
            materialize.tile(checked[normal["view_id"]]["rgb"], edge, note=f"normal item {normal['object_id']}"),
            materialize.tile(checked[visible["view_id"]]["rgb"], edge, checked[visible["view_id"]]["foreground"],
                             note=f"visible item {visible['object_id']} · {note}")]
        title = (f"{pair['product']} · {pair['camera']} · pair {pair['order']} · {pair['pair_id'][:12]}"
                 + (" · SMALL BATCH" if pair["pair_id"] in small else ""))
        sheet = materialize.panel(title, tiles, edge)
        name = f"pair-{pair['product']}-{pair['order']}-{pair['camera']}.jpg"
        sheet.save(folder / name, quality=90, subsampling=0)
        written.append(name)
        if pair["pair_id"] in small:
            sheets.append(sheet)
    if sheets:
        gap = 8
        board = Image.new("RGB", (sheets[0].width, len(sheets) * sheets[0].height + gap * (len(sheets) - 1)), (60, 60, 60))
        for index, sheet in enumerate(sheets):
            board.paste(sheet, (0, index * (sheet.height + gap)))
        board.save(folder / "small-batch.jpg", quality=88, subsampling=0)
        written.append("small-batch.jpg")
    return written


def reserved_summary(rows, category):
    views = [row for row in rows if row["category"] == category]
    groups = defaultdict(list)
    for row in views:
        groups[row["group_id"]].append(row)
    kinds = Counter(entry["kind"] for entry in split.classify(groups).values())
    return dict(groups=len(groups), views=len(views), **dict(sorted(kinds.items())))


def freeze(output: Path, data: Path, pilot: dict, ledger: Ledger, workers=1) -> dict:
    output, data = output.resolve(), Path(data)
    output.mkdir(parents=True, exist_ok=True)
    seconds = defaultdict(float)
    clock = time.perf_counter()
    book = catalog.load(data, pilot)
    rows = book["rows"]
    lookup = catalog.index(rows)
    conflicts = questions.code_conflicts(rows)
    seconds["catalog"] = time.perf_counter() - clock
    excluded, checked, history = {}, {}, []
    while True:
        clock = time.perf_counter()
        plan = split.build(rows, pilot, frozenset(excluded), workers)
        seconds["split"] += time.perf_counter() - clock
        needed = sorted({side["view_id"] for side in split.query_views(plan)} | set(split.support_views(plan)))
        clock = time.perf_counter()
        materialize.extract(needed, output / "originals", book["hashes"]["lock.json"], pilot["data"]["catalog_role"])
        for view_id in needed:
            if view_id not in checked:
                record, rgb, foreground = materialize.inspect(lookup[view_id], output, pilot["model"]["edge"])
                checked[view_id] = record | dict(rgb=rgb, foreground=foreground)
        seconds["extract"] += time.perf_counter() - clock
        clock = time.perf_counter()
        report = screen(plan, lookup, checked)
        fresh = {view_id: why for view_id, why in report["quarantine"].items() if view_id not in excluded}
        history.append(dict(iteration=len(history) + 1, pairs=len(split.pairs_of(plan)),
                            comparisons=len(report["comparisons"]), quarantined=fresh))
        seconds["screen"] += time.perf_counter() - clock
        if not fresh:
            break
        if len(history) > 4:
            raise ValueError("quarantine did not converge")
        excluded.update(fresh)
    clock = time.perf_counter()
    small = plan["small_batch"]
    isolation = split.check_isolation(rows, split.roles(plan))
    queries = split.check_queries(plan, rows, pilot["seed"])
    alignment = {item["a"]: item for item in report["comparisons"] if item["relation"] == "query-vs-R1-support"}
    pairs, items, asks, gaps = [], [], [], []
    for pair in split.pairs_of(plan):
        pair["small_batch"] = pair["pair_id"] in small
        pairs.append(pair)
        menus = {kind: questions.menu_for(pair["pair_id"], kind, pilot["seed"]) for kind in questions.KINDS}
        for side in (pair["normal"], pair["visible"]):
            item, truth, unavailable = describe(pair, side, lookup, checked, conflicts, small, alignment)
            items.append(item)
            for kind in questions.KINDS:
                if kind in truth:
                    asks.append(questions.make_question(item, pair["pair_id"], kind, truth, menus[kind], pilot))
                else:
                    gaps.append(dict(view_id=item["view_id"], pair_id=pair["pair_id"], kind=kind,
                                     product=pair["product"], role=item["role"], reason=unavailable[kind]))
    supports = [describe_support(use, lookup, checked) for use in sorted(
        split.support_views(plan).values(), key=lambda use: (use["product"], use["camera"], use["label"]))]
    check_files(items + supports, lookup)
    ledger.add(pairs=len(pairs), items=len(items), questions=len(asks), gaps=len(gaps), supports=len(supports))
    per_product = {category: {**{key: info[key] for key in PRODUCT_KEYS},
                              "pairs": [pair["pair_id"] for pair in info["pairs"]]}
                   for category, info in plan["per_product"].items()}
    quarantine = {view_id: why for view_id, why in sorted(report["quarantine"].items())}
    qc = dict(
        thresholds=materialize.QC,
        reading=dict(
            mad="mean absolute gray difference on 256², 0-255",
            ncc="zero-mean normalised correlation", ncc_flip="NCC against the horizontally mirrored image",
            shift_native="(dx, dy) native pixels moving the second image onto the first, phase correlation",
            shift_cells="the same move in 24×24 cells (42.67 native pixels)",
            ncc_aligned="NCC after that move, on the valid overlap",
            flags=dict(**{"near-duplicate": "mad and ncc within the duplicate thresholds"},
                       **{"mirror-suspect": "the mirrored image correlates well and the upright one poorly"},
                       **{"flip-correlates-better": "the mirrored image correlates better by the margin"},
                       offset="a move of at least offset_cells raises NCC by aligned_gain"),
            quarantine="a near-duplicate isolates the query involved (the later one of two queries); the split is re-run"),
        history=history, comparisons=report["comparisons"], quarantine=quarantine)
    manifest = dict(
        schema=SCHEMA, run_id=output.parent.name, seed=pilot["seed"], hash_domains=pilot["data"]["hash_domains"],
        inputs=dict(pilot_sha256=digest(PILOT), lock_sha256=book["hashes"]["lock.json"],
                    catalog_sha256=book["hashes"]["catalog.jsonl"], splits_sha256=book["hashes"]["splits.json"],
                    dataset_revision=pilot["revisions"]["real_iad"], catalog_role=pilot["data"]["catalog_role"],
                    s0_train_views=book["s0_train"]),
        limits={key: pilot["data"][key] for key in LIMITS},
        resize=dict(edge=pilot["model"]["edge"], method="RGB, PIL bicubic square", pillow=PIL.__version__),
        products=plan["products"],
        reserved_products={category: reserved_summary(rows, category) for category in plan["products"]["reserved"]},
        small_batch_pairs=small, per_product=per_product, excluded_views=quarantine, isolation=isolation,
        queries=queries,
        counts=dict(
            products_with_pairs=len({pair["product"] for pair in pairs}), pairs=len(pairs), items=len(items),
            questions={kind: dict(Counter(row["role"] for row in asks if row["kind"] == kind))
                       for kind in questions.KINDS},
            gaps=tally(gaps, lambda row: row["reason"]), supports=len(supports),
            s0_exposed_items=sum(row["s0_exposed"] for row in items)),
        coverage=coverage(pairs, items, asks, gaps, questions.KINDS))
    write_json(output / "manifest.json", manifest)
    write_lines(output / "pairs.jsonl", pairs)
    write_lines(output / "items.jsonl", items)
    write_lines(output / "supports.jsonl", supports)
    write_lines(output / "questions.jsonl", asks)
    write_lines(output / "gaps.jsonl", gaps)
    write_json(output / "qc.json", qc)
    seconds["assemble"] = time.perf_counter() - clock
    clock = time.perf_counter()
    overlays = draw(plan, lookup, checked, small, output, pilot["model"]["edge"])
    seconds["overlays"] = time.perf_counter() - clock
    hashes = {name: digest(output / name) for name in FILES}
    (output / "MANIFEST.sha256").write_text("".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes)))
    return dict(
        prepared_utc=now(), command=[sys.executable, *sys.argv], python=platform.python_version(),
        numpy=np.__version__, pillow=PIL.__version__, seconds={key: round(value, 3) for key, value in seconds.items()},
        materializer=dict(module="realiad.materialize", cwd=str(materialize.LEGACY), views=len(needed), workers=workers),
        counts=manifest["counts"], history=history, manifest_sha256=digest(output / "MANIFEST.sha256"),
        overlays={name: digest(output / "overlays" / name) for name in overlays})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REALIAD_DATA)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=0, help="product processes; 0 uses one per discovery product")
    args = parser.parse_args()
    pilot = load_pilot()
    output = (args.output or run_dir() / "data").resolve()
    ledger = Ledger("prepare-data")
    ledger.start()
    workers = args.workers or min(len(pilot["data"]["discovery_products"]), os.cpu_count() or 1)
    result = freeze(output, args.data, pilot, ledger, workers)
    write_json(output / "prepared.json", result)
    ledger.end()
    progress(f"data frozen: {result['counts']} MANIFEST.sha256 {result['manifest_sha256'][:16]}")
    print(json.dumps(dict(counts=result["counts"], history=result["history"], seconds=result["seconds"],
                          manifest_sha256=result["manifest_sha256"]), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
