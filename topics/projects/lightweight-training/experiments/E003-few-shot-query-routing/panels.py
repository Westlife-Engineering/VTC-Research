"""Rebuild and audit the frozen E003 CPU panels from the pinned E001 sources."""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from lt import data_build as base, data_extra, reference_panels as reference
from lt import score_io, train_extension as extension
from lt.data import load_image, read_member

A2_ORIGINAL = "7c2b8f19c8626349275c6ccc2756e0d34f2f80576ec721fb2b87fdd9934f024a"
A2_LOCK = "a1409ac7f8ff274676df7fdf3fd8017bf319c65a9e6288c78e57c17d1a54dee1"
E001_REV = "70ba7cca95057dcd2e529e8f83dc0f9a04570046"
E002_REV = "e067169cfceca102b2476c29748781f6882bb2de"
VISIBILITY = {"visible": 24, "normal": 12, "invisible": 12}


def digest(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    result = sha256()
    for block in iter(lambda: stream.read(2**20), b""):
        result.update(block)
    return result.hexdigest()


def save(path, data):
    if path.exists():
        base.require(data == path.read_bytes(), f"Frozen output mismatch: {path}")
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("xb") as stream:
        stream.write(data)
    os.link(tmp, path)
    tmp.unlink()


def save_json(path, data):
    save(path, (json.dumps(data, indent=2, sort_keys=True) + "\n").encode())


def checkpoint(root):
    if (root / ".ops-20270101/LOW").exists():
        raise SystemExit("Quota stop marker is active")


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def catalog_inputs():
    """Parse only train, design and bank rows from the lock-pinned role index."""
    lock_path = base.DATA / "lock.json"
    base.verify(lock_path, base.LOCK)
    lock = json.loads(lock_path.read_bytes())
    base.require(lock["dataset_revision"] == base.REV, "Wrong Real-IAD revision")
    for name in ("catalog-design.jsonl", "splits.json", "sources.json"):
        base.require(digest(base.DATA / name) == lock["files"][name], name)
    receipt = base.DATA.parent / "assets/verified.json"
    base.verify(receipt, "5b91a2f3773055f88234a52d2a2b720a8b9b7fbe510a42eb642ec707fc3e768f")
    old_views = set(json.loads((base.DATA / "splits.json").read_bytes())["train"])
    cats = set(lock["training_categories"])
    source, external_rgb = extension.fourier_fingerprints()
    groups, ownership, omitted = defaultdict(dict), {}, set()
    catalog = sha256()
    with (base.DATA / "catalog.jsonl").open("rb") as stream:
        for line in stream:
            catalog.update(line)
            role = extension.ROLE.search(line).group(1)
            if role not in (b"train", b"design", b"bank"):
                continue
            row = json.loads(line)
            group = row["group_id"]
            base.require(row["category"] in cats and row["object_id"] == group, "Invalid allowed identity")
            base.require(row["camera"] not in groups[group], f"Duplicate camera {group}")
            base.require(row["source_sha256"] not in source, "Historical Fourier file overlap")
            for field in ("source_sha256", "rgb_sha256"):
                value = row[field]
                base.require(ownership.setdefault((field, value), group) == group,
                             f"Cross-group identity {field}")
            if row["view_id"] in old_views:
                base.require(role == b"train", "S0 role mismatch")
                omitted.add(group)
            groups[group][row["camera"]] = row
    base.require(catalog.hexdigest() == lock["files"]["catalog.jsonl"], "Catalog digest mismatch")
    base.require(len(omitted) == len(old_views) == 4096, "Incomplete S0 exclusion")
    with (base.DATA / "catalog-design.jsonl").open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            base.require(row["role"] == "design" and groups[row["group_id"]][row["camera"]] == row,
                         "Design catalog differs")
    supports = defaultdict(list)
    bank = {}
    for group, views in groups.items():
        first = views["C1"]
        base.require(sorted(views) == base.CAMERAS and
                     len({v["capture_timestamp"] for v in views.values()}) == 1 and
                     len({(v["role"], v["category"]) for v in views.values()}) == 1, group)
        if group in omitted or any("filename_code" in v for v in views.values()):
            omitted.add(group)
        elif first["role"] in ("train", "bank") and all(
                v["visibility"] == "normal" for v in views.values()):
            supports[first["role"], first["category"]].append(group)
            if first["role"] == "bank":
                reference.validate_bank(views)
                bank[group] = views
    base.require(len(supports) == 48 and len(bank) == 768, "Incomplete support pools")
    for (_, cat), ids in supports.items():
        ids.sort(key=lambda group: base.key(cat, group))
        base.require(len(ids) >= 2, f"Missing supports in {cat}")
        del ids[2:]
        omitted.update(ids)
    print("Real-IAD sources verified. Decoded metadata from the three authorized roles.", flush=True)
    return groups, omitted, supports, external_rgb, bank


def build(root, source_dir):
    groups, omitted, supports, external_rgb, _ = catalog_inputs()
    checkpoint(root)
    base.sample(source_dir, base.PANELS + [("route", 768)], groups, omitted, supports, external_rgb)
    for name, expected in data_extra.PARENT.items():
        base.verify(source_dir / (name + ".jsonl"), expected)
    checkpoint(root)
    train = data_extra.bundles(groups, omitted, "train", 96)
    base.write(source_dir, "pair_train", data_extra.paired(groups, supports, external_rgb, train))
    panels = extension.existing(source_dir)
    checkpoint(root)
    groups, supports, remaining, audit = extension.pool(panels)
    selected, skipped = extension.select(remaining)
    audit["skipped_ambiguous_views"] = skipped
    rows = extension.assemble(selected, panels["warm"], groups, supports, external_rgb)
    base.require(len(rows) == 3072, "Incorrect A2 count")
    base.require(sha256(extension.wire(rows)).hexdigest() == A2_ORIGINAL, "Unstratified parent digest mismatch")
    extension.validate_rows(rows)
    order = extension.stratified_order(rows)
    scheduled = [rows[index] for index in order]
    base.require(sha256(extension.wire(scheduled)).hexdigest() == A2_LOCK, "A2 stratified parent digest mismatch")
    extension.validate_rows(scheduled)
    base.write(root / "manifests", "a2_stratified_3072", scheduled)
    save_json(source_dir / "training-order.json", {
        "original_sha256": A2_ORIGINAL, "stratified_sha256": A2_LOCK,
        "indices": order, "pool": audit, "seed": 42,
    })


def pilot_rows(rows):
    pilot = []
    for state, count in VISIBILITY.items():
        ranked = sorted((row for row in rows if row["visibility"] == state),
                        key=lambda row: base.key(row["group_id"]))
        base.require(len(ranked) >= count, f"Too few pilot candidates for {state}")
        pilot.extend(ranked[:count])
    base.require(len({r["group_id"] for r in pilot}) == 48, "Duplicate pilot group")
    return pilot


def main_and_router(rows):
    main, routes = [], []
    for row in rows:
        base.require(all(len(row[k]) == len(set(row[k])) == 2 for k in reference.SLOTS),
                     "Expected two distinct references")
        main.append(row | {k: row[k][:1] for k in reference.SLOTS})
        routes.append(dict(
            group_id=row["group_id"], view_id=row["view_id"], category=row["category"],
            camera=row["camera"], seed=row["seed"], llm_support_ids=row["support_view_ids"][:1],
            router_support_ids=row["support_view_ids"], router_support_group_ids=row["support_group_ids"],
            router_support_uris=row["supports"], router_support_sha256s=row["support_sha256s"],
        ))
    return main, routes


def check_panel(name, rows, groups, allocations):
    seen_queries, seen_qids = set(), set()
    expected_role = "train" if name == "a2_stratified_3072" else "design"
    reference_role = "train" if expected_role == "train" else "bank"
    for row in rows:
        group, category, camera = (row[k] for k in ("group_id", "category", "camera"))
        key = (reference_role, category)
        original = groups[group][camera]
        base.require(group not in seen_queries and row["object_id"] == group, f"Duplicate group {group}")
        seen_queries.add(group)
        base.require(row["seed"] == 42 and row["role"] == expected_role and
                     row["support_role"] == reference_role and row["image"] == base.uri(original) and
                     row["view_id"] == original["view_id"] and row["rgb_sha256"] == original["rgb_sha256"],
                     f"Query identity {group}")
        refs = allocations[key]
        base.require(row["support_group_ids"] == refs and group not in refs, f"Reference identity {group}")
        for index, ref in enumerate(refs):
            support = groups[ref][camera]
            base.require(support["role"] == reference_role and support["category"] == category and
                         support["camera"] == camera and support["official_view_code"] == "OK" and
                         support["object_defect_code"] == "OK" and support["visibility"] == "normal" and
                         not support["mask_sha256"] and row["support_view_ids"][index] == support["view_id"] and
                         row["support_sha256s"][index] == support["source_sha256"] and
                         row["supports"][index] == base.uri(support),
                         f"Reference identity {group} {index}")
        for field in score_io.FIELDS:
            q = row["questions"][field]
            qid = q["question_id"]
            base.require(qid == base.key("v1", row["view_id"], field) and qid not in seen_qids,
                         f"Question ID mismatch {qid}")
            seen_qids.add(qid)
            score_io.validate_question(row, field, q)
        expected_truth = dict(vis="Yes" if original["visibility"] == "visible" else "No",
                              type=row["code"], loc=row["loc"])
        base.require(all(row["questions"][f]["semantic_answer"] == truth for f, truth in expected_truth.items()),
                     f"Semantic target changed {group}")


def exposure(groups, panels, source_dir, root):
    """Recover published E002 pair identities by joining stable IDs to the allowed source index."""
    tree = Path.home() / "VTC-Research-lt-e002"
    rel = Path("topics/projects/lightweight-training/experiments/E002-model-guided-routing")
    actual = subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"], text=True).strip()
    base.require(actual == E002_REV, "Wrong pinned E002 commit")
    changed = subprocess.check_output(
        ["git", "-C", str(tree), "status", "--porcelain", "--untracked-files=all", "--", str(rel)],
        text=True)
    base.require(not changed, "E002 inputs differ from pinned commit")
    config = json.loads((tree / rel / "pilot.json").read_bytes())
    seed = config["seed"]
    data = config["data"]
    cats = set(data["discovery_products"])
    pairs_by_id, sources = set(), {}
    pair_format = re.compile(r"[0-9a-f]{64}")
    for path in sorted((tree / rel / "results").rglob("*.csv")):
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            id_cols = [col for col in ("pair_id", "pair") if col in (reader.fieldnames or ())]
            if not id_cols:
                continue
            ids = {row[col] for row in reader for col in id_cols
                   if row.get(col) and pair_format.fullmatch(row[col])}
        if ids:
            pairs_by_id.update(ids)
            sources[str(path.relative_to(tree / rel))] = {"sha256": digest(path), "pairs": len(ids)}

    def historical_rank(domain, group):
        return sha256(f"{seed}/{domain}/{group}".encode()).digest()

    # The E002 support selection and one-fifth reserve are determined from training-role metadata.
    # Never open images or labels from an E002 reserve to reconstruct the historical exposures.
    candidates, ref_groups, eligible, by_product = defaultdict(lambda: defaultdict(list)), set(), set(), defaultdict(list)
    for group, views in groups.items():
        first = views["C1"]
        if first["role"] == "train" and first["category"] in cats:
            by_product[first["category"]].append(group)
    for category, group_ids in sorted(by_product.items()):
        normal = [g for g in group_ids if groups[g]["C1"]["object_defect_code"] == "OK"]
        abnormal = set(group_ids) - set(normal)
        supportable = (g for g in normal if all(row["visibility"] == "normal" for row in groups[g].values()))
        refs = sorted(supportable, key=lambda group: historical_rank("e002-support", group))[:2]
        base.require(len(refs) == 2, f"Missing historical supports for {category}")
        ref_groups.update(refs)
        for group_set, state in ((set(normal) - set(refs), "normal"), (abnormal, "visible")):
            ranked = sorted(group_set, key=lambda group: historical_rank("e002-reserve", group))
            for group in ranked[len(group_set) // data["same_product_reserve_divisor"]:]:
                for row in groups[group].values():
                    if row["visibility"] == state:
                        key = (category, row["camera"])
                        candidates[key][state].append((row["view_id"], group))
                        eligible.add(group)
    observed = defaultdict(set)
    recovered = []
    targets = {bytes.fromhex(pair) for pair in pairs_by_id}
    prefix = f'{seed}/e002-pair/["'.encode()
    for (category, camera), states in sorted(candidates.items()):
        checkpoint(root)
        normal = [(vid, group, f'{vid}"]'.encode()) for vid, group in states["normal"]]
        for vid, group in states["visible"]:
            body = prefix + f'{vid}","'.encode()
            for normal_view, normal_group, suffix in normal:
                pair_id = sha256(body + suffix).digest()
                if pair_id in targets:
                    observed[group].add(pair_id.hex())
                    observed[normal_group].add(pair_id.hex())
                    recovered.append(dict(pair_id=pair_id.hex(), category=category, camera=camera,
                                          visible_group=group, visible_view=vid,
                                          normal_group=normal_group, normal_view=normal_view))
    recovered.sort(key=lambda row: row["pair_id"])
    recovered_ids = {row["pair_id"] for row in recovered}
    base.require(len(recovered_ids) == len(recovered), "E002 evidence pairing is ambiguous")
    base.require(len(recovered_ids) >= 1000, "Too few historical pair IDs linked")
    save(source_dir / "e002-recovered-pairs.jsonl", extension.wire(recovered))

    def hits(ids):
        return {group: sorted(observed[group]) for group in sorted(ids & observed.keys())}

    intersections = {}
    for name, rows in panels.items():
        queries = {row["group_id"] for row in rows}
        support_ids = {group for row in rows for group in row["support_group_ids"]}
        intersections[name] = dict(
            observed_query_groups=hits(queries), observed_support_groups=hits(support_ids),
            e002_reference_vs_query=sorted(queries & ref_groups),
            e002_reference_vs_support=sorted(support_ids & ref_groups),
            discovery_candidate_pool_query_count=len(queries & eligible),
            discovery_candidate_pool_support_count=len(support_ids & eligible),
        )
    summary = tree / rel / "results/increment/populations.csv"
    with summary.open(newline="") as stream:
        historical_count = sum(int(row["pairs"]) for row in csv.DictReader(stream))
    return dict(revision=E002_REV, population_table_sha256=digest(summary),
                historical_reported_pairs=historical_count, published_pair_ids=len(pairs_by_id),
                resolved_pair_ids=len(recovered), unresolved_published_ids=sorted(pairs_by_id - recovered_ids),
                query_and_support_intersections=intersections, pair_sources=sources,
                scope="Compact evidence coverage is partial. The corpus-level upper bound uses the allowed "
                      "training-role discovery candidate pool. Observed query hits are verified lower bounds.")


def pilot_prefixes(root, source_dir):
    """Materialize the fixed pilot and training prefix before waiting for the full A2 replay."""
    dev_path = source_dir / "dev1.jsonl"
    base.verify(dev_path, data_extra.PARENT["dev1"])
    warm_path = source_dir / "warm.jsonl"
    base.verify(warm_path, data_extra.PARENT["warm"])
    warm = read_rows(warm_path)[:64]
    train = [warm[index] for index in extension.stratified_order(warm)]
    for name, rows in {"pilot48": pilot_rows(read_rows(dev_path)), "train64": train}.items():
        checkpoint(root)
        main, routes = main_and_router(rows)
        for suffix, contents in (("", rows), ("-main", main), ("-router", routes)):
            file = root / "manifests" / (name + suffix + ".jsonl")
            save(file, extension.wire(contents))
            print(file.name, len(rows), digest(file), flush=True)
        for suffix, shot in (("", 2), ("-main", 1)):
            path = root / "manifests" / (name + suffix + ".jsonl")
            loaded, qs, _ = score_io.load_manifest(path, score_io.FIELDS, [], shot=shot)
            base.require(len(loaded) == len(rows) and len(qs) == 4 * len(rows), name)


def freeze_bank(manifests, complete, pilot, bank):
    """Lock support requests at two and four shots, keeping A and B as the ordered prefix."""
    candidates = defaultdict(list)
    for group, views in bank.items():
        candidates[views["C1"]["category"]].append(group)
    allocations = {seed: {cat: sorted(groups, key=lambda g: reference.rank(seed, cat, g))
                          for cat, groups in candidates.items()} for seed in (42, 2027)}
    pending, report, evidence = {}, {}, {}
    for panel, rows in {"dev1": complete["dev1"], "dev2": complete["dev2"], "pilot48": pilot}.items():
        disjoint, a_changed = 0, 0
        for seed in (42, 2027):
            alternate = []
            extended = []
            for row in rows:
                selected = allocations[seed][row["category"]][:4]
                base.require(len(selected) >= 2, "Missing independent reference workpieces")
                slots = reference.slots(row, selected[:2], bank)
                shot2 = row | slots
                if seed == 42:
                    base.require(shot2 == row, "Frozen two-shot prefix differs")
                else:
                    disjoint += set(selected[:2]).isdisjoint(row["support_group_ids"])
                    a_changed += selected[0] != row["support_group_ids"][0]
                    shot2.update(seed=seed, version="lt-reference-v1", question_seed=42,
                                 support_order="ranked", control=f"{panel}_ref2027")
                alternate.append(shot2)
                if len(selected) != 4:
                    continue
                extended.append((shot2, selected))
            main, route2 = main_and_router(alternate)
            base.require(all(route["llm_support_ids"] == row["support_view_ids"] for row, route in
                             zip(main, route2, strict=True)), "Bank changed the LLM A association")
            route4 = []
            for row, selected in extended:
                views = [bank[g][row["camera"]] for g in selected]
                by_view = {view["view_id"] for view in views}
                base.require(len(by_view) == len({v["source_sha256"] for v in views}) ==
                             len({v["rgb_sha256"] for v in views}) == 4, "Repeated four-shot support")
                base.require([v["view_id"] for v in views[:2]] == row["support_view_ids"], "A/B prefix drift")
                route4.append(dict(
                    group_id=row["group_id"], view_id=row["view_id"], category=row["category"],
                    camera=row["camera"], seed=row["seed"], llm_support_ids=row["support_view_ids"][:1],
                    router_support_ids=[v["view_id"] for v in views], router_support_group_ids=selected,
                    router_support_uris=[base.uri(v) for v in views],
                    router_support_sha256s=[v["source_sha256"] for v in views]))
            stem = f"{panel}-seed{seed}"
            pending.update({f"{stem}-main": main, f"{stem}-router": route2, f"{stem}-4shot-router": route4})
            evidence[stem] = dict(queries=len(rows), four_shot=len(route4),
                                  excluded_categories=sorted({r["category"] for r in rows
                                                              if len(candidates[r["category"]]) < 4}))
        report[panel] = dict(disjoint=disjoint, changed_first=a_changed, total=len(rows))
    for label, rows in pending.items():
        path = manifests / f"{label}.jsonl"
        save(path, extension.wire(rows))
        if label.endswith("-main"):
            loaded, questions, _ = score_io.load_manifest(path, score_io.FIELDS, [], shot=1)
            base.require(len(loaded) == len(rows) and len(questions) == 4 * len(rows), label)
        prefix = label.rsplit("-", 1)[0].removesuffix("-4shot")
        evidence[prefix].setdefault("files", {})[path.name] = {"sha256": digest(path), "rows": len(rows)}
    return report, evidence


def mask_rows(rows, groups, expected_role):
    masks = []
    for row in rows:
        if row["visibility"] != "visible":
            continue
        v = groups[row["group_id"]][row["camera"]]
        base.require(v["role"] == expected_role and v["visibility"] == "visible" and
                     v["view_id"] == row["view_id"] and v["mask_sha256"] == row["mask_sha256"] and
                     v["mask_pixels"] == row["mask_pixels"] and v["mask_member"], "Locked mask differs")
        mask = dict(group_id=v["group_id"], view_id=v["view_id"], mask_uri=base.uri(v, "mask"),
                    mask_sha256=v["mask_sha256"], mask_pixels=v["mask_pixels"])
        if expected_role == "train":
            mask.update(role="train", visibility="visible")
        masks.append(mask)
    return masks


def freeze_masks(manifests, rows, groups):
    """Give R3 only the lock-verified masks of the labeled visible training rows."""
    masks = mask_rows(rows, groups, "train")
    base.require(len(masks) == 1536, "Training mask panel is incomplete")
    save(manifests / "a2_stratified_3072-masks.jsonl", extension.wire(masks))


def mask_panels(root, source_dir):
    manifests = root / "manifests"
    groups, _, _, _, _ = catalog_inputs()
    panels = {"train64": ("train", 32), "dev1": ("design", 96), "dev2": ("design", 96)}
    mask_files = {}
    for name, (role, expected) in panels.items():
        checkpoint(root)
        path = manifests / (name + ".jsonl")
        if role == "design":
            base.verify(path, data_extra.PARENT[name])
        rows = mask_rows(read_rows(path), groups, role)
        base.require(len(rows) == expected, "Incomplete mask panel")
        target = manifests / (name + "-masks.jsonl")
        save(target, extension.wire(rows))
        mask_files[target.name] = dict(rows=len(rows), sha256=digest(target),
                                       purpose="R3 supervision" if role == "train" else "post-hoc diagnostics only")
    full = read_rows(manifests / "a2_stratified_3072-masks.jsonl")
    train64 = read_rows(manifests / "train64-masks.jsonl")
    base.require(full[:32] == train64, "Training prefix mask order changed")
    sample = training_mask_grid(full[0])
    base.require(0 < int(sample.sum()) < 256, "Mask preflight did not produce positive and negative cells")
    freeze = manifests / "a2_stratified_3072-masks.jsonl"
    mask_files[freeze.name] = dict(rows=len(full), sha256=digest(freeze), purpose="R3 supervision")
    save_json(source_dir / "mask-lock.json", dict(files=mask_files, first_training_grid_positive=int(sample.sum())))
    print(mask_files, flush=True)


def training_mask_grid(record):
    """Read a locked visible training mask and return a boolean 16×16 foreground grid."""
    import numpy as np
    from PIL import Image

    base.require(record["role"] == "train" and record["visibility"] == "visible" and
                 record["mask_uri"].endswith("#" + record["mask_sha256"]), "Invalid training mask")
    with Image.open(BytesIO(read_member(record["mask_uri"]))) as image:
        base.require(image.format == "PNG" and image.size == (1024, 1024) and
                     image.mode in ("1", "L"), "Invalid training mask format")
        foreground = np.asarray(image) > 0
    base.require(int(foreground.sum()) == record["mask_pixels"] > 0, "Training mask foreground mismatch")
    return foreground.reshape(16, 64, 16, 64).any(axis=(1, 3))


def freeze(root, source_dir):
    manifests = root / "manifests"
    complete = {}
    for name in ("dev1", "dev2"):
        path = source_dir / (name + ".jsonl")
        base.verify(path, data_extra.PARENT[name])
        complete[name] = read_rows(path)
    a2_path = manifests / "a2_stratified_3072.jsonl"
    base.verify(a2_path, A2_LOCK)
    complete["a2_stratified_3072"] = read_rows(a2_path)
    groups, _, allocated, _, bank = catalog_inputs()
    checkpoint(root)
    row_sets = {name: {row["group_id"] for row in rows} for name, rows in complete.items()}
    all_supports = {group for rows in complete.values() for row in rows for group in row["support_group_ids"]}
    base.require(sum(map(len, row_sets.values())) == len(set.union(*row_sets.values())) and
                 all(ids.isdisjoint(all_supports) for ids in row_sets.values()),
                 "Train/development/support workpiece intersection")
    for name, rows in complete.items():
        check_panel(name, rows, groups, allocated)
    base.require(all(Counter(row["visibility"] for row in complete[name]) ==
                     {"visible": 96, "normal": 48, "invisible": 48} for name in ("dev1", "dev2")),
                 "Unexpected parent development strata")
    pilot = pilot_rows(complete["dev1"])
    train = complete["a2_stratified_3072"][:64]
    base.require(Counter(row["visibility"] for row in train) == dict(visible=32, normal=16, invisible=16),
                 "Unexpected historical training prefix strata")
    second_report, bank_report = freeze_bank(manifests, complete, pilot, bank)
    freeze_masks(manifests, complete["a2_stratified_3072"], groups)

    files, evidence = {}, {}
    datasets = complete | {"pilot48": pilot, "train64": train}
    for name, rows in datasets.items():
        checkpoint(root)
        main, routes = main_and_router(rows)
        if name in ("dev1", "dev2", "pilot48", "train64"):
            save(manifests / (name + ".jsonl"), extension.wire(rows))
        for suffix, collection in (("-main", main), ("-router", routes)):
            save(manifests / (name + suffix + ".jsonl"), extension.wire(collection))
        for suffix, shot in (("", 2), ("-main", 1)):
            path = manifests / (name + suffix + ".jsonl")
            manifest_rows, questions, _ = score_io.load_manifest(path, score_io.FIELDS, [], shot=shot)
            base.require(len(manifest_rows) == len(rows) and len(questions) == 4 * len(rows), name)
            for old, loaded in zip(rows, manifest_rows, strict=True):
                base.require(old["view_id"] == loaded["view_id"] and old["questions"] == loaded["questions"],
                             "Question or row order changed")
        evidence[name] = [dict(group_id=r["group_id"], view_id=r["view_id"], visibility=r["visibility"],
                               sha256_rank=base.key(r["group_id"]),
                               questions={k: q["question_id"] for k, q in r["questions"].items()})
                          for r in rows]
        for suffix in ("", "-main", "-router"):
            path = manifests / (name + suffix + ".jsonl")
            files[path.name] = {"sha256": digest(path), "rows": len(rows), "bytes": path.stat().st_size}
    save_json(source_dir / "locked-ids.json", evidence)
    save_json(source_dir / "manifest-lock.json", dict(
        revision=base.REV, E001=E001_REV, source_catalog=extension.CATALOG, seed=42,
        supports_recheck_seed=2027, dev1_selection_order=list(VISIBILITY),
        dev1_within_stratum_order="SHA256(42/group_id) ascending",
        training_selection="first 64 rows in frozen A2 stratified order",
        second_seed=second_report, four_shot=bank_report, files=files,
    ))
    print("Locked E001-format pilot and training manifests plus separate LLM and Router associations", flush=True)
    checkpoint(root)
    save_json(source_dir / "e002-exposure.json", exposure(groups, datasets, source_dir, root))


def near(root, source_dir):
    """Check file and decoded RGB identity and same-product cross-workpiece near duplicates."""
    import numpy as np
    from PIL import Image

    panels = extension.existing(source_dir)
    rows = read_rows(root / "manifests" / "a2_stratified_3072.jsonl")
    warm_ids = {r["group_id"] for r in panels["warm"]}
    additions = [row for row in rows if row["group_id"] not in warm_ids]
    items = extension.image_index(panels, additions)
    cats = {item["category"] for item in items.values()}
    bank = reference.bank_groups(cats)
    for cat in cats:
        checkpoint(root)
        reference_views = {v["view_id"]: v for views in bank.values() for v in views.values()
                           if v["category"] == cat}
        for name in ("dev1", "dev2"):
            all_refs = [
                row for seed in (42, 2027)
                for row in read_rows(root / "manifests" / f"{name}-seed{seed}-4shot-router.jsonl")
            ]
            for row in all_refs:
                for group, view_id, uri, digest_value in zip(
                        row["router_support_group_ids"], row["router_support_ids"],
                        row["router_support_uris"], row["router_support_sha256s"], strict=True):
                    if view_id not in reference_views:
                        continue
                    v = reference_views[view_id]
                    entry = dict(panel="bank", category=cat, group=group, uri=uri,
                                 sha=digest_value, rgb=v["rgb_sha256"])
                    base.require(v["group_id"] == group and v["source_sha256"] == digest_value, view_id)
                    if view_id in items:
                        base.require(items[view_id] | {"rgb": v["rgb_sha256"]} == entry, view_id)
                    items[view_id] = entry
    checked, matches, groups, file_ids, pixel_ids = 0, [], {}, {}, {}
    minima = {}
    for cat in sorted(cats):
        checkpoint(root)
        ids = sorted(view for view, item in items.items() if item["category"] == cat)
        images, workpieces = [], []
        for view in ids:
            item = items[view]
            image = load_image(item["uri"])
            rgb = sha256(b"1024x1024\n" + image.tobytes()).hexdigest()
            base.require(item["rgb"] in (None, rgb) and
                         file_ids.setdefault(item["sha"], view) == view and
                         pixel_ids.setdefault(rgb, view) == view and
                         groups.setdefault(item["group"], item["panel"]) == item["panel"],
                         f"Image or group isolation failure: {view}")
            images.append(np.asarray(image.convert("L").resize((96, 96), Image.Resampling.BOX)))
            workpieces.append(item["group"])
        x = np.stack(images).reshape(len(ids), -1).astype(np.float64)
        gram = x @ x.T
        norm = np.diag(gram)
        rmse = np.sqrt((norm[:, None] + norm[None] - 2 * gram) / (96 * 96))
        workpieces = np.asarray(workpieces)
        mask = np.triu(workpieces[:, None] != workpieces[None, :], 1)
        minima[cat] = float(rmse[mask].min())
        checked += int(mask.sum())
        for i, j in zip(*np.where(mask & (rmse <= 3)), strict=True):
            matches.append(dict(left=ids[i], right=ids[j], rmse=float(rmse[i, j]),
                                panels=[items[ids[i]]["panel"], items[ids[j]]["panel"]]))
        print(f"Near-duplicate screen: {cat}, {len(ids)} views, minimum {minima[cat]:.3f}/255", flush=True)
    save_json(source_dir / "near-screen.json", dict(
        images=len(items), checked_pairs=checked, minima=minima, rmse_le_3=matches,
        method="Pillow BOX grayscale 96x96", image_count_by_role=Counter(v["panel"] for v in items.values()),
        unique_source_sha256=len(file_ids), unique_sized_rgb_sha256=len(pixel_ids),
    ))
    suspect_ids = {item[k] for item in matches for k in ("left", "right")}
    save_json(source_dir / "near-suspect-uris.json", {vid: items[vid]["uri"] for vid in sorted(suspect_ids)})
    checkpoint(root)
    interpreter = Path.home() / "vtc-envs/block-local-official/bifocal/bin/python"
    subprocess.run([str(interpreter), "-B", "-u", "-m", "panels", "review"], check=True)


def review(root, source_dir):
    import cv2
    import numpy as np
    from lt.data import read_member

    cv2.setNumThreads(1)
    screen = json.loads((source_dir / "near-screen.json").read_bytes())
    images = json.loads((source_dir / "near-suspect-uris.json").read_bytes())
    thumbs = {}
    for view_id, uri in images.items():
        checkpoint(root)
        bgr = cv2.imdecode(np.frombuffer(read_member(uri), np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        image = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
        spectrum = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))
        ac = spectrum[:8, :8].ravel()[1:]
        thumbs[view_id] = image, ac > np.median(ac)
    results = []
    for pair in screen["rmse_le_3"]:
        a, a_hash = thumbs[pair["left"]]
        b, b_hash = thumbs[pair["right"]]
        results.append(pair | dict(cv_rmse=float(np.linalg.norm(a - b) / 96),
                                   hamming=int((a_hash != b_hash).sum())))
    passed = all(row["cv_rmse"] > 1.5 and row["rmse"] > 1.5 for row in results)
    save_json(source_dir / "near-review.json", dict(opencv=cv2.__version__, python=sys.version,
              result="passed" if passed else "failed", threshold=1.5,
              screen_sha256=digest(source_dir / "near-screen.json"), comparisons=results))
    base.require(passed, "Potential near duplicate at or below 1.5/255")
    print("OpenCV recheck passed", len(results), flush=True)


def replay_parent_product(job):
    from e002 import deep_data, split

    index, name, views, pilot = job
    initial = split.plan_category(views, pilot["data"], pilot["seed"])
    existing = initial["pairs"]
    additions, _ = deep_data.extend_category(name, index, views, initial, existing, pilot, frozenset())
    return name, initial, existing + additions


def replay_expansion_product(job):
    from e002 import inc_expand

    category, views, frozen, already, pilot, batches = job
    references = defaultdict(dict)
    for row in views:
        for slot, spec in frozen["support"].items():
            if spec["group_id"] == row["group_id"]:
                references[row["camera"]][slot] = row["view_id"]
    eligible = inc_expand.available(views, frozen, already, pilot)
    return category, inc_expand.choose(eligible, references, batches, pilot["seed"])


def replay_covered_expansions(experiment, root, products, by_category, frozen, prior, pilot, published):
    """Recompute deterministic per-product selections outside the archived rejected categories."""
    from concurrent.futures import ProcessPoolExecutor
    from e002.inc_days import _windows

    increment = experiment / "results/increment"
    release = json.loads((increment / "manifest.json").read_bytes())
    published_pool = {"Y": defaultdict(set), "W": defaultdict(set)}
    evidence_sources = {}
    for stem, description in release["outputs"].items():
        source = description.get("source")
        if not isinstance(source, str) or source.partition("/")[0] not in published_pool:
            continue
        pool = source.partition("/")[0]
        path = increment / (stem + ".csv")
        if not path.is_file():
            continue
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if "pair_id" not in reader.fieldnames:
                continue
            base.require(digest(path) == description["sha256"], f"E002 release evidence changed: {path}")
            for row in reader:
                pair_id = row["pair_id"]
                if pair_id in published:
                    category = published[pair_id]["category"]
                    published_pool[pool][category].add(pair_id)
            evidence_sources[path.name] = description["sha256"]
    evidence = increment / "days-coverage.csv"
    base.require(digest(evidence) == release["outputs"]["days-coverage"]["sha256"], "Time-coverage evidence changed")
    with evidence.open(newline="") as stream:
        time_rows = {(row["pool"], row["product"], row["camera"]): row for row in csv.DictReader(stream)}

    results, checks, skipped = [], {}, {}
    documented_retries = {
        "Y": ({ "bottle_cap", "terminalblock" }, 4),
        "W": ({ "bottle_cap", "button_battery", "end_cap", "terminalblock" }, 6),
    }
    already = {r[s]["group_id"] for r in prior for s in ("visible", "normal")}
    y_blocked = set()
    for pool, (excluded, blocks) in documented_retries.items():
        checkpoint(root)
        expected = set(products) - excluded - y_blocked
        jobs = [(category, by_category[category], frozen[category], already, pilot, [10] * blocks)
                for category in products if category in expected]
        skipped[pool] = set(products) - expected
        checks[pool] = {}
        with ProcessPoolExecutor(max_workers=4) as workers:
            for category, pairs in workers.map(replay_expansion_product, jobs):
                checkpoint(root)
                candidates = {pair["pair_id"] for pair in pairs}
                by_camera = defaultdict(list)
                for pair in pairs:
                    by_camera[pair["camera"]].append(dict(view_v=pair["visible"]["view_id"],
                                                         view_n=pair["normal"]["view_id"]))
                mismatch = []
                for camera in base.CAMERAS:
                    _, _, actual = _windows({}, by_camera[camera])
                    historical = time_rows[pool, category, camera]
                    mismatch.extend([camera, field] for field, value in actual.items()
                                    if historical[field] != ("" if value is None else str(value)))
                published_ids = published_pool[pool][category]
                valid = (len(candidates) == blocks * 10 and bool(published_ids) and
                         published_ids <= candidates and not mismatch)
                checks[pool][category] = dict(pairs=len(candidates), compact_pair_ids=len(published_ids),
                                             missing_published_pair_ids=sorted(published_ids - candidates),
                                             time_coverage_mismatch=mismatch, accepted=valid)
                if not valid:
                    skipped[pool].add(category)
                    continue
                print(pool, category, len(candidates), len(published_ids), "metadata verified", flush=True)
                results.extend(pairs)
                already.update(r[s]["group_id"] for r in pairs for s in ("visible", "normal"))
        if pool == "Y":
            y_blocked = skipped[pool]
    return results, dict(product_checks=checks, unresolved_categories={p: sorted(v) for p, v in skipped.items()},
                         time_coverage_sha256=digest(evidence), compact_evidence=evidence_sources,
                         retry_source_sha256=digest(experiment / "INCREMENT.md"),
                         retry_source_lines={"Y": [409, 420, 428, 438], "W": [637, 642, 647]})


def historical_replay(root, source_dir, expanded=False):
    """Try the E002 metadata-only proposal when a frozen final batch hash can certify it."""
    e002 = Path.home() / "VTC-Research-lt-e002"
    relative = Path("topics/projects/lightweight-training/experiments/E002-model-guided-routing")
    actual = subprocess.check_output(["git", "-C", str(e002), "rev-parse", "HEAD"], text=True).strip()
    base.require(actual == E002_REV, "Wrong pinned E002 revision")
    dirty = subprocess.check_output(
        ["git", "-C", str(e002), "status", "--porcelain", "--untracked-files=all", "--", str(relative)],
        text=True)
    base.require(not dirty, "E002 history differs from pinned commit")
    experiment = e002 / relative
    sys.path.insert(0, str(experiment))
    from e002 import inc_expand
    from e002.config import load_pilot

    pilot = load_pilot()
    products = pilot["data"]["discovery_products"]
    population = experiment / "results/increment/populations.csv"
    with population.open(newline="") as stream:
        expected = {(row["pool"], row["batch"]): row for row in csv.DictReader(stream)}
    groups, _, _, _, _ = catalog_inputs()
    seen = set(json.loads((base.DATA / "splits.json").read_bytes())["train"])
    by_category = defaultdict(list)
    for views in groups.values():
        first = views["C1"]
        if first["role"] != "train" or first["category"] not in products:
            continue
        by_category[first["category"]].extend(
            view | {"s0_exposed": view["view_id"] in seen} for view in views.values())

    def proposal_check(pool, batch, rows):
        order = "\n".join(r["pair_id"] for r in rows).encode()
        digest_value = sha256(order).hexdigest()
        evidence = expected[pool, batch]
        matches = digest_value == evidence["ordered_ids"] and len(rows) == int(evidence["pairs"])
        print(pool, batch, len(rows), digest_value, "verified" if matches else "different", flush=True)
        return dict(pool=pool, batch=batch, count=len(rows), candidate_order_sha256=digest_value,
                    expected_order_sha256=evidence["ordered_ids"], verified=matches)

    by_product, frozen, attempts, verified = {}, {}, [], []
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(i, name, by_category[name], pilot) for i, name in enumerate(products)]
    with ProcessPoolExecutor(max_workers=4) as workers:
        for name, initial, pairs in workers.map(replay_parent_product, jobs):
            checkpoint(root)
            by_product[name] = pairs
            frozen[name] = initial
    proposed = [pair for name in products for pair in by_product[name]]
    attempts.append(proposal_check("P", "parent", proposed))
    if attempts[-1]["verified"]:
        verified.extend(proposed)
        already = {pair[side]["group_id"] for pair in proposed for side in ("visible", "normal")}
        expansions = []
        for category in products:
            checkpoint(root)
            views = by_category[category]
            references = defaultdict(dict)
            for row in views:
                for slot, spec in frozen[category]["support"].items():
                    if spec["group_id"] == row["group_id"]:
                        references[row["camera"]][slot] = row["view_id"]
            eligible = inc_expand.available(views, frozen[category], already, pilot)
            expansions.extend(inc_expand.choose(eligible, references, [10, 10], pilot["seed"]))
        for batch in ("expand_1", "expand_2"):
            proposed = [pair for pair in expansions if pair["batch"] == batch]
            attempts.append(proposal_check("X", batch, proposed))
            if attempts[-1]["verified"]:
                verified.extend(proposed)

    previously_recovered = read_rows(source_dir / "e002-recovered-pairs.jsonl")
    recovered = {r["pair_id"]: r for r in previously_recovered}
    coverage = {}
    partial = []
    if expanded and len(verified) == 540:
        partial, coverage = replay_covered_expansions(experiment, root, products, by_category, frozen,
                                                      verified, pilot, recovered)
    for pair in verified + partial:
        v, n = pair["visible"], pair["normal"]
        record = dict(pair_id=pair["pair_id"], category=pair["product"], camera=pair["camera"],
                      visible_group=v["group_id"], visible_view=v["view_id"],
                      normal_group=n["group_id"], normal_view=n["view_id"])
        base.require(recovered.setdefault(record["pair_id"], record) == record, "Historical ID join disagrees")
    tag = "expanded-replay" if expanded else "replay"
    save(source_dir / f"e002-recovered-pairs-plus-{tag}.jsonl",
         extension.wire([recovered[pair_id] for pair_id in sorted(recovered)]))
    refs_by_view = defaultdict(set)
    for record in recovered.values():
        for side in ("visible", "normal"):
            refs_by_view[record[side + "_group"]].add(record["pair_id"])
    original = json.loads((source_dir / "e002-exposure.json").read_bytes())
    report = {}
    for name, old in original["query_and_support_intersections"].items():
        rows = read_rows(root / "manifests" / (name + ".jsonl"))
        queries = {row["group_id"] for row in rows}
        supports = {g for row in rows for g in row["support_group_ids"]}
        missing = original["historical_reported_pairs"] - len(recovered)
        result = {}
        for kind, group_ids in (("query", queries), ("support", supports)):
            hits = sorted(group_ids & refs_by_view.keys())
            upper = min(old[f"discovery_candidate_pool_{kind}_count"], len(hits) + missing * 2)
            result[kind] = dict(lower=len(hits), upper=upper, verified_ids=hits)
        report[name] = result
    save_json(source_dir / f"e002-{tag}.json", dict(
        original_pair_ids=len(previously_recovered), verified_replay_pairs=len(verified),
        total_resolved=len(recovered), historical_pairs=original["historical_reported_pairs"],
        partial_category_replay_pairs=len(partial), partial_category_evidence=coverage,
        source_revision=E002_REV, batch_order_source_sha256=digest(population), trial=attempts,
        intersections=report, unresolved_basis={
            "P": "Frozen order only if the metadata proposal matches the published ordered ID digest.",
            "X": "Requires the authenticated P order and historical exclusions. Published digest decides.",
            "Y": "Accepted proposal needs prior P/X and four linked quarantines from missing qc.json files.",
            "W": "Accepted proposal needs P/X/Y, earlier failed-lock group exclusions and three missing QC files.",
        }))
    print("Recovered", len(recovered), "of", original["historical_reported_pairs"], "historical pair IDs", flush=True)


def history_bounds(root, source_dir):
    """Bound unresolved exposure by remaining pair slots per product and object kind."""
    path = source_dir / "e002-expanded-replay.json"
    report = json.loads(path.read_bytes())
    recovered = read_rows(source_dir / "e002-recovered-pairs-plus-expanded-replay.jsonl")
    categories = Counter(row["category"] for row in recovered)
    observed = {r[side + "_group"] for r in recovered for side in ("normal", "visible")}
    base.require(len(observed) == 2 * len(recovered), "E002 query workpieces reused historically")
    base.require(len(categories) == 18 and len(recovered) == report["total_resolved"],
                 "Incomplete E002 roles")
    base.require(report["historical_pairs"] % len(categories) == 0, "Historical product balance differs")
    quota = report["historical_pairs"] // len(categories)
    remaining = {cat: quota - count for cat, count in sorted(categories.items())}
    expected_unresolved = set().union(*report["partial_category_evidence"]["unresolved_categories"].values())
    base.require(all(n >= 0 for n in remaining.values()) and
                 {cat for cat, n in remaining.items() if n} <= expected_unresolved and
                 sum(remaining.values()) == report["historical_pairs"] - report["total_resolved"],
                 "E002 residual pair count conflicts with release evidence")
    intersections = {}
    for panel, known in report["intersections"].items():
        rows = read_rows(root / "manifests" / (panel + ".jsonl"))
        queries = {r["group_id"]: (r["category"], r["visibility"] == "normal") for r in rows}
        supports = {group: (r["category"], True) for r in rows for group in r["support_group_ids"]}
        bounds = {}
        for kind, ids in (("query", queries), ("support", supports)):
            lower = len(ids.keys() & observed)
            base.require(lower == known[kind]["lower"], "Historical E002 exposure identity drift")
            untreated = Counter(info for group, info in ids.items() if group not in observed)
            extra = sum(min(left, untreated[cat, normal]) for cat, left in remaining.items()
                        for normal in (True, False))
            bounds[kind] = dict(lower=lower, upper=min(lower + extra, known[kind]["upper"]))
        intersections[panel] = bounds
    save_json(source_dir / "e002-exposure-bounds.json", dict(
        expanded_replay_sha256=digest(path), missing_pairs_by_category=remaining,
        method="A missing same-product E002 pair can contain at most one normal and one abnormal workpiece.",
        intersections=intersections,
    ))
    print(intersections, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "prefixes", "lock", "near", "review", "masks", "history", "history-expanded", "history-bounds"))
    args = parser.parse_args()
    root = Path(os.environ["LT_ROOT"])
    checkpoint(root)
    source_dir = root / "data-prep"
    source_dir.mkdir(exist_ok=True)
    stages = {"build": build, "prefixes": pilot_prefixes, "lock": freeze, "near": near, "review": review,
              "masks": mask_panels, "history": historical_replay, "history-bounds": history_bounds}
    if args.stage == "history-expanded":
        historical_replay(root, source_dir, expanded=True)
    else:
        stages[args.stage](root, source_dir)


if __name__ == "__main__":
    main()
