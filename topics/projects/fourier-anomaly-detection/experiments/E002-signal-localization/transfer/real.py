"""Audit the extracted ordinary Real-IAD 1024 transfer inputs. No role assignment."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import time

import PIL

from fad import audit, audit_sources as src, data


OLD = frozenset(src.REAL_CATEGORIES_ORDERED)
RELEASE = Path(__file__).resolve().parents[1] / "redistribution/real-release.tsv"
SIZE = (1024, 1024)


def _required(condition, message):
    if not condition:
        raise ValueError(message)


def categories(root):
    """Check the expected names against the release metadata, not the ZIP contents."""
    _required(data.file_sha256(RELEASE) == src.REAL_RELEASE_LOCK, "release listing changed")
    listed = {PurePosixPath(name).stem for line in RELEASE.read_text().splitlines()
              for name in [line.split("\t")[2]] if name.startswith("realiad_1024/")}
    _required(len(listed) == 30 and OLD <= listed, "unexpected 1024 release scope")
    for sub, suffix in (("realiad_jsons", ".json"), ("realiad_1024", "")):
        folder = root / sub
        _required(not folder.is_symlink(), f"unexpected link at {folder}")
        _required({p.name for p in folder.iterdir()} == {name+suffix for name in listed},
                  f"unexpected inventory of {folder}")
    return sorted(listed - OLD)


def _raster(path):
    raw = path.read_bytes()
    row = {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}
    try:
        if path.suffix == ".jpg":
            rgb, mode = data.decode_rgb(raw, SIZE, "JPEG")
            row.update(mode=mode, rgb_sha256=sha256(rgb.tobytes()).hexdigest())
        elif path.suffix == ".png":
            mask, mode, histogram = data.decode_mask(raw, SIZE, "real")
            pixels = sum(histogram[1:])
            _required(int(mask.sum()) == pixels, "nonzero count mismatch")
            row.update(mode=mode, pixels=pixels, levels=sum(n > 0 for n in histogram),
                       pixels128=sum(histogram[128:]))
        else:
            raise ValueError("unexpected file type")
    except (OSError, ValueError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _scan_one(root, out, category):
    start = time.monotonic()
    folder = root / "realiad_1024" / category
    index = root / "realiad_jsons" / (category+".json")
    _required(not folder.is_symlink() and not index.is_symlink(), "unexpected source link")
    index_hash = data.file_sha256(index)
    counts = Counter()

    def inventory():
        for path in sorted(folder.rglob("*")):
            _required(not path.is_symlink(), f"source symlink {path}")
            if path.is_dir():
                continue
            _required(path.is_file(), f"unexpected source {path}")
            row = _raster(path)
            counts[path.suffix] += 1
            counts["error"] += int("error" in row)
            yield dict(path=path.relative_to(folder).as_posix(), **row)

    target = out / (category+".jsonl")
    src.jsonl_dump(target, inventory())
    result = dict(category=category, files=dict(counts), index_sha256=index_hash,
                  seconds=time.monotonic()-start, source_sha256=data.file_sha256(target))
    src.json_dump(out / (category+".json"), result)
    return result


def inputs():
    return {p.name: data.file_sha256(p) for p in
            (Path(__file__), Path(data.__file__), Path(src.__file__), Path(audit.__file__), RELEASE)}


def scan(root, out, workers=7):
    """Inventory every raster of all 27 products before using group labels."""
    _required(1 <= workers <= 7, "at most seven workers plus coordinator")
    names = categories(root)
    directory = out / "inventory"
    directory.mkdir()
    receipt = dict(root=str(root), excluded=sorted(OLD), inputs=inputs(), pillow=PIL.__version__,
                   revision_for_metadata=src.REAL_REVISION, zip_verified=False, categories={})
    src.json_dump(directory/"start.json", receipt)
    with ProcessPoolExecutor(workers) as pool:
        tasks = [pool.submit(_scan_one, root, directory, name) for name in names]
        for task in as_completed(tasks):
            item = task.result()
            receipt["categories"][item["category"]] = item
            print(item, flush=True)
    _required(set(receipt["categories"]) == set(names), "missing product")
    src.json_dump(directory/"scan.json", receipt)


def _path(name):
    p = PurePosixPath(name)
    _required(bool(p.name) and p.as_posix() == name and not p.is_absolute()
              and ".." not in p.parts and "\\" not in name, "unsafe source path")
    return p


def _group(category, relative):
    return f"real/{category}/{_path(relative).parent.as_posix()}"


def _product(category, payload, files):
    """Use E001's full annotation contract per object, including capture time."""
    doc = json.loads(payload, object_pairs_hook=src.unique_keys)
    _required(set(doc) == {"meta", "train", "test"}, "unexpected index fields")
    # Validate the shared schema even when an individual object will be excluded.
    src.real_annotations(json.dumps(dict(meta=doc["meta"], train=[], test=[])), category, ".")
    objects = defaultdict(lambda: dict(meta=doc["meta"], train=[], test=[]))
    assigned = defaultdict(list)
    for pool in ("train", "test"):
        for row in doc[pool]:
            group = _group(category, row["image_path"])
            objects[group][pool].append(row)
            for member in (row["image_path"], row["mask_path"]):
                if member is not None:
                    _path(member)
                    assigned[member].append(group)

    problems = []
    invalid = set()

    def reject(group, reason, detail):
        invalid.add(group)
        problems.append(dict(category=category, group=group, reason=reason, detail=detail))

    for path, groups in assigned.items():
        for group in set(groups):
            if len(groups) != 1:
                reject(group, "multiple_assignments", path)
            if path not in files:
                reject(group, "missing_file", path)
    for path, row in files.items():
        if path not in assigned:
            reject(_group(category, path), "unindexed_file", path)
        if "error" in row:
            reject(_group(category, path), "invalid_raster", path+": "+row["error"])

    rows = []
    for group, obj in sorted(objects.items()):
        try:
            annotations, _, n = src.real_annotations(json.dumps(obj), category, ".")
            _required(n == 1, "inconsistent object count")
        except ValueError as exc:
            reject(group, "annotation_conflict", str(exc))
            continue
        if group in invalid:
            continue
        for row in annotations.values():
            image = files[row["image_member"].split("/", 1)[1]]
            mask = files[row["mask_member"].split("/", 1)[1]] if row["label"] else None
            row.update(file_sha256=image["sha256"], rgb_sha256=image["rgb_sha256"],
                       mask_sha256=mask["sha256"] if mask else None, mask_pixels=mask["pixels"] if mask else 0)
            rows.append(row)
    # A rejected object must still quarantine any byte/RGB clone in another group.
    rejected = []
    for path, row in files.items():
        group = _group(category, path)
        if group in invalid and path.endswith(".jpg"):
            rejected.append(dict(id="real/"+category+"/"+path, group=group,
                                  file_sha256=row["sha256"], rgb_sha256=row.get("rgb_sha256"),
                                  label=None, mask_sha256=None, official_pool="quarantined"))
    masks = [v for path, v in files.items() if path.endswith(".png") and "error" not in v]
    totals = dict(category=category, train_rows=len(doc["train"]), test_rows=len(doc["test"]),
                  groups=len(objects), files=len(files), images=sum(p.endswith(".jpg") for p in files),
                  masks=len(masks), multilevel_masks=sum(m["levels"] > 2 for m in masks),
                  empty_masks=sum(not m["pixels"] for m in masks),
                  low_value_masks=sum(m["pixels128"] < m["pixels"] for m in masks),
                  invalid_groups=len(invalid & objects.keys()), unindexed_groups=len(invalid - objects.keys()))
    _required(len(rows) == 5*(len(objects)-totals["invalid_groups"]), "incomplete valid group")
    return rows, rejected, problems, totals, set(objects)


def _eligible(row):
    prefix = "Real-IAD/realiad_1024/"
    positive = bool(row["label"])
    _required(row["camera"] == "C1" and positive == (row["mask_pixels"] > 0), "C1 visibility")
    _required(positive == (row["object_code"] != "OK"), "invalid object label")
    _required(not positive or row["official_pool"] == "test", "train anomaly")
    return dict(path=prefix+row["image_member"], mask=prefix+row["mask_member"] if positive else None,
                sha256=row["file_sha256"], rgb_sha256=row["rgb_sha256"], width=SIZE[0], height=SIZE[1],
                category=row["category"], group=row["group"], split=row["official_pool"],
                positive=positive, pixels=row["mask_pixels"])


def select(rows, rejected):
    """Quarantine duplicates in the union of all categories and all five views."""
    isolated, duplicates = audit.duplicate_groups(rows+rejected)
    groups, issues = audit.eligible_groups(rows, isolated)
    eligible = [_eligible(row) for (row,) in groups]
    for name in ("group", "path", "sha256", "rgb_sha256"):
        _required(len({r[name] for r in eligible}) == len(eligible), "duplicate eligible "+name)
    return eligible, issues, isolated, duplicates


def _read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=src.unique_keys)


def _inventory(root, out):
    directory = out / "inventory"
    receipt = _read(directory/"scan.json")
    names = categories(root)
    _required(receipt["root"] == str(root) and receipt["excluded"] == sorted(OLD)
              and sorted(receipt["categories"]) == names, "scan scope changed")
    hashes = inputs()
    # The original scan can be executed before the separate aggregation functions
    # are appended. Verify both the snapshot hash and its byte-for-byte prefix.
    if hashes["real.py"] != receipt["inputs"]["real.py"]:
        snapshot = out / "scan.source.py"
        hashes["real.py"] = data.file_sha256(snapshot)
        _required(Path(__file__).read_bytes().startswith(snapshot.read_bytes()), "scanner changed")
    _required(hashes == receipt["inputs"] and PIL.__version__ == receipt["pillow"], "inputs changed")
    for category in names:
        meta = receipt["categories"][category]
        path = directory/(category+".jsonl")
        payload = (root/"realiad_jsons"/(category+".json")).read_bytes()
        _required(meta == _read(directory/(category+".json")) and meta["category"] == category
                  and data.file_sha256(path) == meta["source_sha256"]
                  and sha256(payload).hexdigest() == meta["index_sha256"], "inventory changed")
        files = {}
        with path.open() as stream:
            for line in stream:
                row = json.loads(line, object_pairs_hook=src.unique_keys)
                _required(row["path"] not in files, "duplicate source path")
                files[row["path"]] = row
        yield _product(category, payload, files)


def pool(root, out):
    """Reduce a sealed inventory to all eligible C1 groups, without sampling."""
    rows, rejected, issues, support, objects = [], [], [], [], {}
    for valid, bad, errors, counts, groups in _inventory(root, out):
        rows.extend(valid)
        rejected.extend(bad)
        issues.extend(errors)
        support.append(counts)
        objects[counts["category"]] = groups
    eligible, exclusions, isolated, duplicates = select(rows, rejected)
    issues.extend(exclusions)
    reasons = defaultdict(set)
    for issue in issues:
        reasons[issue["group"]].add(issue["reason"])
    excluded = []
    for item in support:
        cat = item["category"]
        groups = objects[cat]
        chosen = [r for r in eligible if r["category"] == cat]
        dropped = groups - {r["group"] for r in chosen}
        for group in sorted(dropped):
            _required(reasons[group], f"unexplained exclusion {group}")
            excluded.append(dict(category=cat, group=group, reasons=sorted(reasons[group])))
        tiny = sum(0 < 400*r["pixels"] < r["width"]*r["height"] for r in chosen)
        positives = sum(r["positive"] for r in chosen)
        item.update(train_normal=sum(r["split"] == "train" for r in chosen),
                    test_normal=sum(r["split"] == "test" and not r["positive"] for r in chosen),
                    test_positive=positives, tiny=tiny, other_positive=positives-tiny,
                    duplicate_groups=len(groups & isolated), excluded=len(dropped),
                    c1_invisible=sum("c1_invisible_other_view_visible" in reasons[g] for g in dropped),
                    all_empty=sum("abnormal_all_views_empty" in reasons[g] for g in dropped))
        _required(item["train_normal"] + item["test_normal"] + positives + len(dropped)
                  == item["groups"], "disjoint group partition")
    _required(len(eligible)+len(excluded) == sum(map(len, objects.values())), "group accounting")
    artifacts = {"inventory/scan.json": data.file_sha256(out/"inventory/scan.json")}
    for filename, content in (("issues.jsonl", issues), ("exclusions.jsonl", excluded),
                              ("duplicates.jsonl", duplicates)):
        src.jsonl_dump(out/filename, content)
        artifacts[filename] = data.file_sha256(out/filename)
    with (out/"support.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(support[0]))
        writer.writeheader()
        writer.writerows(support)
    artifacts["support.csv"] = data.file_sha256(out/"support.csv")
    pending = out/"eligible.pending"
    src.jsonl_dump(pending, eligible)
    artifacts["eligible.jsonl"] = data.file_sha256(pending)
    totals = {k: sum(item[k] for item in support) for k in support[0] if k != "category"}
    result = dict(categories=len(support), excluded_categories=sorted(OLD), totals=totals,
                  eligible=len(eligible), duplicate_sets=len(duplicates), issues=len(issues),
                  by_reason=dict(Counter(r["reason"] for r in issues)), inputs=inputs(),
                  files=artifacts, zip_verified=False)
    _required(not (out/"eligible.jsonl").exists(), "pool already published")
    pending.rename(out/"eligible.jsonl")
    src.json_dump(out/"summary.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("scan", "pool"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    (scan if args.phase == "scan" else pool)(args.root, args.output)
