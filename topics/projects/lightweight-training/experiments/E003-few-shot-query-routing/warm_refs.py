"""Build and verify the train-only reference extension used by the 16 timing warmups."""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import subprocess
import sys

from lt import data_build as base, reference_panels as reference, train_extension as extension
from lt.data import read_member
from lt.locks import ROOT

import panels

MANIFEST = "train64-4shot-warmup.jsonl"
LOCK = "warmup4-lock.json"
LOCK_SHA256 = "58aea39ca31b2e560eb004f5b4e8e42af9e49d349f9324f5da37d7a828c856da"
WARM_COUNT = 16
E002_CONFIG_SHA = "db1b6bc225a025c3a89343d61f93b05134828cd141cde8b958d28147ce5b06d7"
E002_FILES = {
    "e002-recovered-pairs-plus-expanded-replay.jsonl":
        "ad90c66f450a07936eed4f3f2eae4e4d68217f27181b6948ff416f94a53de5d0",
    "e002-exposure-bounds.json":
        "669fa4b510bbe82c02c14a4b691be503ae92cd73ab11401e2be3e9866a313d2d",
}
PANEL_LOCK_SHA = "870fd0a33e89fe70e933d6e49ede7c8809351926bf7bf04985c3d6d8d792c082"


def checkpoint(root):
    panels.checkpoint(root)
    quota = json.loads((root / ".ops-20270101/latest.json").read_bytes())
    if quota["remaining"] <= 1:
        raise SystemExit("Quota remaining is at or below one percent")


def verified(raw, expected, description):
    base.require(sha256(raw).hexdigest() == expected, f"Changed {description}")
    return raw


def apply(rows, locked):
    """Verify the ordered input and return four-reference rows in engine.panel format."""
    base.require(len(rows) == len(locked) == WARM_COUNT, "Expected 16 locked warmup rows")
    output = []
    for row, target in zip(rows, locked, strict=True):
        refs = [tuple(r) for r in target["refs"]]
        base.require(len(row["refs"]) == 2 and len(refs) == 4 and
                     all(len(ref) == 3 for ref in refs) and
                     refs[:2] == row["refs"] and
                     all(len(set(field)) == 4 for field in zip(*refs, strict=True)) and
                     all(uri.endswith("#" + digest) for uri, _, digest in refs),
                     "Warmup A/B or four-reference identity changed")
        extended = row | {"refs": refs}
        base.require(extended == (target | {"refs": refs}), "Warmup row or order changed")
        output.append(extended)
    return output


def extend(rows, *, root=ROOT):
    """Append the locked C/D tuples to engine.panel('train64')[:16]."""
    lock_path = root / "data-prep" / LOCK
    raw_lock = verified(lock_path.read_bytes(), LOCK_SHA256, "four-shot warmup lock")
    lock = json.loads(raw_lock)
    manifest = root / "manifests" / MANIFEST
    raw = verified(manifest.read_bytes(), lock["manifest_sha256"], "four-shot warmup manifest")
    return apply(rows, [json.loads(line) for line in raw.splitlines()])


def historical_exclusions(groups, source_dir):
    prep = {name: verified((source_dir / name).read_bytes(), value, name)
            for name, value in E002_FILES.items()}
    missing = json.loads(prep["e002-exposure-bounds.json"])["missing_pairs_by_category"]
    recovered = {row[k]
                 for line in prep["e002-recovered-pairs-plus-expanded-replay.jsonl"].splitlines()
                 for row in [json.loads(line)]
                 for k in ("normal_group", "visible_group")}
    config_path = (Path.home() / "VTC-Research-lt-e002/topics/projects/lightweight-training"
                   "/experiments/E002-model-guided-routing/pilot.json")
    config = json.loads(verified(config_path.read_bytes(), E002_CONFIG_SHA, "historical E002 config"))
    cats = config["data"]["discovery_products"]
    base.require(set(cats) == set(missing), "Incomplete E002 history")
    divisor = config["data"]["same_product_reserve_divisor"]
    seed = config["seed"]
    normal = defaultdict(list)
    for group, views in groups.items():
        first = views["C1"]
        if first["role"] == "train" and first["category"] in missing and first["object_defect_code"] == "OK":
            normal[first["category"]].append(group)

    def rank(domain, group):
        return sha256(f"{seed}/{domain}/{group}".encode()).digest()

    supports, uncertain = set(), set()
    for category in cats:
        refs = sorted((g for g in normal[category] if all(
            view["visibility"] == "normal" for view in groups[g].values())),
            key=lambda g: rank("e002-support", g))[:2]
        base.require(len(refs) == 2, f"Incomplete historical references in {category}")
        supports.update(refs)
        if missing[category]:
            pool = sorted(set(normal[category]) - set(refs), key=lambda g: rank("e002-reserve", g))
            uncertain.update(pool[len(pool) // divisor:])
    return recovered, supports, uncertain


def is_normal(views):
    return all(
        v["role"] == "train" and v["visibility"] == "normal" and v["visibility_evidence"] and
        v["official_view_code"] == v["object_defect_code"] == "OK" and "filename_code" not in v and
        v["mask_member"] is None and v["mask_sha256"] is None and not v["mask_pixels"]
        for v in views.values()
    )


def comparison_views(panels_by_name, a2, groups, bank, categories):
    warm_ids = {row["group_id"] for row in panels_by_name["warm"]}
    indices = extension.image_index(panels_by_name, [row for row in a2 if row["group_id"] not in warm_ids])
    result = defaultdict(dict)
    for vid, item in indices.items():
        if item["category"] not in categories:
            continue
        by_camera = groups[item["group"]]
        (v,) = (view for view in by_camera.values() if view["view_id"] == vid)
        base.require(base.uri(v) == item["uri"] and v["source_sha256"] == item["sha"] and
                     item["rgb"] in (None, v["rgb_sha256"]), f"Comparison view drift {vid}")
        result[item["category"]][vid] = v
    for category in categories:
        candidates = [g for g, views in bank.items() if views["C1"]["category"] == category]
        cameras = {r["camera"] for name in extension.DEV for r in panels_by_name[name]
                   if r["category"] == category}
        for seed in (42, 2027):
            for group in sorted(candidates, key=lambda g: reference.rank(seed, category, g))[:4]:
                for camera in cameras:
                    view = bank[group][camera]
                    result[category][view["view_id"]] = view
    return result


def thumbnail(view, external_rgb):
    import numpy as np
    from PIL import Image

    with Image.open(BytesIO(read_member(base.uri(view)))) as image:
        base.require(image.format == "JPEG" and image.size == (1024, 1024), "Invalid source image")
        rgb = image.convert("RGB")
    raw = rgb.tobytes()
    base.require(sha256(b"1024x1024\n" + raw).hexdigest() == view["rgb_sha256"] and
                 sha256(raw).hexdigest() not in external_rgb, f"RGB identity conflict {view['view_id']}")
    return np.asarray(rgb.convert("L").resize((96, 96), Image.Resampling.BOX)).ravel()


def refine(left, right):
    """Replay the standard OpenCV 96×96 area refinement in the existing CPU environment."""
    interpreter = Path.home() / "vtc-envs/block-local-official/bifocal/bin/python"
    script = """
import json, sys
import cv2
import numpy as np
from lt.data import read_member

cv2.setNumThreads(1)

def thumb(uri):
    raw = read_member(uri)
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)

left, right = map(thumb, json.load(sys.stdin))
print(json.dumps(dict(cv_rmse=float(np.linalg.norm(left - right) / 96), opencv=cv2.__version__)))
"""
    return json.loads(subprocess.check_output(
        [str(interpreter), "-B", "-c", script], input=json.dumps([base.uri(left), base.uri(right)]), text=True))


def select(root, category, candidates, groups, comparison, external_rgb):
    import numpy as np

    baseline = [comparison[vid] for vid in sorted(comparison)]
    thumbs = []
    for i, view in enumerate(baseline):
        if i % 32 == 0:
            checkpoint(root)
        thumbs.append(thumbnail(view, external_rgb))
    matrix = np.stack(thumbs).astype(np.float64)
    selected, evidence = [], []
    for group in candidates:
        checkpoint(root)
        views = [groups[group][cam] for cam in base.CAMERAS]
        base.require(all(len({v[key] for v in views}) == len(views)
                         for key in ("view_id", "source_sha256", "rgb_sha256")),
                     f"Repeated candidate view {group}")
        proposed = np.stack([thumbnail(v, external_rgb) for v in views]).astype(np.float64)
        d2 = (np.einsum("ij,ij->i", proposed, proposed)[:, None] +
              np.einsum("ij,ij->i", matrix, matrix)[None, :] - 2 * (proposed @ matrix.T))
        rmse = np.sqrt(d2) / 96
        suspects = [
            dict(left=views[i]["view_id"], right=baseline[j]["view_id"], rmse=float(rmse[i, j]),
                 **refine(views[i], baseline[j]))
            for i, j in zip(*np.where(rmse <= 3), strict=True)
        ]
        admitted = all(min(item["rmse"], item["cv_rmse"]) > 1.5 for item in suspects)
        evidence.append(dict(group_id=group, rank=reference.rank(42, category, group), admitted=admitted,
                             pairs=rmse.size, minimum_rmse=float(rmse.min()), review=suspects))
        if admitted:
            selected.append(group)
            baseline.extend(views)
            matrix = np.concatenate((matrix, proposed))
            if len(selected) == 2:
                return selected, evidence
    raise ValueError(f"Two eligible near-duplicate-checked train supports unavailable in {category}")


def build(root):
    import engine as e

    checkpoint(root)
    source = root / "data-prep"
    manifest_path, lock_path = root / "manifests" / MANIFEST, source / LOCK
    base.require(not manifest_path.exists() and not lock_path.exists(), "Warmup output already exists")
    base.verify(source / "manifest-lock.json", PANEL_LOCK_SHA)
    a2_path = root / "manifests" / f"{e.TRAIN}.jsonl"
    base.verify(a2_path, panels.A2_LOCK)
    a2 = panels.read_rows(a2_path)
    rows = e.panel("train64")[:WARM_COUNT]
    categories = {r["category"] for r in rows}
    sources = extension.existing(source)
    groups, omitted, old_refs, external_rgb, bank = panels.catalog_inputs()
    recovered, historical_refs, uncertain = historical_exclusions(groups, source)
    allocated = {r["group_id"] for pool in [a2, *sources.values()] for r in pool}
    forbidden = allocated | omitted | recovered | historical_refs | uncertain
    available = defaultdict(list)
    for group, views in groups.items():
        category = views["C1"]["category"]
        if category in categories and group not in forbidden and is_normal(views):
            available[category].append(group)
    comparison = comparison_views(sources, a2, groups, bank, categories)
    added, checks = {}, {}
    for category in sorted(categories):
        candidates = sorted(available[category], key=lambda g: reference.rank(42, category, g))
        base.require(len(candidates) >= 2, f"Fewer than two eligible train workpieces in {category}")
        added[category], evidence = select(root, category, candidates, groups, comparison[category], external_rgb)
        checks[category] = dict(eligible=len(candidates), screen=evidence)
        print(category, "verified", len(evidence), "candidate workpieces", flush=True)
    expanded, identities = [], []
    for row in rows:
        category, camera = row["category"], row["camera"]
        first = [groups[g][camera] for g in old_refs["train", category]]
        extra = [groups[g][camera] for g in added[category]]
        views = first + extra
        refs = [(base.uri(v), v["view_id"], v["source_sha256"]) for v in views]
        base.require(refs[:2] == row["refs"] and
                     len({v["rgb_sha256"] for v in views}) == 4, "Fixed support prefix drift")
        expanded.append(row | {"refs": refs})
        identities.append(dict(query=row["view_id"], category=category, camera=camera, extra=[
            {key: v[key] for key in ("group_id", "view_id", "camera", "role", "source_sha256", "rgb_sha256")}
            for v in extra]))
    raw = extension.wire(expanded)
    apply(rows, [json.loads(line) for line in raw.splitlines()])
    lock = dict(
        purpose="Timing warmup only, no scoring and no weight updates",
        manifest=MANIFEST, manifest_sha256=sha256(raw).hexdigest(), rows=WARM_COUNT, seed=42,
        rank="SHA256(42/category/group_id) ascending",
        source=dict(E001=panels.E001_REV, dataset_revision=base.REV, catalog=extension.CATALOG,
                    e003_panel_lock=PANEL_LOCK_SHA, train64=e.LOCK["train64"], a2=panels.A2_LOCK,
                    original_panels={name: extension.LOCKS[name][1] for name in sources},
                    E002=panels.E002_REV, e002_config=E002_CONFIG_SHA, **E002_FILES),
        exclusions=dict(assigned_queries=len(allocated), catalog_omission_including_s0_conflicts_and_ab=len(omitted),
                        verified_e002_query_groups=len(recovered), e002_refs=len(historical_refs),
                        uncertain_e002_normal_pool=len(uncertain)),
        scope="All five candidate views screened against allocated same-product train/design views and used bank "
              "views across cameras. C is included in the screen for D. Only warmup camera views are locked.",
        screen="96x96 Pillow BOX grayscale RMSE <= 3 into OpenCV INTER_AREA review; either RMSE <= 1.5 excludes",
        checks=checks, identities=identities,
    )
    checkpoint(root)
    # The existing save helper publishes complete files through an exclusive hard link.
    panels.save(manifest_path, raw)
    panels.save_json(lock_path, lock)
    print("warmup manifest SHA256", lock["manifest_sha256"], flush=True)
    print("warmup lock SHA256", panels.digest(lock_path), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["build"]:
        raise SystemExit("Usage: bash with-e001.sh -m warm_refs build")
    build(ROOT)
