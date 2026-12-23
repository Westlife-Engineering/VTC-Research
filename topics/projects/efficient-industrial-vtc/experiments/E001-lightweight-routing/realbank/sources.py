"""Only frozen Real-IAD bank normals and independently reserved normal probes."""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re


DATASET = "Real-IAD"
REVISION = "6713deac4c5fb286c2139b2d674258a25af5ddde"
LOCK_SHA = "3635c7f0c9255b3b1e0087c3b65d452e2e3b167b0387df11bfd7a6947b6a9abf"
CATALOG_SHA = "f99d73e3b2cce6613627473c97d7a2068556b41db986c99571e7e56f773c40da"
BINARY_CAL_SHA = "6582ef399e7b40dec0ea4b756fcc5e7cb0fcf16af51e4540fd6bce1e7dd04029"
CAMERAS = ("C1", "C2", "C3", "C4", "C5")
REFTOTAL = 32
MIN_FIT = 12
EDGE = 672
GRID = (24, 24)
CELLS = 576
BUDGETS = (192, 72)
SHA_FORMAT = re.compile(r"[0-9a-f]{64}")
CATEGORY_FORMAT = re.compile(r"[a-z0-9_]+")
IDENTITY = ("view_id", "object_id", "group_id", "source_sha256", "rgb_sha256")


@dataclass(frozen=True)
class ProductSources:
    references: tuple
    calibration: tuple


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def verified_bytes(path, sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"frozen source digest changed: {path}")
    return raw


def catalog_rows(path, sha, roles):
    """Read exactly the checksum-verified stream and yield only requested roles."""
    stream_sha = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            stream_sha.update(line)
            row = json.loads(line)
            if row["role"] in roles:
                yield row
    if stream_sha.hexdigest() != sha:
        raise ValueError(f"frozen catalog digest changed: {path}")


def key(row):
    return tuple(row[field] for field in IDENTITY)


def independent(*cohorts):
    identity_sets = [set() for _ in IDENTITY]
    for cohort in cohorts:
        for row in cohort:
            for values, field in zip(identity_sets, IDENTITY):
                value = row[field]
                if value in values:
                    raise ValueError(f"reused {field} across normal cohorts: {value}")
                values.add(value)


def normal(row):
    return (
        row["visibility"] == "normal"
        and row["object_defect_code"] == row["official_view_code"] == "OK"
        and row["mask_member"] is None and row["mask_sha256"] is None
    )


def validate_member(row, root):
    category = row["category"]
    archive = Path(row["archive"])
    if (
        row["camera"] not in CAMERAS
        or not CATEGORY_FORMAT.fullmatch(category)
        or archive != Path("realiad_1024") / f"{category}.zip"
        or Path(row["archive_path"]) != root / archive
        or row["view_id"] != row["image_member"]
        or Path(row["view_id"]).parent.as_posix() != row["object_id"]
        or not row["object_id"].startswith(f"{category}/OK/")
        or f"_OK_{row['camera']}_" not in Path(row["view_id"]).name
        or not all(SHA_FORMAT.fullmatch(row[field]) for field in ("source_sha256", "rgb_sha256"))
    ):
        raise ValueError(f"unexpected Real-IAD normal source: {row['view_id']}")
    fields = (*IDENTITY, "image_member", "archive", "archive_path", "camera", "category", "role")
    return {field: row[field] for field in fields}


def rank(group, domain):
    return hashlib.sha256(f"42/{domain}/{group}".encode()).hexdigest(), group


def balanced_members(groups, domain):
    """Assign every ranked physical group exactly one camera in a fixed round robin."""
    chosen = []
    for index, group in enumerate(sorted(groups, key=lambda group: rank(group, domain))[:REFTOTAL]):
        views = groups[group]
        if len(views) != len(CAMERAS) or set(views) != set(CAMERAS):
            raise ValueError(f"incomplete normal camera set: {group}")
        if len({row["object_id"] for row in views.values()}) != 1:
            raise ValueError(f"normal cohort requires one physical item per group: {group}")
        camera = CAMERAS[index % len(CAMERAS)]
        chosen.append(views[camera])
    # Contiguous same-camera blocks support per-camera safetensors slices and deterministic templates.
    return tuple(sorted(chosen, key=lambda row: CAMERAS.index(row["camera"])))


def locked_products(data, binary_calibration, categories, *, include_calibration):
    """Select references before opening any image archive."""
    data = Path(data)
    lock = json.loads(verified_bytes(data / "lock.json", LOCK_SHA))
    requested = set(categories or lock["training_categories"])
    if (
        lock["schema"] != "realiad-s0-data-v1" or lock["dataset_revision"] != REVISION
        or lock["seed"] != 42 or lock["files"]["catalog.jsonl"] != CATALOG_SHA
        or not requested or not requested <= set(lock["training_categories"])
        or requested & set(lock["held_out"])
    ):
        raise ValueError("expected only products from the frozen Real-IAD training categories")
    root = Path(lock["dataset_root"])
    bank, cal = defaultdict(lambda: defaultdict(dict)), defaultdict(lambda: defaultdict(dict))
    binary = {}
    if include_calibration:
        if binary_calibration is None:
            raise ValueError("the frozen binary calibration exclusion list is required")
        raw = verified_bytes(Path(binary_calibration), BINARY_CAL_SHA)
        binary = {row["view_id"]: row for row in map(json.loads, raw.splitlines())}
        if len(binary) != 240:
            raise ValueError("expected 240 distinct binary calibration views")
        independent(binary.values())
    excluded = [set(row[field] for row in binary.values()) for field in IDENTITY]
    matched = set()
    roles = {"bank", "calibration"} if include_calibration else {"bank"}
    for row in catalog_rows(data / "catalog.jsonl", CATALOG_SHA, roles):
        role, category = row["role"], row["category"]
        selected_binary = binary.get(row["view_id"])
        if selected_binary is not None:
            if (role != "calibration" or not normal(row) or key(row) != key(selected_binary)
                    or row["camera"] != selected_binary["camera"]
                    or category != selected_binary["category"]):
                raise ValueError("binary calibration exclusion disagrees with frozen catalog")
            matched.add(row["view_id"])
        if category not in requested:
            continue
        if role == "bank" and not normal(row):
            raise ValueError(f"non-normal reference in frozen bank: {row['view_id']}")
        if not normal(row):
            continue
        if any(row[field] in values for field, values in zip(IDENTITY, excluded)):
            if role == "bank":
                raise ValueError("reference bank intersects binary calibration")
            continue
        member = validate_member(row, root)
        views = (bank if role == "bank" else cal)[category][row["group_id"]]
        if row["camera"] in views:
            raise ValueError(f"duplicate physical-item camera: {row['view_id']}")
        views[row["camera"]] = member
    if matched != binary.keys():
        raise ValueError("binary calibration exclusion is not fully present in the frozen catalog")

    products = {}
    for category in sorted(requested):
        refs = balanced_members(bank[category], "bank")
        probes = balanced_members(cal[category], "E001-realbank-merger-calibration")
        if len(bank[category]) != REFTOTAL or len(refs) != REFTOTAL:
            raise ValueError(f"{category} requires exactly the 32 frozen reference groups")
        if include_calibration and len(probes) < MIN_FIT:
            raise ValueError(f"{category} has fewer than {MIN_FIT} independent normal probes")
        independent(refs, probes, binary.values())
        products[category] = ProductSources(refs, probes)
    return products


def member_sources(rows):
    """Keep the ordered source identity without any extracted activation fingerprints."""
    return [{k: v for k, v in row.items() if k != "features"} for row in rows]
