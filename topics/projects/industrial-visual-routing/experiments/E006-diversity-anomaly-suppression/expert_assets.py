"""Asset and input verification for the E006 external expert runners."""
import hashlib
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image


HERE = Path(__file__).resolve().parent
ASSET_LOCK = HERE / "experts/assets.json"
DATASETS = ("KSDD2", "MVTec", "VisA")
PHASES = ("smoke", "dev", "cal", "test")
_SHA256 = re.compile(r"[a-f0-9]{64}\Z")
_PRODUCT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def fingerprint(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def git_hash(kind, data):
    header = f"{kind} {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()


def verify_tree(manifest, expected_root):
    """Reconstruct each Git tree, including file modes, from its API entries."""
    if manifest["truncated"] or manifest["sha"] != expected_root:
        raise ValueError("Incomplete or mismatched upstream Git tree")
    children = defaultdict(list)
    tree_hashes = {PurePosixPath(): expected_root}
    seen = set()
    for obj in manifest["tree"]:
        path = PurePosixPath(obj["path"])
        if path.is_absolute() or ".." in path.parts or path in seen:
            raise ValueError(f"Invalid path in upstream Git tree: {path}")
        seen.add(path)
        children[path.parent].append((path.name, obj))
        if obj["type"] == "tree":
            tree_hashes[path] = obj["sha"]
    if children.keys() - tree_hashes.keys():
        raise ValueError("Unlisted directory in upstream Git tree")
    for directory, expected in tree_hashes.items():
        entries = sorted(
            children[directory],
            key=lambda value: (value[0] + ("/" if value[1]["type"] == "tree" else "")).encode(),
        )
        body = b"".join(
            f"{obj['mode'].lstrip('0')} {name}\0".encode() + bytes.fromhex(obj["sha"])
            for name, obj in entries
        )
        if git_hash("tree", body) != expected:
            raise ValueError(f"Upstream Git tree content mismatch: {directory}")


def verify_assets(root):
    lock = json.loads(ASSET_LOCK.read_bytes())
    for name, meta in lock["repositories"].items():
        manifest = json.loads((root / "api" / f"{name}.tree.json").read_bytes())
        verify_tree(manifest, meta["tree"])
        repo = root / "src" / name
        package = repo / meta["package"]
        expected_python = set()
        for obj in manifest["tree"]:
            relative = PurePosixPath(obj["path"])
            if obj["type"] != "blob":
                continue
            if relative.suffix == ".py" and relative.is_relative_to(meta["package"]):
                expected_python.add(repo / relative)
            elif str(relative) != "LICENSE":
                continue
            file = repo / relative
            if file.is_symlink() or git_hash("blob", file.read_bytes()) != obj["sha"]:
                raise ValueError(f"Upstream source bytes mismatch: {file}")
        if not expected_python or expected_python != set(package.rglob("*.py")):
            raise ValueError(f"Unexpected Python source set: {package}")
        if any(package.rglob("*.pyc")):
            raise ValueError(f"Pre-existing bytecode in verified source tree: {package}")
    for meta in lock["weights"].values():
        file = root / "weights" / meta["file"]
        if file.stat().st_size != meta["bytes"] or sha256_file(file) != meta["sha256"]:
            raise ValueError(f"Checkpoint bytes mismatch: {file}")
    return lock


def register_sources(root):
    sys.dont_write_bytecode = True
    sys.path[:0] = [
        str(root / "src/patchcore/src"),
        str(root / "src/anomalydino"),
        str(root / "src/dinov2"),
    ]


def read_manifest(path, dataset, phase):
    value = json.loads(path.read_bytes())
    if value.get("dataset", dataset) != dataset or value.get("phase", phase) != phase:
        raise ValueError("Input dataset or phase differs from the command")
    if not isinstance(value.get("product"), str) or not _PRODUCT.fullmatch(value["product"]):
        raise ValueError("Invalid product name")
    for role in ("references", "queries"):
        items = value.get(role)
        if not isinstance(items, list) or not items:
            raise ValueError(f"Expected an ordered non-empty list for {role}")
        for row in items:
            if not all(isinstance(row.get(key), str) and row[key] for key in ("id", "path", "sha256", "pixel_sha")):
                raise ValueError(f"Missing ID, path or fingerprint in {role}")
            if not all(_SHA256.fullmatch(row[key]) for key in ("sha256", "pixel_sha")):
                raise ValueError(f"Invalid image fingerprint: {row['id']}")
            row["path"] = str((path.parent / row["path"]).resolve(strict=True))
        if len({item["id"] for item in items}) != len(items):
            raise ValueError(f"Duplicate IDs in {role}")
    for key in ("id", "sha256", "pixel_sha"):
        if {row[key] for row in value["references"]} & {row[key] for row in value["queries"]}:
            raise ValueError(f"Reference/query overlap in {key}")
    return value


def load_image(row):
    raw = Path(row["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"Image file fingerprint mismatch: {row['id']}")
    with Image.open(io.BytesIO(raw)) as opened:
        orientation = int(opened.getexif().get(274, 1))
        rgb = opened.convert("RGB")
    if "size" in row and list(rgb.size) != list(row["size"]):
        raise ValueError(f"Image dimensions mismatch: {row['id']}")
    if hashlib.sha256(rgb.tobytes()).hexdigest() != row["pixel_sha"]:
        raise ValueError(f"RGB pixel fingerprint mismatch: {row['id']}")
    return rgb, {**row, "size": list(rgb.size), "exif_orientation": orientation}
