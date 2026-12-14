"""No model calls. Check the released progressive images and every group assignment."""

from shared.specs import *
from collections import Counter, defaultdict
from PIL import Image, ImageFile
from io import BytesIO


def eoi(rows):
    out = []
    for s in rows:
        if not s["eoi_appended"]:
            continue
        p = Path(s["image_path"])
        data = (Path(os.environ["IA"]) / "TRODO/1/raw/trodo-v01/images" / p.name).read_bytes()
        assert data + b"\xff\xd9" == p.read_bytes()
        original = ImageFile.LOAD_TRUNCATED_IMAGES
        try:
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            permissive = Image.open(BytesIO(data)).convert("RGB").tobytes()
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = original
        nodht = (
            Image.open(BytesIO(data[: data.rindex(b"\xff\xc4")] + b"\xff\xd9")).convert("RGB").tobytes()
        )
        rgb = Image.open(p).convert("RGB").tobytes()
        assert hashlib.sha256(rgb).hexdigest() == s["pixel_sha"]
        out.append(
            dict(
                id=s["id"],
                split=s["split"],
                permissive_equal=rgb == permissive,
                no_dht_equal=rgb == nodht,
            )
        )
    return out


def groups(ds):
    rows = load(manifest(ds))
    within = defaultdict(set)
    ids = set()
    equiv = defaultdict(set)
    for s in rows:
        assert s["id"] not in ids and s["orientation"] == 1
        ids.add(s["id"])
        if s["split"] == "quarantined":
            continue
        g = s["group_id"]
        within[g].add(s["split"])
        equiv[s["pixel_sha"]].add(s["split"])
        if s["split"] == "cal":
            assert s["gold"] == 0
        if s["pilot"]:
            assert s["split"] == "dev"
        if ds in DEF:
            assert (s["split"] == "test") == (s["official"] == "test")
    assert all(len(v) == 1 for v in within.values())
    return dict(
        source=ds,
        samples=len(rows),
        retained_groups=len(within),
        groups_split=0,
        exact_rgb_cross_split=sum(len(v) > 1 for v in equiv.values()),
        splits=dict(Counter(s["split"] for s in rows)),
    )


if __name__ == "__main__":
    stats = [groups(d) for d in IND]
    explain = eoi(load(manifest("TRODO")))
    print(stats)
    print("EOI", Counter((r["permissive_equal"], r["no_dht_equal"], r["split"]) for r in explain))
    atomic(R / "inputs/audit-independent.json", dict(groups=stats, eoi=explain))
