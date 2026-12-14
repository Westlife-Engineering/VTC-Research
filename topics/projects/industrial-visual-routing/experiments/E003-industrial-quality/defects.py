"""Direct split/mask joins, near-duplicate groups and target projections before inference."""

import collections as co
import csv, hashlib, io, json, math, os, sys
import concurrent.futures as ft
from pathlib import Path
from PIL import Image
import cv2, numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
QUESTION = "Does this image show a defective product or surface?"
PROMPT = QUESTION + " Answer yes or no only."
IA = Path(os.environ["IA"])
OUT = Path(os.environ["R"]) / "inputs"
OUT.mkdir(exist_ok=True)
COUNTS = {"KSDD2": (2085, 246, 894, 110), "VisA": (8659, 0, 962, 1200), "MVTec": (3629, 0, 467, 1258)}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def hashed(source, key):
    return sha(f"42|{source}|{key}".encode())


def write(f, things):
    f = f if isinstance(f, Path) else Path(f)
    tmp = f.with_suffix(".partial")
    tmp.write_text(json.dumps(things, allow_nan=False, ensure_ascii=False, separators=(",", ":")))
    tmp.replace(f)


def gray_phash(a):
    v = cv2.dct(cv2.resize(a, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8]
    return int.from_bytes(np.packbits(v > np.median(v)).tobytes(), "big")


def pairs(ds, p, files):
    if ds == "KSDD2":
        for extra, primary in [("10301 (copy)", "10301"), ("10301_GT (copy)", "10301_GT")]:
            assert files[f"train/{extra}.png"] == files[f"train/{primary}.png"]
        for f in sorted(files):
            if f.endswith(".png") and Path(f).stem.isdecimal():
                yield f, f[:-4] + "_GT.png", f.split("/")[0], "surface", None, "surface"
    elif ds == "VisA":
        csvpath = p.parent / "1cls.csv"
        assert csvpath.read_bytes() == (p / "split_csv/1cls.csv").read_bytes()
        for r in csv.DictReader(csvpath.open()):
            f = r["image"]
            assert f.split("/")[0] == r["object"] and r["label"] in ("normal", "anomaly")
            yield f, r["mask"], r["split"], r["object"], int(r["label"] == "anomaly"), r["label"]
    else:
        for f in sorted(files):
            if f.endswith(".png") and f.split("/")[1] in ("train", "test"):
                cls, split, sub, stem = f.split("/")
                mask = (
                    f.replace("/test/", "/ground_truth/").replace(".png", "_mask.png")
                    if sub != "good"
                    else ""
                )
                yield f, mask, split, cls, int(sub != "good"), sub


def nonzero(a):
    if a.ndim == 3:
        a = a[:, :, :3].max(2)
    return (a > 0).astype(np.uint8)


def sparsify(a):
    idx = np.flatnonzero(a > 1e-10)
    return [idx.tolist(), a.ravel()[idx].astype(float).tolist()]


def areas(mask):
    h, w = mask.shape
    a = cv2.resize(mask.astype(np.float32), (24, 24), interpolation=cv2.INTER_AREA).astype(float) * (
        w * h / 576
    )
    assert np.isclose(a.sum(), mask.sum(), rtol=5e-5, atol=0.0001), (a.sum(), mask.sum())
    return a


def cc_areas(labels, stats):
    # Accumulate exact fractional pixel area where native cell edges cut a pixel.
    h, w = labels.shape
    y, x = np.nonzero(labels)
    ids = labels[y, x] - 1
    buckets = co.defaultdict(dict)
    xl = x * 24 // w
    yl = y * 24 // h
    dx = np.minimum(1, (xl + 1) * w / 24 - x)
    dy = np.minimum(1, (yl + 1) * h / 24 - y)
    for i, wx in enumerate((dx, 1 - dx)):
        for j, wy in enumerate((dy, 1 - dy)):
            v = wx * wy
            valid = v > 1e-10
            if not np.any(valid):
                continue
            codes = ids[valid].astype(np.int64) * 576 + (yl[valid] + j) * 24 + xl[valid] + i
            idx, inv = np.unique(codes, return_inverse=True)
            for z, n in zip(idx, np.bincount(inv, weights=v[valid])):
                k, u = divmod(int(z), 576)
                buckets[k][u] = buckets[k].get(u, 0) + float(n)
    out = []
    for k, s in enumerate(stats):
        vals = buckets[k]
        assert np.isclose(sum(vals.values()), s[4])
        out.append(dict(xywh_area=s.tolist(), grid=[list(vals.keys()), list(vals.values())]))
    return out


def defect(mask, g):
    h, w = g.shape
    n, labels, st, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    a = areas(mask)
    comps = cc_areas(labels, st[1:])
    allc = np.zeros(576)
    for c in comps:
        idx, vals = c["grid"]
        allc[idx] += vals
    assert np.allclose(allc, a.ravel(), rtol=0.001, atol=0.001)
    rim = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) - mask
    contrast = abs(float(g[mask > 0].mean() - g[rim > 0].mean())) / 255 if rim.any() else None
    x, y, bw, bh = cv2.boundingRect(mask)
    frac = float(mask.mean())
    return dict(
        area=int(mask.sum()),
        fraction=frac,
        micro=frac < 0.0025,
        contrast=contrast,
        contrast_bin="NA"
        if contrast is None
        else "low"
        if contrast < 0.05
        else "medium"
        if contrast < 0.15
        else "high",
        box=[x, y, x + bw, y + bh],
        target=sparsify(a),
        components=comps,
    )


def process(spec):
    f, m, sp, cls, truth, sub = spec
    b = (base / f).read_bytes()
    hsh = sha(b)
    assert hsh == archive["files"][f][1]
    with Image.open(io.BytesIO(b)) as im:
        ori = im.getexif().get(274, 1) or 1
        rgb = im.convert("RGB")
    assert ori == 1, (f, ori)
    g = np.asarray(rgb.convert("L"))
    h, w = g.shape
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=1, borderType=cv2.BORDER_REPLICATE)
    extra = {}
    ph = gray_phash(g)
    if m:
        raw = (base / m).read_bytes()
        assert sha(raw) == archive["files"][m][1]
        ma = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        mask = nonzero(ma)
        assert mask.shape == g.shape, (f, mask.shape, g.shape)
        gold = int(mask.any())
        if truth is not None:
            assert gold == truth, (f, truth, gold)
        extra["raw_labels"] = np.unique(ma).tolist()
        if gold:
            extra.update(defect(mask, g))
    else:
        assert truth == 0
        gold = 0
    sample = dict(
        id=ds + "/" + f,
        source=ds,
        category=cls,
        subtype=sub,
        revision=archive["sha256"],
        official=sp,
        image_path=str(base / f),
        sha256=hsh,
        pixel_sha=sha(rgb.tobytes()),
        size=[w, h],
        orientation=ori,
        phash=f"{ph:016x}",
        mask_path=str(base / m) if m else None,
        annotation_sha256=archive["files"][m][1] if m else sha(f"zero:{w}:{h}".encode()),
        gold=gold,
        question=QUESTION,
        prompt=PROMPT,
        laplacian=float(lap.var(dtype=np.float64)),
        brightness=float(g.mean() / 255),
        **extra,
    )
    return sample, cv2.resize(g, (96, 96), interpolation=cv2.INTER_AREA)


def assign_groups(samples, thumb):
    # Avoid treating different low-texture manufactured parts as copies from pHash alone.
    roots = {s["id"]: s["id"] for s in samples}
    audit = []

    def root(k):
        while roots[k] != k:
            roots[k] = roots[roots[k]]
            k = roots[k]
        return k

    bycat = co.defaultdict(list)
    exact = {}
    for i, s in enumerate(samples):
        bycat[s["category"]].append(i)
        if s["pixel_sha"] in exact:
            assert s["category"] == exact[s["pixel_sha"]]
        exact[s["pixel_sha"]] = s["category"]
    for inds in bycat.values():
        seen = []
        for i in inds:
            a = samples[i]
            ha = int(a["phash"], 16)
            for j, hb in seen:
                dist = (ha ^ hb).bit_count()
                if dist > 4:
                    continue
                b = samples[j]
                err = float(np.linalg.norm(thumb[i].astype(np.float32) - thumb[j]) / 96)
                if err > 3.0:
                    continue
                match = err <= 1.5 and a["size"] == b["size"]
                audit.append([a["id"], b["id"], dist, round(err, 6), match])
                if match:
                    k, l = sorted((root(a["id"]), root(b["id"])))
                    roots[l] = k
            seen.append((i, ha))
    for s in samples:
        s["group_id"] = root(s["id"])
    return audit


def split(samples, ds):
    bygroup = co.defaultdict(list)
    for s in samples:
        bygroup[s["group_id"]].append(s)
    groups = co.defaultdict(list)
    excluded = []
    for k, rows in bygroup.items():
        if any(x["official"] == "test" for x in rows):
            for x in rows:
                x["split"] = "test" if x["official"] == "test" else "quarantined"
                if x["split"] == "quarantined":
                    excluded.append(x["id"])
        elif any(x["gold"] for x in rows):
            for x in rows:
                x["split"] = "dev"
        else:
            groups[rows[0]["category"]].append(k)
    for keys in groups.values():
        for i, k in enumerate(sorted(keys, key=lambda k: hashed(ds, k))):
            for x in bygroup[k]:
                x["split"] = "dev" if i < len(keys) // 5 else "cal"
    assert all(
        len({x["split"] for x in xs if x["split"] != "quarantined"}) == 1 for xs in bygroup.values()
    )
    dev = [s for s in samples if s["split"] == "dev"]
    pilot = []
    for label in (1, 0):
        eligible = sorted(
            [s for s in dev if s["gold"] == label], key=lambda s: hashed(ds, s["group_id"])
        )
        pilot += eligible[: 32 if label else 64 - len(pilot)]
    pilot_ids = {s["id"] for s in pilot}
    for s in samples:
        s["pilot"] = s["id"] in pilot_ids
    return excluded


def thresholds(samples):
    stats = {}
    for c in sorted({s["category"] for s in samples}):
        train = [
            s for s in samples if s["category"] == c and s["split"] in ("dev", "cal") and s["gold"] == 0
        ]
        low, high = np.quantile([s["laplacian"] for s in train], [0.1, 0.9])
        bright = np.quantile([s["brightness"] for s in train], 0.95)
        stats[c] = dict(lap10=low, lap90=high, bright95=bright)
        for s in samples:
            if s["category"] == c:
                s["texture"] = (
                    "high" if s["laplacian"] >= high else "low" if s["laplacian"] <= low else "middle"
                )
                s["bright"] = bool(s["brightness"] >= bright)
    return stats


if __name__ == "__main__":
    ds = sys.argv[1]
    base = next((IA / ds).glob("*/raw"))
    archive = json.loads((base.parent / "extracted.json").read_text())
    specs = list(pairs(ds, base, archive["files"]))
    assert len(specs) == sum(COUNTS[ds]) == len(set(x[0] for x in specs))
    with ft.ThreadPoolExecutor(7) as pool:
        samples, thumb = map(list, zip(*pool.map(process, specs)))
    counts = co.Counter((s["official"], s["gold"]) for s in samples)
    assert tuple(counts[k, g] for k in ["train", "test"] for g in (0, 1)) == COUNTS[ds], counts
    audit = assign_groups(samples, thumb)
    excluded = split(samples, ds)
    stats = thresholds(samples)
    summary = dict(
        counts={str(k): v for k, v in counts.items()},
        splits=dict(co.Counter(s["split"] for s in samples)),
        images=len(samples),
        groups=len(set(s["group_id"] for s in samples)),
        thresholds=stats,
        quarantined=excluded,
        duplicates_audited=len(audit),
        pilot_counts=dict(co.Counter(str(s["gold"]) for s in samples if s["pilot"])),
        duplicate_files=["train/10301 (copy).png", "train/10301_GT (copy).png"]
        if ds == "KSDD2"
        else [],
    )
    write(OUT / f"{ds}.near.json", audit)
    write(OUT / f"{ds}.audit.json", summary)
    write(OUT / f"{ds}.json", samples)
    print(json.dumps(summary, indent=1))
