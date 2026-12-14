"""Construct XML display strings and template clusters without seeing model responses."""

import collections as co
from decimal import Decimal
from pathlib import Path
import concurrent.futures as ft
import io, itertools, json, math, os, re
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from PIL import Image
from defects import OUT, IA, gray_phash, hashed, sha, write, sparsify

BASE = IA / "TRODO/1/raw/trodo-v01"
LOCK = json.loads((BASE.parent.parent / "extracted.json").read_text())
QUESTION = "Read the total odometer mileage."
PROMPT = QUESTION + " Return only the displayed digits and decimal point, preserving leading zeros."
NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")


def project(box, w, h):
    """Continuous 0-based CVAT bounds, including fractional edges."""
    l, t, r, b = box
    xx = np.arange(25) * w / 24
    yy = np.arange(25) * h / 24
    u = np.maximum(0, np.minimum(xx[1:], r) - np.maximum(xx[:-1], l))
    v = np.maximum(0, np.minimum(yy[1:], b) - np.maximum(yy[:-1], t))
    a = v[:, None] * u[None, :]
    assert np.isclose(a.sum(), (r - l) * (b - t), atol=1e-7)
    return a


def extract(chars, mileage):
    # Generate full geometric digit lines, independently of mileage. Only then
    # use the official mileage to identify which complete row is the reading.
    centers = np.array(
        [[(x0 + x1) / 2, (y0 + y1) / 2, y1 - y0, x1 - x0] for _, (x0, y0, x1, y1) in chars]
    )
    digits = [i for i, (a, _) in enumerate(chars) if a.isdigit()]
    cand = set()
    if not digits:
        return [], "no_digits", []
    xs, ys, heights, widths = centers.T
    pairs = itertools.combinations(digits, 2)
    for a, b in pairs:
        dx = xs[b] - xs[a]
        dy = ys[b] - ys[a]
        if abs(dx) < 0.2 * min(heights[a], heights[b]) or abs(dy) > abs(dx) * 1.25:
            continue
        slope = dy / dx
        h = (heights[a] + heights[b]) / 2
        collinear = [
            i
            for i in digits
            if 0.48 * h <= heights[i] <= 1.90 * h
            and abs(ys[i] - ys[a] - slope * (xs[i] - xs[a])) <= 0.42 * h
        ]
        if len(collinear) < 2:
            continue
        collinear.sort(key=xs.__getitem__)
        # Split disjoint strings but never take an interior substring.
        part = []
        for i in collinear:
            if part and (xs[i] - xs[part[-1]]) > max(1.55 * h, 2.25 * max(widths[i], widths[part[-1]])):
                if len(part) >= 2:
                    cand.add(tuple(part))
                part = []
            part.append(i)
        if len(part) >= 2:
            cand.add(tuple(part))
    if len(digits) == 1:
        cand.add(tuple(digits))
    rows = []
    for c in sorted(cand):
        if any(set(c) < set(t) for t in cand):
            continue
        a, b = c[0], c[-1]
        h = float(np.median(heights[list(c)]))
        slope = (ys[b] - ys[a]) / max(xs[b] - xs[a], 0.01)
        if len(c) > 1 and min(np.diff(xs[list(c)])) < 0.12 * h:
            continue
        if max(abs(ys[i] - ys[a] - slope * (xs[i] - xs[a])) for i in c) > 0.58 * h:
            continue
        markers = [
            j
            for j, (sym, _) in enumerate(chars)
            if sym == ","
            and xs[a] < xs[j] < xs[b]
            and -0.25 * h <= ys[j] - ys[a] - slope * (xs[j] - xs[a]) <= 0.95 * h
        ]
        intruders = [
            j
            for j, (sym, _) in enumerate(chars)
            if sym == "X"
            and xs[a] < xs[j] < xs[b]
            and abs(ys[j] - ys[a] - slope * (xs[j] - xs[a])) < 0.33 * h
            and heights[j] > 0.55 * h
        ]
        if intruders:
            continue
        idx = sorted([*c, *markers], key=xs.__getitem__)
        text = "".join(chars[i][0] for i in idx).replace(",", ".")
        if NUMBER.fullmatch(text):
            rows.append((text, idx))
    valid = [a for a in rows if Decimal(a[0]) == Decimal(mileage)]
    if len(valid) != 1:
        return [], "multiple_matches" if valid else "no_matching_complete_row", rows
    return valid[0][1], "verified", rows


def thumbnail(g, box):
    """Align by display width and centre, suppress the display and a 5% margin."""
    l, t, r, b = box
    x = (np.arange(112, dtype=np.float32) - 55.5) * (r - l) / 36
    y = (np.arange(80, dtype=np.float32) - 39.5) * (r - l) / 36
    dx, dy = np.meshgrid(x, y)
    valid = (np.abs(dx) > 0.55 * (r - l)) | (np.abs(dy) > 0.55 * (b - t))
    xx = dx + (l + r) / 2
    yy = dy + (t + b) / 2
    valid &= (xx >= 0) & (xx <= g.shape[1] - 1) & (yy >= 0) & (yy <= g.shape[0] - 1)
    small = cv2.remap(g, xx, yy, cv2.INTER_LINEAR).astype(np.float32)
    # Normalise the brightness and reduce illumination gradients outside the display.
    z = small.copy()
    if valid.any():
        z[~valid] = np.median(z[valid])
    z = z - cv2.GaussianBlur(z, (0, 0), 4)
    z[~valid] = 0
    scale = np.linalg.norm(z)
    if valid.mean() < 0.3 or scale < 80:
        return np.zeros(z.size, np.float32)
    return z.ravel() / scale


def parse(x):
    f = x["image"]
    m = x["mileage"]
    assert NUMBER.fullmatch(m) and Path(f).name == f
    imfile = BASE / "images" / f
    xmlfile = BASE / "pascal voc 1.1/Annotations" / Path(f).with_suffix(".xml")
    buf = imfile.read_bytes()
    ann = xmlfile.read_bytes()
    for file, raw in [(imfile, buf), (xmlfile, ann)]:
        assert LOCK["files"][str(file.relative_to(BASE.parent))][1] == sha(raw)
    # The publisher's ZIP contains 78 progressive files ending exactly at a DHT.
    # Decode all complete scans and record both file identities. Never change raw images.
    used = buf
    if not buf.endswith(b"\xff\xd9"):
        assert buf.count(b"\xff\xda") == 7 and b"\xff\xd9" not in buf
        end = buf.rindex(b"\xff\xc4")
        assert end + 2 + int.from_bytes(buf[end + 2 : end + 4], "big") == len(buf)
        used = buf + b"\xff\xd9"
        imfile = OUT / "TRODO-decoded" / f
        imfile.parent.mkdir(exist_ok=True)
        imfile.write_bytes(used)
    img = Image.open(io.BytesIO(used))
    w, h = img.size
    ori = img.getexif().get(274, 1)
    assert ori == 1
    xml = ET.fromstring(ann)
    assert xml.findtext("filename") == f and (w, h) == (
        int(xml.findtext("size/width")),
        int(xml.findtext("size/height")),
    )
    objects = [
        (
            o.findtext("name"),
            [float(o.findtext("bndbox/" + z)) for z in ("xmin", "ymin", "xmax", "ymax")],
        )
        for o in xml.findall("object")
    ]
    assert all(0 <= l < r <= w and 0 <= t < b <= h for _, (l, t, r, b) in objects), f
    [box] = [bb for nm, bb in objects if nm == "odometer"]
    chars = [(nm, bb) for nm, bb in objects if nm != "odometer"]
    assert all(nm in "0123456789X," for nm, _ in chars)
    idx, reason, cand = extract(chars, m)
    chars_verified = [(chars[j][0].replace(",", "."), chars[j][1]) for j in idx]
    text = "".join(n for n, b in chars_verified) or None
    rgb = img.convert("RGB")
    g = np.asarray(rgb.convert("L"))
    data = dict(
        source="TRODO",
        revision=LOCK["sha256"],
        id="TRODO/" + f,
        category=x["odometer_type"],
        image_path=str(imfile),
        sha256=sha(used),
        original_sha256=sha(buf),
        eoi_appended=used != buf,
        pixel_sha=sha(rgb.tobytes()),
        phash=f"{gray_phash(g):016x}",
        orientation=ori,
        size=[w, h],
        annotation_sha256=sha(ann),
        official="all",
        gold=text,
        numeric=m,
        reason=reason,
        all_chars=chars,
        box=box,
        candidates=cand,
        verified_chars=chars_verified,
        question=QUESTION,
        prompt=PROMPT,
    )
    if idx:
        assert Decimal(m) == Decimal(text)
        maps = [project(b, w, h) for a, b in chars_verified]
        heights = [b[3] - b[1] for a, b in chars_verified if a != "."]
        data.update(
            char_height_672=float(np.median(heights) * 672 / h),
            char_maps=[sparsify(a) for a in maps],
            target=sparsify(np.sum(maps, 0)),
            leading=bool(re.match("0[0-9]", text)),
            point="." in text,
        )
    return data, thumbnail(g, box)


def group(rows, features):
    n = len(rows)
    roots = list(range(n))

    def root(i):
        while roots[i] != i:
            i = roots[i]
        return i

    mat = np.stack(features)
    sims = mat @ mat.T
    ph = [int(s["phash"], 16) for s in rows]
    near = []
    extra = OUT / "outside-window.json"
    matches = (
        {(i, j) for i, j, *rest in json.loads(extra.read_text()) if rest[-1]}
        if extra.exists()
        else set()
    )
    for i, s in enumerate(rows):
        for j in range(i):
            other = rows[j]
            ham = (ph[i] ^ ph[j]).bit_count()
            sim = float(sims[i, j])
            exact = s["pixel_sha"] == other["pixel_sha"]
            # Form a conservative union of exact and close appearance clusters.
            merge = (i, j) in matches or exact or ham <= 4 or sim >= 0.86 or (ham <= 10 and sim >= 0.65)
            if merge:
                a, b = sorted((root(i), root(j)))
                roots[b] = a
            if merge or ham <= 7 or sim >= 0.74:
                near.append([i, j, ham, round(sim, 5), merge, exact])
    groups = co.defaultdict(list)
    for i, r in enumerate(rows):
        r["group_id"] = rows[root(i)]["id"]
        groups[r["group_id"]].append(i)
    strata = co.defaultdict(list)
    for k, g in groups.items():
        types = {rows[i]["category"] for i in g}
        strata["mixed" if len(types) > 1 else next(iter(types))].append(k)
    for keys in strata.values():
        # Choose the whole-group prefix closest to 20% of images within each type.
        ks = sorted(keys, key=lambda key: hashed("TRODO", key))
        cum = np.cumsum([0] + [len(groups[k]) for k in ks])
        cut = int(np.argmin(abs(cum - 0.2 * cum[-1])))
        for j, key in enumerate(ks):
            for i in groups[key]:
                rows[i]["split"] = "dev" if j < cut else "test"
    for s in rows:
        s["pilot"] = False
    for typ in ("analog", "digital"):
        opt = sorted(
            [s for s in rows if s["split"] == "dev" and s["category"] == typ and s["gold"]],
            key=lambda s: hashed("TRODO", s["id"]),
        )
        for s in opt[:32]:
            s["pilot"] = True
    for x in near:
        i, j = x[:2]
        x.append(rows[i]["split"] != rows[j]["split"])
        assert not (x[4] and x[-1])
    audit = dict(
        confirmed_pairs=len(matches),
        group_count=len(groups),
        largest_clusters=sorted([len(g) for g in groups.values()], reverse=True)[:15],
        mixed_groups=len(strata["mixed"]),
        near_pairs=len(near),
        exact_pairs=sum(x[5] for x in near),
        cross_split_suspects=sum(x[-1] for x in near),
        cross_split_merged=sum(x[-1] and x[4] for x in near),
    )
    return audit, near


if __name__ == "__main__":
    items = sorted(
        json.loads((BASE / "ground truth/groundtruth.json").read_text())["odometers"],
        key=lambda x: x["image"],
    )
    assert len(items) == 2389 == len(set(x["image"] for x in items))
    assert set(x["image"] for x in items) == set(z.name for z in (BASE / "images").glob("*.jpg"))
    with ft.ThreadPoolExecutor(8) as pool:
        rows, features = map(list, zip(*pool.map(parse, items)))
    summary, near = group(rows, features)
    summary["missing_eoi"] = sum(s["eoi_appended"] for s in rows)
    assert summary["missing_eoi"] == 78
    summary.update(
        groundtruth_sha=sha((BASE / "ground truth/groundtruth.json").read_bytes()),
        reasons=dict(co.Counter(s["reason"] for s in rows)),
        counts={},
    )
    for split in ("dev", "test"):
        for typ in ("analog", "digital"):
            a = [s for s in rows if s["split"] == split and s["category"] == typ]
            summary["counts"][split + "-" + typ] = dict(
                n=len(a),
                groups=len(set(s["group_id"] for s in a)),
                verified=sum(bool(s["gold"]) for s in a),
                points=sum(s.get("point", False) for s in a),
                leading=sum(s.get("leading", False) for s in a),
                pilot=sum(s["pilot"] for s in a),
            )
    print(json.dumps(summary, indent=1))
    for name, rec in [("TRODO", rows), ("TRODO.near", near), ("TRODO.audit", summary)]:
        write(OUT / (name + ".json"), rec)
