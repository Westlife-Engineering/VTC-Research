"""Audit near neighbours with evidence outside the display. No OCR values enter matching."""

import os, json, cv2, numpy as np, itertools, math, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from PIL import Image

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
root = Path(os.environ["R"]) / "inputs"
prior = root / "trodo-pre-review"
data = json.loads((prior / "TRODO.json").read_text())
near = json.loads((prior / "TRODO.near.json").read_text())


def descriptor(i):
    r = data[i]
    with Image.open(r["image_path"]) as img:
        img = img.convert("L")
        scale = min(1, 600 / max(img.size))
        w, h = map(lambda v: round(v * scale), img.size)
        a = np.asarray(img.resize((w, h), Image.Resampling.LANCZOS))
    l, t, r0, b = r["box"]
    pad = (r0 - l) * 0.07
    mask = np.ones_like(a, dtype=np.uint8) * 255
    mask[
        max(int((t - pad) * scale), 0) : math.ceil((b + pad) * scale),
        max(0, int((l - pad) * scale)) : math.ceil((r0 + pad) * scale),
    ] = 0
    k, z = cv2.SIFT_create(nfeatures=750).detectAndCompute(a, mask)
    return np.float32([p.pt for p in k]), z


def check(tup):
    i, j, ham, sim, *_ = tup
    a, u = desc[i]
    b, v = desc[j]
    if min(len(a), len(b)) < 18:
        return [i, j, 0, 0, 0, False]
    near = cv2.BFMatcher().knnMatch(u, v, k=2)
    pairs = [m for m, n in near if m.distance < 0.7 * n.distance]
    if len(pairs) < 18:
        return [i, j, len(pairs), 0, 0, False]
    src = np.float32([a[m.queryIdx] for m in pairs])
    tgt = np.float32([b[m.trainIdx] for m in pairs])
    M, yes = cv2.estimateAffinePartial2D(src, tgt, method=cv2.RANSAC, ransacReprojThreshold=3)
    if M is None:
        return [i, j, len(pairs), 0, 0, False]
    n = int(yes.sum())
    hull = float(cv2.contourArea(cv2.convexHull(src[yes.ravel().astype(bool)])))
    return [i, j, len(pairs), n, hull, bool(n >= 18 and n >= 0.7 * len(pairs) and hull >= 4500)]


todo = [t for t in near if not t[4]]
ids = sorted(set(itertools.chain.from_iterable(t[:2] for t in todo)))
with ThreadPoolExecutor(10) as pool:
    desc = dict(zip(ids, pool.map(descriptor, ids)))
    audit = list(pool.map(check, todo))
print(
    "pairs",
    len(todo),
    "inliers",
    sum(t[-1] for t in audit),
    "previous split",
    sum(t[-1] and q[-1] for t, q in zip(audit, todo)),
)
(root / "outside-window.json").write_text(json.dumps(audit))
