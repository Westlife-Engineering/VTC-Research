"""Y01. Common-site triplets. Spatial arrangements share identical RGB increments."""

import numpy as np
from PIL import Image

from common import PRODUCTS, EXPAND, product_rows, sha

ALL = PRODUCTS + EXPAND
PATHS = ((392, 392), (392, 672), (672, 672))
GROUPS = ("seen", "shift", "new", "arc")
SEED = 24071


def population(p):
    assert p in ALL

    def take(part, role):
        return product_rows(p, part, roles=(role,))[role]

    bank = take("extra", "extra")
    stats = take("trainfit", "trainfit")
    base = take("manifest" if p in PRODUCTS else "extension", "fit")
    assert (len(bank), len(stats), len(base)) == (8, 16, 16)
    all_rows = bank + stats + base
    assert all(not r["label"] and r["width"] == r["height"] == 1024 for r in all_rows)
    for key in ("group", "file_sha256", "rgb_sha256", "id"):
        assert len({r[key] for r in all_rows}) == len(all_rows)
    ordered = sorted(base, key=lambda r: sha(("Y1/24071/" + r["id"]).encode()))
    return bank, stats, ordered


def split(p, i):
    if p in ALL[4:]:
        return "transfer"
    return "train" if i < 10 else "choose" if i < 12 else "same"


def center(site, group):
    i, j = divmod(site, 2)
    x = 2 * j + (i % 2)
    if group == "new":
        x = 2 * j + 1 - (i % 2)
    y, x = 224 + 192 * i, 224 + 192 * x
    if group == "shift":
        y += 11
        x -= 11
    return y, x


def edit(im, base_i, site, group, turn=False):
    """Match every integer RGB delta by deterministic radius-based rearrangement."""
    assert im.size == (1024, 1024) and group in GROUPS
    cy, cx = center(site, group)
    box = np.s_[cy - 24 : cy + 25, cx - 24 : cx + 25, :]
    src = np.asarray(im)
    tile = src[box].reshape(-1, 3).astype(np.int16)
    y, x = np.mgrid[-24:25, -24:25].reshape(2, -1)
    rng = np.random.default_rng([SEED, base_i, site])
    angle = rng.uniform(-np.pi, np.pi)
    if turn:
        angle += np.pi / 2
    u = x * np.cos(angle) + y * np.sin(angle)
    v = -x * np.sin(angle) + y * np.cos(angle)
    if group == "arc":
        v = v - u * u / 18 + 3
    weights = np.exp(-0.5 * ((u / 12) ** 8 + (v / 0.98) ** 2))
    order = np.argsort(-weights, kind="stable")
    compact = np.argsort(y * y + x * x, kind="stable")
    amp = np.rint(weights[order, None] * 110).astype(np.int16)
    # Choose common polarity by attainable energy, cap per aligned pair to
    # prevent clipping from changing the RGB increment histogram.
    up = np.minimum(amp, 255 - np.maximum(tile[order], tile[compact]))
    down = np.minimum(amp, np.minimum(tile[order], tile[compact]))
    delta = up if np.sum(up**2) >= np.sum(down**2) else -down
    live = np.any(delta != 0, axis=1)
    assert 0 < live.sum() < 1024**2 * 0.0025
    variants = []
    for ix in (order, compact):
        dest = tile.copy()
        dest[ix] += delta
        assert dest.min() >= 0 and dest.max() <= 255
        pix = src.copy()
        pix[box] = dest.reshape(49, 49, 3)
        variants.append(Image.fromarray(pix))
    q = dict(
        site=site,
        group=group,
        cy=cy,
        cx=cx,
        angle=float(angle),
        sign=int(np.sign(delta.sum())),
        pixels=int(live.sum()),
        l1=int(np.abs(delta).sum()),
        l2=float(np.linalg.norm(delta)),
        support=[int(np.sum((x[ix[live]] ** 2 + y[ix[live]] ** 2))) for ix in (order, compact)],
        doses=sha(delta.tobytes()),
        hashes=[sha(v.tobytes()) for v in variants],
    )
    return variants, q


def sites(p, i):
    for label in GROUPS if split(p, i) in ("same", "transfer") else GROUPS[:1]:
        for site in range(8):
            yield label, site
