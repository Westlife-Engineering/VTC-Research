"""Fixed geometry across fit pieces, synthetic image edits in post-resize pixels."""

import hashlib

import numpy as np
from PIL import Image

SEED = 32749
SIDE = 672
G = 24
STRIDE = SIDE // G
# even grid cell at NW of target 2x2, edit offset in 2x2, within-cell shift
TEMPLATES = (
    ("scratch", 10, 10, 1, 1, 0, 0),
    ("scratch", 10, 10, 0, 0, 0, 0),
    ("spot", 12, 12, 1, 1, 3, -3),
    ("spot", 12, 12, 0, 0, -3, 3),
    ("scratch", 12, 10, 1, 1, 2, 3),
    ("scratch", 12, 10, 0, 0, -2, -3),
    ("spot", 10, 12, 1, 1, -3, 2),
    ("spot", 10, 12, 0, 0, 3, -2),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def base_image(image):
    return image.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BICUBIC)


def triplet(base, template, seed=SEED):
    """Proxy defect and a broader luminance nuisance with matched L2 and polarity.

    Edits in a pair use one orientation seed, independent of product and image.
    Returned masks are changed pixels after clipping and rounding.
    """
    family, r, c, dr, dc, dy, dx = TEMPLATES[template]
    rng = np.random.default_rng([seed, template // 2])
    angle = float(rng.uniform(-np.pi, np.pi))
    cy, cx = (r + dr) * STRIDE + 14 + dy, (c + dc) * STRIDE + 14 + dx
    assert base.size == (SIDE, SIDE) and base.mode == "RGB"
    original = np.asarray(base)
    window = np.s_[cy - 16 : cy + 17, cx - 16 : cx + 17, :]
    tile = original[window].astype(float)
    y, x = np.mgrid[-16:17, -16:17]
    u = x * np.cos(angle) + y * np.sin(angle)
    v = y * np.cos(angle) - x * np.sin(angle)
    if family == "scratch":
        profile = np.exp(-0.5 * ((u / 7.0) ** 8 + (v / 0.85) ** 2))
    else:
        profile = np.exp(-0.5 * ((u / 2.4) ** 4 + (v / 2.0) ** 4))
    light = np.exp(-0.5 * ((u / 5.0) ** 2 + (v / 4.0) ** 2))
    sign = 1 if np.average(tile.mean(-1), weights=profile) < 127.5 else -1

    def render(shape, amp):
        vals = (tile + sign * amp * shape[..., None]).clip(0, 255).round()
        return vals, float(np.linalg.norm(vals - tile))

    strength = 100.0
    defect, norm = render(profile, strength)
    lo, hi = 0.0, 255.0
    for _ in range(16):
        mid = (lo + hi) / 2
        nuisance, value = render(light, mid)
        if value < norm:
            lo = mid
        else:
            hi = mid
    if norm == 0 or abs(value / norm - 1) > 0.01:
        raise ValueError("brightness nuisance energy mismatch")
    variants = [base]
    changed = []
    for arr in (defect, nuisance):
        pixels = original.copy()
        pixels[window] = arr
        variants.append(Image.fromarray(pixels))
        changed.append(int((tile != arr).any(-1).sum()))
    assert 0 < changed[0] < 0.0025 * SIDE**2
    meta = dict(
        template=template,
        family=family,
        seed=seed,
        xy=[cx, cy],
        angle=angle,
        sign=sign,
        amplitude=[strength, mid],
        changed=changed,
        l2=[norm, value],
        hashes=[digest(im.tobytes()) for im in variants],
    )
    return variants, meta


def layouts(template):
    """Return indices for row content and positions, fixed for all three images."""
    _, r, c, *_ = TEMPLATES[template]
    grid = np.arange(G * G).reshape(G, G)
    base = grid[::2, ::2].ravel()

    def replace(col):
        indices = base.copy()
        indices[indices == grid[r, col]] = grid[r + 1, col + 1]
        return indices

    swap = replace(c)
    sham = replace(c + 2)
    # Maintain sequence slot for a one-variable intervention. This breaks raster order.
    assert (base != swap).sum() == (base != sham).sum() == 1
    indices = dict(
        k72=grid[::4, ::2].ravel(), k144=base, k288=grid[::2].ravel(), full=grid.ravel(), swap=swap, sham=sham
    )
    out = {name: (ix, ix) for name, ix in indices.items()}
    out["content"] = (swap, base)
    out["coords"] = (base, swap)
    out["mean"] = (None, base)
    return out


def cheap_features(image, template):
    """Features seen before encoding. The same two ROIs are used for both edit phases."""
    _, r, c, *_ = TEMPLATES[template]
    x = np.asarray(image).astype(np.float32).mean(-1) / 255

    def stats(p):
        high = 4 * p[1:-1, 1:-1] - p[2:, 1:-1] - p[:-2, 1:-1] - p[1:-1, 2:] - p[1:-1, :-2]
        return [
            float(v)
            for v in (p.mean(), p.std(), np.abs(np.diff(p)).mean(), np.abs(high).mean(), np.abs(high).max())
        ]

    blocks = x.reshape(G, STRIDE, G, STRIDE).transpose(0, 2, 1, 3)
    neighbors = blocks[r : r + 2, c : c + 2]

    # SSE proxy for replacing all 4 cell rasters by the chosen representative.
    def error(candidate):
        return float(np.square(neighbors - candidate).mean())

    reco = error(blocks[r, c]) - error(blocks[r + 1, c + 1])
    return dict(
        global_stats=stats(x),
        nw=stats(blocks[r, c]),
        se=stats(blocks[r + 1, c + 1]),
        recon_swap=reco,
        recon_full=float(np.square(blocks - blocks[::2, ::2].repeat(2, 0).repeat(2, 1)).mean()),
    )
