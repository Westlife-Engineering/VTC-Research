"""DINO13. All policies see the 280 query heat map only."""

from functools import lru_cache
import numpy as np
from common import sha
from peakspace.peaks import select

BUDGETS = (98, 196, 392)
POLICIES = ("first", "two", "area", "mix", "spread", "center", "donor", "flip", "mixdonor")
READS = ("g2", "far32")


def overlap(src=20, dst=28):
    a = np.arange(src) * dst
    b = np.arange(dst) * src
    m = np.minimum(b[:, None] + src, a[None] + dst) - np.maximum(b[:, None], a[None])
    w = m.clip(min=0) / src
    np.testing.assert_allclose(w.sum(1), 1.0)
    return w


def donor(rows):
    # Within each product and role, but never stratify by the label.
    ids = np.arange(len(rows))
    for role in sorted({r["role"] for r in rows}):
        group = sorted(
            [i for i, r in enumerate(rows) if r["role"] == role],
            key=lambda i: sha(("DINO13/413/" + rows[i]["id"]).encode()),
        )
        ids[group] = np.roll(group, 1)
    assert np.all(ids != np.arange(len(rows))) and len(np.unique(ids)) == len(rows)
    return ids


@lru_cache(maxsize=1)
def coordinates():
    ids = np.arange(784)
    return np.stack([ids // 28, ids % 28], 1)


@lru_cache(maxsize=1)
def distributed():
    # One location at each 4-by-4 block centre, alternating the centre
    # rounding direction, then a fixed maximin ordering.
    coords = coordinates()
    ix = np.arange(7)
    centres = 4 * ix + 1 + ix % 2
    out = list((centres[:, None] * 28 + centres[None, :]).ravel())
    d = np.full(784, 10000)
    for j in out:
        d = np.minimum(d, ((coords - coords[j]) ** 2).sum(1))
    rng = np.random.default_rng(72051)
    tie = rng.random(784)
    for _ in range(784 - len(out)):
        j = (d + tie).argmax()
        out.append(j)
        d = np.minimum(d, ((coords - coords[j]) ** 2).sum(1))
    result = np.asarray(out)
    assert len(np.unique(result)) == 784
    return result


def ranked(s):
    return np.argsort(-s, axis=1, kind="stable")


def proposals(low, rows):
    assert low.shape == (len(rows), 400)
    peak = select(low, 20, "g2").positions
    point = np.stack([peak // 20, peak % 20], axis=-1)
    shift = (2 * point + 1)[:, :, None, :] * 28 - (2 * coordinates() + 1)[None, None] * 20
    dsq = (shift**2).sum(-1)
    w = overlap()
    area = (w @ low.reshape(-1, 20, 20) @ w.T).reshape(len(low), -1)
    mix = area.copy()
    mix[:, distributed()[:49]] = np.inf
    uniform = np.broadcast_to(distributed()[None], area.shape)
    center = ranked(-((2 * coordinates()[None] - 27) ** 2).sum(-1))
    alt = donor(rows)
    priority = dict(
        first=ranked(-dsq[:, 0]),
        two=ranked(-dsq.min(1)),
        area=ranked(area),
        mix=ranked(mix),
        spread=uniform,
        center=np.broadcast_to(center, area.shape),
    )
    priority.update(donor=priority["area"][alt], flip=783 - priority["area"], mixdonor=priority["mix"][alt])
    return priority


def keep(order, count):
    mask = np.zeros((len(order), 784), bool)
    np.put_along_axis(mask, order[:, :count], True, 1)
    assert (mask.sum(1) == count).all()
    return mask.reshape(-1, 28, 28).repeat(2, 1).repeat(2, 2).reshape(-1, 3136)


def keys():
    return {"full": ("full", 784), **{f"{name}{n}": (name, n) for n in BUDGETS for name in POLICIES}}


CONTEXT_POLICIES = ("mix", "area", "spread", "center", "mixdonor")


def specs():
    out = {k: (*v, "only") for k, v in keys().items()}
    for policy in CONTEXT_POLICIES:
        out[policy + "343"] = policy, 343, "only"
        for kind in ("sample", "pool"):
            out[policy + "196" + kind] = policy, 196, kind
    return out


def auxiliary(indices, kind):
    """Indices of the absolute positions to append after the selected 2x2 cells."""
    if kind == "only":
        return None
    assert kind in ("sample", "pool") and indices.shape[1] == 784
    rows = np.arange(len(indices))[:, None]
    groups = np.arange(3136).reshape(28, 2, 28, 2).transpose(0, 2, 1, 3).reshape(784, 4)
    complement = np.ones((len(indices), 3136), bool)
    complement[rows, indices] = False
    used = complement[:, groups]
    np.testing.assert_array_equal(used.all(-1), used.any(-1))
    ids = np.where(used[:, :, 0])[1].reshape(len(indices), 588)
    if kind == "sample":
        # Mirror the sub-patch phase in adjacent cells on each axis.
        return groups[ids, 2 * ((ids // 28) % 2) + ids % 2][:, :, None]
    return groups[ids]
