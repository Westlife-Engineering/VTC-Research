"""R142. Offline matched interventions on a fixed R layout, in original row order."""
import math

import numpy as np
import torch


def _sequence(x):
    if isinstance(x, torch.Tensor):
        if x.device.type != "cpu":
            raise ValueError("indices must be on the host")
        x = x.tolist()
    if not isinstance(x, (list, tuple, range, np.ndarray)) or (
            isinstance(x, np.ndarray) and x.ndim == 0):
        raise ValueError("expected an ordered index sequence")
    return list(x)


def _inputs(q, carrier, pairs, ids):
    for x in (q, carrier):
        if (not isinstance(x, torch.Tensor) or x.device.type != "cpu"
                or x.dtype != torch.bfloat16 or x.layout != torch.strided
                or x.ndim != 2 or not 0 < x.shape[0] <= 576
                or not 0 < x.shape[1] <= 3584 or x.shape != q.shape
                or not torch.isfinite(x).all()):
            raise ValueError("expected two finite CPU BF16 row matrices of equal shape")
    n = q.shape[0]

    def index(i):
        if (isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                or not 0 <= i < n):
            raise ValueError("invalid raster row")
        return int(i)

    ids = [index(i) for i in _sequence(ids)]
    if not ids or ids != sorted(set(ids)) or (n == 576 and len(ids) != 192):
        raise ValueError("expected the frozen R selection in increasing raster order")
    checked = []
    used = set()
    for pair in _sequence(pairs):
        t, c = map(index, _sequence(pair))
        if t == c or t in used or c in used or (t in ids) != (c in ids):
            raise ValueError("pairs must be disjoint and in the same R stratum")
        used.update((t, c))
        checked.append((t, c))
    return q.detach(), carrier.detach(), checked, ids


def _squared(rows):
    return np.array([math.fsum(v.tolist()) for v in np.square(rows)], dtype=np.float64)


def make(q, carrier, pairs, ids):
    """Build four independent full matrices. Count the common radius once per active pair."""
    q, carrier, pairs, ids = _inputs(q, carrier, pairs, ids)
    anchors = {a: q.clone() for a in "TtCc"}
    energy = dict.fromkeys(anchors, 0.)
    errors = dict.fromkeys(anchors, 0.)
    idx = np.asarray(pairs, np.int64).reshape(-1, 2)
    keep = np.zeros(len(q), bool)
    keep[ids] = True
    idx = idx[keep[idx[:, 0]]]
    energy["nominal"] = 0.
    if not len(idx):
        return anchors, energy, errors

    # Flatten in t0,c0,t1,c1,... order. Never pool radius across pairs.
    ix = torch.from_numpy(idx.ravel())
    base = q.index_select(0, ix).double().numpy()
    delta = carrier.index_select(0, ix).double().numpy() - base
    source = _squared(delta).reshape(-1, 2)
    radius2 = source.min(axis=1)
    energy["nominal"] = math.fsum(radius2.tolist())
    active = radius2 > 0
    if not active.any():
        return anchors, energy, errors

    # Skip zero radii even in mixed batches to preserve signed zero bit patterns.
    r = radius2[active]
    for side, names in enumerate(("Tt", "Cc")):
        dest = torch.from_numpy(idx[active, side])
        original = base[side::2][active]
        scale = [math.sqrt(float(v) / float(e))
                 for v, e in zip(r, source[active, side], strict=True)]
        step = np.multiply(delta[side::2][active], np.asarray(scale)[:, None])
        for a, op in zip(names, (np.add, np.subtract), strict=True):
            candidate = op(original, step)
            placed = torch.from_numpy(candidate).float().bfloat16()
            if not torch.isfinite(placed).all():
                raise ValueError("anchor exceeds finite BF16 range")
            anchors[a].index_copy_(0, dest, placed)
            actual = _squared(anchors[a].index_select(0, dest).double().numpy() - original)
            energy[a] = math.fsum(actual.tolist())
            errors[a] = float((np.abs(actual - r) / r).max())
    return anchors, energy, errors


def rebuild(q, carrier, pairs, ids):
    """Independent scalar oracle. Traverse the frozen layout, then reread the stored rows."""
    q, carrier, pairs, ids = _inputs(q, carrier, pairs, ids)
    anchors = {a: q.clone() for a in "TtCc"}
    actual = {a: [] for a in anchors}
    errors = dict.fromkeys(anchors, 0.)
    nominal = []
    partners = {t: c for t, c in pairs}
    for t in ids:
        if t not in partners:
            continue
        c = partners[t]
        original = [q[t].tolist(), q[c].tolist()]
        directions, lengths = [], []
        for i, row in zip((t, c), original, strict=True):
            diff = [b - x for b, x in zip(carrier[i].tolist(), row, strict=True)]
            directions.append(diff)
            lengths.append(math.fsum(d * d for d in diff))
        radius2 = min(lengths)
        nominal.append(radius2)
        for a, side, row_id in (("T", 0, t), ("C", 1, c), ("t", 0, t), ("c", 1, c)):
            row = original[side]
            if radius2:
                factor = math.sqrt(radius2 / lengths[side])
                values = []
                for x, d in zip(row, directions[side], strict=True):
                    change = factor * d
                    values.append(x + change if a.isupper() else x - change)
                fp64 = torch.tensor(values, dtype=torch.float64, device="cpu")
                bf16 = fp64.to(torch.float32).to(torch.bfloat16)
                if not torch.isfinite(bf16).all():
                    raise ValueError("anchor exceeds finite BF16 range")
                anchors[a][row_id].copy_(bf16)
            placed = anchors[a][row_id].tolist()
            dist = math.fsum((z - x) * (z - x) for z, x in zip(placed, row, strict=True))
            actual[a].append(dist)
            if radius2:
                errors[a] = max(errors[a], abs(dist - radius2) / radius2)
            elif dist != 0:
                raise AssertionError("zero dose changed a row")
    energy = {a: math.fsum(values) for a, values in actual.items()}
    energy["nominal"] = math.fsum(nominal)
    return anchors, energy, errors
