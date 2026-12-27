"""DINO35b. Cross matched original-RGB donors, integer offset and internal feather."""
import sys
import csv
import numpy as np
import torch
from scipy.ndimage import maximum_filter, distance_transform_edt
from common import expired, parent_file, save, sha
from evidence.verify import groups
from fastpixels import device_rgb
from roles.data import load_rgb
from scorecard import read, parents, table
from intervention.measure import Runtime, check, positions, masks, CUT, put


def ring(ids):
    a = np.zeros((1024, 1024), bool)
    a.ravel()[ids] = True
    v = np.flatnonzero(maximum_filter(a, 21) & ~maximum_filter(a, 5))
    assert len(v) > 0
    return v[np.linspace(0, len(v) - 1, min(256, len(v)), dtype=int)]


def match(ref, normal, loc, ok):
    samples = ring(loc)
    y, x = np.divmod(np.r_[samples, loc], 1024)
    dy, dx = np.mgrid[-12:13, -12:13].reshape(2, -1)
    allowed = (dy >= -y.min()) & (dy < 1024 - y.max()) & (dx >= -x.min()) & (dx < 1024 - x.max())
    offsets = np.flatnonzero(allowed)
    d2 = dy**2 + dx**2
    offsets = offsets[np.argsort(d2[offsets], kind="stable")]
    assert dy[offsets[0]] == dx[offsets[0]] == 0
    ib = samples[None, :] + (dy[offsets] * 1024 + dx[offsets])[:, None]
    ii = torch.as_tensor(ib, device=normal.device)
    target = ref.view(-1, 3)[ii[0]].int()
    cost = []
    for batch in normal.split(10):
        norm = (batch[:, ii].int() - target).abs().sum((2, 3))
        cost.append(norm)
    error = torch.cat(cost).cpu().numpy() / (3 * len(samples))
    pos = error.argmin(1)
    best = np.where(ok, error[np.arange(len(ok)), pos], np.inf)
    picked = np.argsort(best, kind="stable")[:2]
    assert np.isfinite(best[picked]).all()
    return [(i, int(dy[offsets[pos[i]]]), int(dx[offsets[pos[i]]]), best[i],
             error[i, 0]) for i in picked], error[:, 0]


def stencil(ids):
    if not len(ids):
        return None
    y, x = np.divmod(ids, 1024)
    y0, x0 = y.min() - 1, x.min() - 1
    block = np.zeros((y.max() - y0 + 2, x.max() - x0 + 2), bool)
    block[y - y0, x - x0] = True
    w = np.minimum(1., distance_transform_edt(block)[y - y0, x - x0] / 4.)
    q = []
    for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        j = np.flatnonzero(~block[y - y0 + dy, x - x0 + dx])
        q.append((j, y[j] + dy, x[j] + dx))
    i, v, u = [np.concatenate(t) for t in zip(*q, strict=True)]
    return ids, w, i, v, u


def apply(model, rgb, base, target, source, st, soft):
    a, ya, xa = target
    b, yb, xb = source
    if st is None:
        return base[a], dict(changed=0, power=0, before=0., after=0.)
    ids, weights, owner, y, x = st
    dst = rgb[a].clone()
    flat = dst.view(-1, 3)
    ii = torch.as_tensor(ids + ya * 1024 + xa, device=dst.device)
    jj = torch.as_tensor(ids + yb * 1024 + xb, device=dst.device)
    back = flat[ii].int()
    patch = rgb[b].view(-1, 3)[jj].int()
    if soft:
        alpha = torch.as_tensor(weights[:, None], device=dst.device)
        patch = (back + alpha * (patch - back)).round().int()
    keep = (0 <= y + ya) & (y + ya < 1024) & (0 <= x + xa) & (x + xa < 1024)
    near = torch.as_tensor(owner[keep], device=dst.device)
    outside = torch.as_tensor((y[keep] + ya) * 1024 + x[keep] + xa, device=dst.device)
    fixed = flat[outside].int()
    before = (back[near] - fixed).abs().double().mean()
    after = (patch[near] - fixed).abs().double().mean()
    power = (back - patch).square().long().sum()
    changed = (back != patch).any(1).sum()
    flat[ii] = patch.byte()
    return model(dst), dict(changed=int(changed), power=int(power), before=float(before), after=float(after))


def run(p):
    asset, fixed, plan, prefix, prev = parents()[:5]
    assert p == read(prev)["product"] and read(prev)["parents"][:4] == parents()[:4]
    old = {r["id"]: r for r in csv.DictReader(parent_file(prev, "exchange.csv").open())
           if r["donor"] == "dev" and r["scope"] == "circle"}
    rows, h, group, refs = groups(p)
    dev = rows[16:]
    model = Runtime(asset, refs)
    inputs = {r["id"]: device_rgb(load_rgb(r)) for r in rows + h}
    base = {k: model(im) for k, im in inputs.items()}
    cfg, alarm, high, support = check(p, fixed, plan, rows, h, base)
    orders = positions(p, prefix, dev, alarm, support)
    assert set(old) == set(orders)
    normal = [r["id"] for r in dev if not r["label"]]
    bank = torch.stack([inputs[k].view(-1, 3) for k in normal])
    log = []
    progress = []
    for i, r in enumerate(dev):
        if not alarm[i]:
            continue
        expired()
        a = r["id"]
        d, shapes = orders[a]
        union = np.unique(np.concatenate(list(shapes.values())))
        picked, direct = match(inputs[a], bank, union, np.array([k != a for k in normal]))
        m, selections = masks(r, orders[a])
        b, c = [(normal[j], y, x) for j, y, x, _, _ in picked]
        assert len({a, b[0], c[0]}) == 3
        prev_b, prev_c = (old[a][k] for k in ("b", "c"))
        common = dict(product=p, id=a, positive=bool(r["label"]), tiny=bool(r["tiny"]), alarm=True,
                      high=bool(high[i]), cut=cfg["threshold"], size=len(m), distance=d, far=d > CUT,
                      inside=len(selections.get("inside", [])), gap=-1, donor="dev")
        progress.append(dict(**common, chosen_b=b[0], chosen_c=c[0], by=b[1], bx=b[2], cy=c[1], cx=c[2],
                             ring_b=picked[0][3], ring_c=picked[1][3], zero_b=picked[0][4], zero_c=picked[1][4],
                             random_b=direct[normal.index(prev_b)], random_c=direct[normal.index(prev_c)]))
        cache = {}
        for name in ("circle", "axis", "normal", "inside", "context"):
            if name not in selections:
                continue
            ix = selections[name]
            st = stencil(ix)
            sig = sha(ix.astype("<i4").tobytes())
            schemes = [(name, b, c, False), (name + "_soft", b, c, True)]
            if name == "circle":
                schemes.extend([("zero", (b[0], 0, 0), (c[0], 0, 0), False),
                                ("random", (prev_b, 0, 0), (prev_c, 0, 0), False),
                                ("random_soft", (prev_b, 0, 0), (prev_c, 0, 0), True)])
            for tag, left, right, soft in schemes:
                record = dict(**common, b=left[0], c=right[0], scope=tag, area=len(ix),
                              hit=len(np.intersect1d(ix, m, assume_unique=True)), sig=sig)
                anchor = (a, 0, 0)
                for key, src in zip("abc", (anchor, left, right), strict=True):
                    put(record, key, base[src[0]], cfg)
                for key, v, w in (("ab", anchor, left), ("ba", left, anchor),
                                  ("bc", left, right), ("cb", right, left)):
                    cache_key = (v, w, sig, soft)
                    if cache_key not in cache:
                        cache[cache_key] = apply(model, inputs, base, v, w, st, soft)
                    res, stats = cache[cache_key]
                    put(record, key, res, cfg)
                    record.update({key + "_" + k: val for k, val in stats.items()})
                    if tag == "random":
                        assert abs(record[key + "_score"] - float(old[a][key + "_score"])) < 1.e-9
                        assert int(old[a][key + "_power"]) == stats["power"]
                log.append(record)
        if len(progress) % 10 == 0:
            print(p, len(progress), model.count, flush=True)
    table("subjects.csv", progress)
    table("exchange.csv", log)
    save("summary.json", dict(product=p, parents=parents(), cases=len(progress), edits=len(log), calls=model.count,
        alarms=int(alarm.sum()), checked=len(base), peak=torch.cuda.max_memory_allocated(), config=cfg))


if __name__ == "__main__":
    with torch.inference_mode():
        run(sys.argv[1])
