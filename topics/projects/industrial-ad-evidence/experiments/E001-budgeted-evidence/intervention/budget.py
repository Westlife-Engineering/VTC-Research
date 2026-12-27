"""DINO35c. Cross interchangeable donors and nested report supports."""
import sys
import torch
import numpy as np
from common import parent_file, save, sha, expired
from evidence.verify import groups
from fastpixels import device_rgb
from roles.data import load_rgb
from scorecard import parents, read, table
from intervention.measure import Runtime, check, positions, CUT, put, masks
from intervention.aligned import apply, stencil, match


def legal(ix, dy, dx):
    y, x = np.divmod(ix, 1024)
    return bool(((y + dy >= 0) & (y + dy < 1024) & (x + dx >= 0) & (x + dx < 1024)).all())


def run(p):
    asset, fixed, plan, prefix, prev = parents()[:5]
    assert read(prev)["product"] == p and read(prev)["parents"][:4] == parents()[:4]
    rows, h, _, refs = groups(p)
    dev = rows[16:]
    model = Runtime(asset, refs)
    inputs = {r["id"]: device_rgb(load_rgb(r)) for r in rows + h}
    base = {k: model(im) for k, im in inputs.items()}
    cfg, alarm, high, support = check(p, fixed, plan, rows, h, base)
    orders = positions(p, prefix, dev, alarm, support)
    with np.load(parent_file(prefix, p + ".npz")) as f:
        by_id = dict(zip(f["index"], f["order"][:, read(prefix)["keys"].index("circle")], strict=True))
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
        large = by_id[i].astype(int)
        np.testing.assert_array_equal(np.sort(large[:2048]), shapes["circle"])
        union = np.unique(np.concatenate([large, *shapes.values()]))
        picked, _ = match(inputs[a], bank, union, np.array([k != a for k in normal]))
        b, c = [(normal[j], y, x) for j, y, x, _, _ in picked]
        assert len({a, b[0], c[0]}) == 3
        m, sets = masks(r, orders[a])
        sets.update(small=np.sort(large[:512]), large=np.sort(large), outer=np.sort(large[2048:]))
        common = dict(product=p, id=a, positive=bool(r["label"]), tiny=bool(r["tiny"]), alarm=True,
                      high=bool(high[i]), cut=cfg["threshold"], size=len(m), distance=d, far=d > CUT,
                      inside=len(sets.get("inside", [])), gap=-1)
        info = dict(**common, chosen_b=b[0], chosen_c=c[0], by=b[1], bx=b[2], cy=c[1], cx=c[2],
                    ring_b=picked[0][3], ring_c=picked[1][3], zero_b=picked[0][4], zero_c=picked[1][4])
        cache = {}
        for name in ("small", "circle", "axis", "normal", "large", "large_soft", "outer",
                     "inside", "context", "missed", "mask"):
            soft = name.endswith("_soft")
            scope = name.removesuffix("_soft")
            if scope not in sets:
                continue
            ix = sets[scope]
            ok = all(legal(ix, v[1], v[2]) for v in (b, c))
            info[name + "_valid"] = ok
            if not ok:
                assert scope in ("mask", "missed")
                continue
            st = stencil(ix)
            sig = sha(ix.astype("<i4").tobytes())
            anchor = (a, 0, 0)
            for donor, left, right in (("first", b, c), ("second", c, b)):
                record = dict(**common, donor=donor, b=left[0], c=right[0], scope=name, area=len(ix),
                              hit=len(np.intersect1d(ix, m, assume_unique=True)), sig=sig)
                for key, src in zip("abc", (anchor, left, right), strict=True):
                    put(record, key, base[src[0]], cfg)
                for key, v, w in (("ab", anchor, left), ("ba", left, anchor),
                                  ("bc", left, right), ("cb", right, left)):
                    k = v, w, sig, soft
                    if k not in cache:
                        cache[k] = apply(model, inputs, base, v, w, st, soft)
                    res, stats = cache[k]
                    put(record, key, res, cfg)
                    record.update({key + "_" + t: val for t, val in stats.items()})
                log.append(record)
        progress.append(info)
        if len(progress) % 10 == 0:
            print(p, len(progress), model.count, flush=True)
    table("subjects.csv", progress)
    table("exchange.csv", log)
    save("summary.json", dict(product=p, parents=parents(), cases=len(progress), edits=len(log), calls=model.count,
        alarms=int(alarm.sum()), checked=len(base), peak=torch.cuda.max_memory_allocated(), config=cfg))


if __name__ == "__main__":
    with torch.inference_mode():
        run(sys.argv[1])
