"""Independent fixed-peak and reselected readouts of the switch penalty in both directions."""

import numpy as np
from common import OUT, parent_file, save, expired
from contrast.score import P
from evidence.verify import groups
from peakspace.peaks import select
from scorecard import read, parents, table
from witnesses.expanded import cube
from jointref.match import views, wrong, mapping


def compute(p, primary, replace):
    meta = read(primary)
    small = meta["low"]
    n = 56
    m = small // 14
    idx = mapping(m, n)
    rows, h, g, refs = groups(p)
    a = cube(meta["low_job"], p, rows + h, refs)
    b = cube(meta["high_job"], p, rows + h, refs)
    products = []
    cache = {}
    records = []
    for job in (primary, replace):
        z = read(job, p + ".json")
        assert z["ids"] == [r["id"] for r in rows + h] and z["low"] == small
        with np.load(parent_file(job, p + ".npz")) as f:
            old = {k: f[k] for k in f}
        for start, stop in z["groups"]:
            products.append((start, stop))
            prefix = f"{start}_{stop}."
            arr = {}
            scale = old[prefix + "low.raw"][:16].std() / old[prefix + "high.raw"][:16].std()
            for lo in range(0, len(a), 16):
                expired()
                j = slice(lo, lo + 16)
                x = np.take(a[j, start:stop], idx, axis=-1)
                y = np.ascontiguousarray(b[j, start:stop])
                f, c = views(x, y)
                u, v = views(x.astype(float), y.astype(float) * scale)
                wrong_field = wrong(x, y, 1)
                dr = wrong_field - f
                density = wrong(y, y, 1) - y.min(1)
                off = np.roll((c - f).reshape(-1, n, n), n // 2, axis=2).reshape(len(x), n * n)
                for key, field in dict(
                    free=f,
                    same=c,
                    anti=2 * f.astype(float) - c,
                    wrong1=wrong_field,
                    anti_wrong=f.astype(float) - dr,
                    anti_density=f.astype(float) - density,
                    anti_shift=f.astype(float) - off,
                    free_z=u,
                    same_z=v,
                    anti_z=2 * u - v,
                ).items():
                    if key not in arr:
                        arr[key] = np.empty((len(a), n * n), field.dtype)
                    arr[key][j] = field

            def store(key, raw, loc):
                cache[prefix + key + ".raw"] = raw
                cache[prefix + key + ".ix"] = loc

            for name in ("high", "late", "late_z"):
                store(name, old[prefix + name + ".raw"], old[prefix + name + ".ix"])
            for key, v in arr.items():
                pk = select(v, n, "far32")
                if key in ("free", "same", "free_z", "same_z"):
                    np.testing.assert_array_equal(pk.score, old[prefix + key + ".raw"])
                    np.testing.assert_array_equal(pk.positions, old[prefix + key + ".ix"])
                if key == "wrong1":
                    # Keep exact old values for the positive matched control if float cancellation occurs.
                    pk0 = old[prefix + key + ".ix"]
                    pk1 = old[prefix + key + ".raw"]
                    np.testing.assert_allclose(pk.score, pk1, atol=1.0e-7, rtol=0)
                    store(key, pk1, pk0)
                else:
                    store(key, pk.score, pk.positions.astype(np.uint16))
                base = "free_z" if key.endswith("_z") else "free"
                loc = old[prefix + base + ".ix"]
                fixed = np.take_along_axis(v, loc, axis=1).astype(float).mean(1)
                if key == base:
                    np.testing.assert_array_equal(fixed, pk.score)
                else:
                    store(key + ".fixed", fixed, loc)
            for suffix in ("", "_z"):
                free = cache[prefix + "free" + suffix + ".raw"]
                up = cache[prefix + "same" + suffix + ".fixed.raw"]
                down = cache[prefix + "anti" + suffix + ".fixed.raw"]
                np.testing.assert_allclose(free * 2, up + down, rtol=0, atol=1.0e-14)
            records.append(dict(product=p, low=small, start=start, stop=stop, scale=scale))
    np.savez_compressed(OUT / (p + ".npz"), **cache)
    save(
        p + ".json",
        dict(groups=products, low=small, ids=z["ids"], arms=[k[:-4] for k in cache if k.endswith(".raw")]),
    )
    print(p, small, flush=True)
    return records


def main():
    a, b = parents()[:2]
    assert read(a)["low"] == read(b)["low"]
    rows = [r for p in P for r in compute(p, a, b)]
    table("design.csv", rows)
    save("summary.json", dict(primary=a, groups=b, low=read(a)["low"], verified=True, mode="correction"))


if __name__ == "__main__":
    main()
