"""DOSE4. Compare exact grouping interventions to physical moves on corresponding pixels."""

import numpy as np
from common import OUT, save, expired, parent_file
from dose.geometry import REGIONS
from dose.window_layers import ARMS, routing
from dose.probe import SITES, load, observe, flags, boot
from dose.transport import correspondence, transfer
from scorecard import parents, read, table


def labels(name):
    origin, perm, mask = routing(name)
    ids = origin[perm.reshape(36, 64) // 4]
    y, x = np.unravel_index(ids, (24, 24))
    delta = {"base": 0, "order": 0, "P": 1, "M": -1}[name]
    # Independent window memberships on original merger coordinates.
    n = np.arange(24)
    starts = np.arange(-8, 32, 4)
    ry = np.searchsorted(starts, n - delta, side="right")
    rx = np.searchsorted(starts, n + delta, side="right")
    label = ry[:, None] * 20 + rx
    true = label[y, x]
    np.testing.assert_array_equal(mask, true[:, :, None] == true[:, None, :])
    assert len(np.unique(ids)) == 576
    assert np.all(np.bincount(ids.ravel()) == 4)
    for part in np.unique(true):
        assert len(np.unique(np.where(true == part)[0])) == 1
    return label


def alignment():
    orig = labels("base")
    np.testing.assert_array_equal(orig, labels("order"))
    rows = []
    for sign, delta in (("P", 1), ("M", -1)):
        shifted = labels(sign)
        y, x = np.mgrid[:24, :24]
        overlap = (y - delta >= 0) & (y - delta < 24) & (x + delta >= 0) & (x + delta < 24)
        q, k = y[overlap], x[overlap]
        a = shifted[q, k]
        b = orig[q - delta, k + delta]
        np.testing.assert_array_equal(a[:, None] == a, b[:, None] == b)
        assert a.size == 529
        shared = np.array([(a == x).sum() for x in a])
        exact = shared == 16
        raw = np.array([((shifted == z).sum() == 16) for z in a])
        assert np.all(raw[exact])
        for row, col in REGIONS:
            iy, ix = (row * 24 // 1024, col * 24 // 1024)
            assert exact[(q == iy) & (k == ix)].item()
        rows.append(
            dict(
                sign=sign,
                overlap=a.size,
                same_window_neighbors_16=exact.sum(),
                different_win_neighbors=(~exact).sum(),
                exact_pair_memberships=a.size**2,
            )
        )
    return rows


def signal(h, j):
    y, x = [a * 48 // 1024 for a in REGIONS[j]]
    ids = (np.arange(y - 1, y + 2)[:, None] * 48 + np.arange(x - 1, x + 2)).ravel()
    z = h[16:, ids].astype(float).reshape(16, 49, 9)
    assert np.isfinite(z).all()
    return z[:, 1:].reshape(16, 4, 6, 2, 9)[:, j] - z[:, 0, None, None, :]


def describe(a, b, c):
    d = b - a
    e = c - a
    norm = np.linalg.norm(d) * np.linalg.norm(e)
    ref = np.abs(e).mean()
    mae = np.abs(c - b).mean()
    return dict(
        n=a.size,
        reference_mae=ref,
        drift=np.abs(d).mean(),
        residual=mae,
        improvement=(1.0 - mae / ref) if ref else None,
        cosine=(d * e).sum() / norm if norm else None,
        projection=(d * e).sum() / (e * e).sum() if ref else None,
    )


def central(maps, sign, src):
    inner = []
    for j in range(4):
        signals = {name: signal(x, j) for name, x in maps.items()}
        for name, values in signals.items():
            for dose, k in (("all", slice(None)), ("64", slice(4, 5)), ("128", slice(5, 6))):
                for key, m in (("arc", 0), ("compact", 1)):
                    args = [signals[q][:, k, m] for q in ("raw", name, "real")]
                    inner.append(
                        dict(
                            sign=sign,
                            domain="edit",
                            arm=name,
                            site=j,
                            dose=dose,
                            shape=key,
                            **describe(*args),
                        )
                    )
    for name in maps:
        for label, idx in (
            ("stats", np.arange(16)),
            ("unmodified", 16 + np.arange(16) * 49),
            ("arc", 16 + np.arange(16)[:, None] * 49 + np.arange(1, 49, 2)),
        ):
            args = [maps[q][np.ix_(idx.ravel(), src)].astype(float) for q in ("raw", name, "real")]
            inner.append(
                dict(
                    sign=sign, domain="overlap", arm=name, site=-1, dose="all", shape=label, **describe(*args)
                )
            )
    return inner


def compare(a, b, r):
    # a is raw output, b is intervention, r is raw-image physical translation.
    saved = ~a & b
    lost = a & ~b
    recover = ~a & r
    damage = a & ~r
    return dict(
        real_add=recover.sum(),
        real_lost=damage.sum(),
        common_add=(saved & recover).sum(),
        common_lost=(lost & damage).sum(),
        expected_add=saved.sum() * recover.sum() / max(1, (~a).sum()),
        expected_lost=lost.sum() * damage.sum() / max(1, a.sum()),
        matched_add=(saved.sum(0) * recover.sum(0) / np.maximum(1, (~a).sum(0))).sum(),
        matched_lost=(lost.sum(0) * damage.sum(0) / np.maximum(1, a.sum(0))).sum(),
        diff_real=(b ^ r).sum(),
        **boot(a, b),
    )


def main():
    jobs = {read(j)["arm"]: j for j in parents()[:-1]}
    source = parents()[-1]
    assert set(jobs) == set(ARMS)
    table("alignment.csv", alignment())
    originals = read(source)["jobs"]
    with np.load(parent_file(source, "responses.npz")) as prior:
        coords = prior["coords"]
        observe_cut = prior["raw.672.fit"].max()
    raw = originals["raw"]
    checks = []
    for key, job in jobs.items():
        st = read(job)
        assert st["reference"] == raw and tuple(st["layers"]) == ARMS[key]
        checks.append({k: st[k] for k in ("arm", "exact", "map_max", "map_mae", "fit_max")})
    table("numerics.csv", checks)
    values = []
    effect = []
    drift = []
    factorial = []
    saved = {}
    for sign in ("P", "M"):
        step = "cell" + sign
        src, dst = correspondence(step, 672)
        maps = {"raw": load(raw, 672)}
        for arm in ("mask", "order", "early", "late", "both"):
            maps[arm] = load(jobs[arm if arm in ("mask", "order") else arm + sign], 672)
        target = load(originals[step], 672)
        maps["real"] = transfer(target, dst, src)
        drift.extend(central(maps, sign, src))
        expired()
        for domain in ("full", "shared"):
            results = {}
            for arm, x in maps.items():
                if domain == "shared":
                    z = observe(transfer(x, src, src), 672, "raw", coords)
                elif arm == "real":
                    z = observe(target, 672, step, coords)
                else:
                    z = observe(x, 672, "raw", coords)
                results[arm] = z
                for k, v in z.items():
                    saved[f"{sign}.{domain}.{arm}.{k}"] = v
            for group, sites in SITES.items():
                for cut in ("fixed", "local"):
                    m = dict(sign=sign, domain=domain, group=group, cut=cut)
                    gates = {}
                    for arm, z in results.items():
                        t = observe_cut if cut == "fixed" else z["fit"].max()
                        h, row = flags(z, t, slice(None), sites)
                        gates[arm] = h
                        values.append(dict(**m, arm=arm, threshold=t, train_fp=(z["fit"] > t).sum(), **row))
                    for arm, h in gates.items():
                        effect.append(dict(**m, arm=arm, **compare(gates["raw"], h, gates["real"])))
                    h = {k: v.astype(int) for k, v in gates.items()}
                    inter = h["both"] - h["early"] - h["late"] + h["mask"]
                    rng = np.random.default_rng(1802)
                    a = inter.sum((1, 2))
                    lo, hi = np.quantile(a[rng.integers(0, 16, size=(8192, 16))].sum(1), [0.025, 0.975])
                    factorial.append(
                        dict(
                            **m,
                            baseline=h["mask"].sum(),
                            early=h["early"].sum(),
                            late=h["late"].sum(),
                            both=h["both"].sum(),
                            interaction=inter.sum(),
                            positive=(a > 0).sum(),
                            negative=(a < 0).sum(),
                            lo=lo,
                            hi=hi,
                        )
                    )
    np.savez_compressed(OUT / "gates.npz", **saved)
    table("levels.csv", values)
    table("effect.csv", effect)
    table("sensitivity.csv", drift)
    table("factorial.csv", factorial)
    save("summary.json", dict(jobs=jobs, source=source, verified=True, originals=originals, seed=1802))


if __name__ == "__main__":
    main()
