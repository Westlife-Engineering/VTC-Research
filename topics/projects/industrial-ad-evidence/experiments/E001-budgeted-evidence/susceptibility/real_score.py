"""Y12. Post-freeze audit of nominal-site preferences on real visible micro defects."""

import numpy as np

from common import save, parent_file, sha
from evidence.verify import groups, mask_pixels
from scorecard import read, parents, table
from susceptibility.allocate import bootstrap
from susceptibility.design import ALL, center
from susceptibility.outcomes import MODELS, CHANGES
from susceptibility.real import FIELDS


def windows(r):
    assert r["role"] == "dev" and r["label"] and r["tiny"]
    y, x = mask_pixels(r["mask_path"], r["mask_sha256"])
    assert len(x) == r["mask_pixels"] and 0 < 400 * len(x) < 1024**2
    n = []
    for g in FIELDS:
        for site in range(8):
            cy, cx = center(site, g)
            n.append(int(((x >= cx - 72) & (x < cx + 72) & (y >= cy - 72) & (y < cy + 72)).sum()))
    assert sum(n) <= len(x)
    counts = np.reshape(n, (2, 8))
    where = (counts == counts.max()) & (counts > 0)
    return counts, where.astype(float) / max(1, int(where.sum()))


def summarize(d, mask, w, bs, prod):
    # Split selection advantage into a location-frequency effect and covariance
    # inside each product/checkerboard. Ignored support contributes exact zero.
    location = ((w - 0.5) * mask * d).sum((1, 2))
    true_count = max(mask.sum(), 1)
    deployed = float((w * mask * d).sum() / len(w))
    # Exact identity at observed distribution; reduce every bootstrap by stratum.
    coverage = 0
    boot_coverage = np.zeros(len(bs))
    for p in np.unique(prod):
        ix = np.flatnonzero(prod == p)
        mass = mask[ix]
        freq = mass.sum((0, 2))
        centered = (mass * (w[ix] - 0.5)).sum((0, 2)) / np.maximum(freq, 1e-12)
        coverage += float((centered * (mass * d[ix]).sum((0, 2))).sum() / len(w))
        indices = bs[:, prod[bs[0]] == p]
        assert (prod[indices] == p).all()
        for field in (0, 1):
            denominator = mass[:, field].sum(1)
            centered = (mass[:, field] * (w[ix, field] - 0.5)).sum(1)
            sums = (mass[:, field] * d[ix, field]).sum(1)
            y = np.searchsorted(ix, indices)
            boot_coverage += (
                centered[y].sum(1) * sums[y].sum(1) / np.maximum(denominator[y].sum(1), 1e-12) / len(w)
            )
    raw = location[bs].mean(1)
    lower, upper = np.quantile(raw, [0.025, 0.975])
    cov_lo, cov_hi = np.quantile(raw - boot_coverage, [0.025, 0.975])
    return dict(
        n=len(w),
        covered=float(mask.sum()),
        taken=float((w * mask).sum()),
        conditional=float((d * mask).sum() / true_count),
        selected=deployed,
        gain=float(location.mean()),
        lo=lower,
        hi=upper,
        coverage=coverage,
        cov=float(location.mean() - coverage),
        cov_lo=cov_lo,
        cov_hi=cov_hi,
        positive=int((location > 0).sum()),
        negative=int((location < 0).sum()),
    )


def main():
    source = parents()[0]
    cfg = read(source)
    assert cfg["products"] == list(ALL)
    rows, details, locs = [], [], []
    pools = []
    for p in ALL:
        seq, h, g, refs = groups(p)
        ids = [r["id"] for r in seq]
        assert ids == cfg["index"][p]["ids"]
        with np.load(parent_file(source, p + ".npz")) as f:
            pred = {k: f[k] for k in f.files}
        assert all(sha(v.tobytes()) == cfg["index"][p]["hashes"][k] for k, v in pred.items())
        ix = g["pos"][g["tiny"][g["pos"]]]
        q = pred.pop("raw")
        masks = []
        for j in ix:
            counts, mask = windows(seq[j])
            masks.append(mask)
            locs.append(
                dict(
                    product=p,
                    id=ids[j],
                    in_scope=int(counts.max() > 0),
                    ties=int((mask > 0).sum()),
                    pixels=int(counts.sum()),
                    size=int(seq[j]["mask_pixels"]),
                    max_overlap=int(counts.max()),
                )
            )
        masks = np.stack(masks)
        delta = {}
        for m, model in enumerate(MODELS):
            x = q[:, m]
            fit = x[:16]
            pos = x[ix]
            neg = x[g["neg"]]
            rank = (pos[:, None] > neg[None]).mean(1) + 0.5 * (pos[:, None] == neg[None]).mean(1)
            arms = dict(
                raw=pos - fit.mean(0),
                z=(pos - fit.mean(0)) / fit.std(0),
                rank=rank,
                alarm=(pos > fit.max(0)).astype(float),
            )
            for a, b, name in CHANGES:
                for k, v in arms.items():
                    delta[model, name, k] = v[:, b] - v[:, a]
        weights = {k: (v[ix] if v.ndim == 3 else np.broadcast_to(v, masks.shape)) for k, v in pred.items()}
        pools.append((p, [ids[j] for j in ix], masks, delta, weights))
    assert len(locs) == 213
    table("support.csv", locs)
    for scope, parts in [("all", pools), ("same", pools[:4]), ("transfer", pools[4:])]:
        labels = np.concatenate([np.repeat(p, len(ids)) for p, ids, *_ in parts])
        mask = np.concatenate([t[2] for t in parts])
        bs = bootstrap(labels)
        for model, name, k in parts[0][3]:
            d = np.concatenate([t[3][model, name, k] for t in parts])
            for arm in ("ref", "geometry", "fit_stats", "first", "first_z", "floor"):
                w = np.concatenate([t[4][".".join((model, name, arm))] for t in parts])
                row = dict(scope=scope, model=model, contrast=name, label=k, arm=arm)
                rows.append(dict(**row, **summarize(d, mask, w, bs, labels)))
                if scope == "all" and k == "raw":
                    ids = [v for t in parts for v in t[1]]
                    for i, rid in enumerate(ids):
                        details.append(
                            dict(
                                **row,
                                product=labels[i],
                                id=rid,
                                covered=float(mask[i].sum()),
                                chosen=float((mask[i] * w[i]).sum()),
                                target=float((mask[i] * d[i]).sum()),
                                increment=float((mask[i] * d[i] * (w[i] - 0.5)).sum())
                            )
                        )
    table("measures.csv", rows)
    table("details.csv", details)
    save(
        "summary.json",
        dict(
            n=len(locs),
            covered=sum(v["in_scope"] for v in locs),
            ties=sum(v["ties"] > 1 for v in locs),
            per_product={p: dict(n=len(ids), covered=float(mask.sum())) for p, ids, mask, *_ in pools},
            bootstrap=5000,
            source=source,
        ),
    )


if __name__ == "__main__":
    main()
