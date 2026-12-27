"""Y10. Cross-condition repeatability; distinguish fixed geometry from a moved frame."""

import numpy as np

from common import OUT, parent_file, read_jsonl, save, sha
from scorecard import read, parents, table
from susceptibility.learning import load, margin, centered
from susceptibility.allocate import half, bootstrap
from susceptibility.outcomes import MODELS, NAMES, scores
from susceptibility.design import GROUPS


def read_cases(run, d, ix):
    config = read(run, "design.json")
    records = read_jsonl(parent_file(run, "records.jsonl"))
    prior = [d.rows[i * 8 + j] for i in ix for j in range(8)]
    for r, p in zip(records, prior, strict=True):
        assert (r["id"], r["site"], r["original"]["hashes"]) == (p["id"], p["site"], p["hashes"])
    out = []
    for idx, side in enumerate(config["sides"]):
        maps = np.load(parent_file(run, f"maps{side}.npy"))
        array = []
        for z, r in zip(maps, records, strict=True):
            assert sha(z.tobytes()) == r["hashes"][idx]
            array.append(
                [
                    scores(q[:, None, :].repeat(3, 1), pt, side // 28)
                    for q, pt in zip(z, r["centers"], strict=True)
                ]
            )
        out.append(np.array(array))
    v = np.stack(out, 2).reshape(len(ix), 8, 3, 2, 3, len(NAMES))
    m = MODELS.index(config["model"])
    for k, t in enumerate((0, 2)):
        for name in ("local", "area", "image", "peak2", "mean"):
            h = NAMES.index(name)
            assert np.array_equal(v[:, :, 2, k, 0, h], d.arr[ix, :, m, t, 0, h])
    return {label: v[:, :, k] for k, label in enumerate(config["cases"])}


def agreement(base, val, bs):
    x, y = centered(base), centered(val)
    a = half(base) - 0.5
    u = half(val) - 0.5

    def correlation(index):
        p, q = x[index], y[index]
        return (p * q).sum((1, 2)) / np.sqrt((p * p).sum((1, 2)) * (q * q).sum((1, 2)))

    ci = np.quantile(correlation(bs), [0.025, 0.975])
    return dict(
        pearson=correlation(np.arange(len(x))[None])[0],
        pearson_lo=ci[0],
        pearson_hi=ci[1],
        overlap=float(((a + 0.5) * (u + 0.5)).sum(1).mean()),
        change=float(val.mean()),
        oracle=float((u * val).mean()),
        positive=int((val > 0).sum()),
        same_sign=int(((base > 0) == (val > 0)).sum()),
    )


def main():
    source, allocation, atlas, *runs = parents()
    d = load(source)
    idx = np.flatnonzero((d.group == "seen") & (d.split == "same"))
    assert len(idx) == 16
    bs = bootstrap(d.product[idx])
    index = {read(r)["model"]: r for r in runs}
    assert len(index) == len(runs) == 2
    rows, controls = [], []
    out = {}
    for m, model in enumerate(MODELS):
        cases = read_cases(index[model], d, idx)
        for group in GROUPS:
            ix = np.flatnonzero((d.group == group) & (d.split == "same"))
            assert np.array_equal(d.ids[idx], d.ids[ix])
            cases[group] = d.arr[ix, :, m][:, :, [0, 2], :3]
        with np.load(parent_file(allocation, "predictions.npz")) as a:
            w = {k: half(a[model + ".total." + k][idx]) for k in ("clean", "ref", "geometry", "normal_risk")}
        with np.load(parent_file(atlas, "atlas.npz")) as a:
            w["history"] = half(a[model + ".total.own_address"][idx])
        for head in ("local", "area", "image"):
            h = NAMES.index(head)
            baseline = margin(cases["seen"][:, :, :, :, h])
            base = baseline[:, :, 1] - baseline[:, :, 0]
            out[model + "." + head + ".original"] = base
            w["prior_oracle"] = half(base)
            for name, z in cases.items():
                raw = margin(z[:, :, :, :, h])
                val = raw[:, :, 1] - raw[:, :, 0]
                out[model + "." + head + "." + name] = val
                wins = (raw[:, :, 1] > 0).astype(float) - (raw[:, :, 0] > 0)
                rows.append(dict(model=model, case=name, head=head, **agreement(base, val, bs)))
                for k, weights in w.items():
                    gross = ((weights - 0.5) * val).mean(1)
                    lower, upper = np.quantile(gross[bs].mean(1), [0.025, 0.975])
                    controls.append(
                        dict(
                            model=model,
                            case=name,
                            head=head,
                            arm=k,
                            gain=gross.mean(),
                            lower=lower,
                            upper=upper,
                            gain_win=float(((weights - 0.5) * wins).sum()),
                        )
                    )
    table("agreement.csv", rows)
    table("fixed.csv", controls)
    np.savez(OUT / "paired.npz", **out)
    save("summary.json", dict(index=index, ids=d.ids[idx].tolist(), n=len(idx), bootstrap=5000))


if __name__ == "__main__":
    main()
