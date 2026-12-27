"""Y08. Location memory vs texture retrieval with synthetic labels on normal sources only."""

import numpy as np

from common import OUT, save
from scorecard import parents, table
from susceptibility.allocate import changes, half, effects, bootstrap
from susceptibility.design import GROUPS, center
from susceptibility.learning import load, structural
from susceptibility.outcomes import MODELS, CHANGES


def atlas_inputs(d, features):
    train = np.flatnonzero(d.split == "train")
    sites = np.array([center(i, "seen") for i in range(8)])
    ref = features["ref"]
    stats = ref[train].reshape(-1, ref.shape[-1])
    sd = stats.std(0)
    sd[sd < 1.0e-8] = 1
    patterns = ref / sd
    for i in np.flatnonzero(np.isin(d.split, ["same", "transfer"])):
        # Phase and shape changes retain their original unseen deployment address.
        field = d.group[i] if d.group[i] == "new" else "seen"
        points = np.array([center(j, field) for j in range(8)])
        distance = np.sum((points[:, None] - sites) ** 2, axis=-1)
        match = (distance == distance.min(axis=1, keepdims=True)).astype(float)
        match /= match.sum(1, keepdims=True)
        for own in (True, False):
            ix = train[(d.product[train] == d.product[i]) == own]
            # Orientation seeds use (base_i,site). Do not borrow the same orientation index.
            ix = ix[d.base[ix] != d.base[i]]
            if not len(ix):
                continue
            assert d.ids[i] not in set(d.ids[ix])
            classes = sorted(set(d.product[ix]))
            centers = np.stack([patterns[ix[d.product[ix] == p][0]] for p in classes]).reshape(
                -1, ref.shape[-1]
            )
            texture = np.sum((patterns[i, :, None] - centers[None]) ** 2, axis=-1)
            near = np.argsort(texture, axis=1, kind="stable")[:, : min(4, len(centers))]
            yield i, own, ix, classes, match, near


def main():
    d = load(parents()[0])
    features = structural(d)
    data = list(atlas_inputs(d, features))
    outputs = {}
    report = []
    for m, model in enumerate(MODELS):
        for a, b, name in CHANGES:
            values = changes(d, m, a, b)
            lo, hi = values["local"]
            delta = hi - lo
            rows = {}
            for i, own, ix, classes, match, near in data:
                teachers = np.stack([delta[ix[d.product[ix] == p]].mean(0) for p in classes])
                means = teachers.mean(0)
                sources = dict(
                    address=match @ means,
                    pair=means,
                    texture=teachers.reshape(-1)[near].mean(-1),
                    rotated=match @ means[::-1],
                )
                for k, x in sources.items():
                    key = ("own_" if own else "foreign_") + k
                    rows.setdefault(key, np.full(delta.shape, np.nan))[i] = x
            for arm, v in rows.items():
                outputs[".".join((model, name, arm))] = v
                for part in ("same", "transfer", "novel_angle"):
                    keep = (
                        d.split == part if part != "novel_angle" else (d.split == "transfer") & (d.base >= 10)
                    )
                    for g in GROUPS:
                        ix = np.flatnonzero((d.group == g) & keep)
                        if not len(ix) or np.isnan(v[ix]).all():
                            continue
                        assert np.isfinite(v[ix]).all()
                        row = dict(model=model, contrast=name, arm=arm, split=part, group=g, n=len(ix))
                        picks = half(np.nan_to_num(v))
                        row.update(effects(picks, values, ix, bootstrap(d.product[ix])))
                        report.append(row)
    table("atlas.csv", report)
    np.savez(OUT / "atlas.npz", **outputs)
    save(
        "summary.json",
        dict(
            rows=len(report),
            train=sorted(set(d.ids[d.split == "train"])),
            test=sorted(set(d.ids[np.isin(d.split, ["same", "transfer"])])),
            neighbors=4,
        ),
    )


if __name__ == "__main__":
    main()
