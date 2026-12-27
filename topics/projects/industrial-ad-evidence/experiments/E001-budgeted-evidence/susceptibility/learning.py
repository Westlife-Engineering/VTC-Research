"""Y04. Fit normal-only selectors on disjoint workpieces; no labels from synthetic tests."""

from types import SimpleNamespace

import numpy as np
from common import OUT, save, sha, parent_file, read_jsonl
from scorecard import parents, read, table
from susceptibility.design import ALL
from susceptibility.outcomes import MODELS, CHANGES, NAMES

ALPHAS = (1.0, 32.0, 1024.0)
LEARNED = ("geometry", "ref", "clean", "joint", "fit_stats", "normal_risk", "visible_risk", "first_J")
TARGETS = ("local", "win", "image")


def margin(values):
    """Expected shape [...,3] for base, defect, compact."""
    assert values.shape[-1] == 3
    return values[..., 1] - np.maximum(values[..., 0], values[..., 2])


def load(run):
    cfg = read(run)
    assert not cfg["pilot"] and cfg["heads"] == list(NAMES)
    rows = read_jsonl(parent_file(run, "items.jsonl"))
    z = np.load(parent_file(run, "values.npy"))
    assert z.shape == (len(rows), 2, 3, 5, len(NAMES)) and sha(z.tobytes()) == cfg["sha"]
    risks = np.load(parent_file(run, "risk.npy"))
    assert risks.shape == (len(z), 2, 3, 3, 8)
    assert np.array_equal(risks[np.arange(len(z)), :, :, :, np.arange(len(z)) % 8], z[:, :, :, :3, 0])
    obs = rows[::8]
    for t, r in enumerate(rows):
        assert r["site"] == t % 8
        assert all(r[k] == obs[t // 8][k] for k in ("product", "id", "group", "split", "base_i"))

    def key(name):
        return np.asarray([r[name] for r in obs])

    order = {(r["id"], r["group"]): i for i, r in enumerate(obs)}
    assert len(order) == len(obs)
    fixed = np.array([order[r["id"], "new" if r["group"] == "new" else "seen"] for r in obs])
    arr = z.reshape(len(obs), 8, *z.shape[1:])
    rr = risks.reshape(len(obs), 8, *risks.shape[1:])
    return SimpleNamespace(
        arr=arr,
        risks=rr,
        rows=rows,
        raw=run,
        cfg=cfg,
        ids=key("id"),
        base=key("base_i"),
        group=key("group"),
        product=key("product"),
        split=key("split"),
        fixed=fixed,
    )


def structural(d):
    run = d.cfg["features"]
    f = read(run)
    p = np.array([ALL.index(k) for k in d.product])
    for r in d.rows:
        assert f["index"][r["product"]]["base"][r["base_i"]] == r["id"]
    with np.load(parent_file(run, "inputs.npz")) as arrays:
        for k in ("where", "clean", "bank"):
            assert sha(arrays[k].tobytes()) == f["hashes"][k]
        # The shift condition still receives the *same* candidate features.
        i = (d.group == "new").astype(int) * 2
        ref = arrays["bank"]
        prior = np.concatenate([ref.mean(1), ref.std(1)], axis=-1)[p, i]
        clean = arrays["clean"][p, d.base, i]
        geo = arrays["where"][p, i]
        centered = np.array([f["axes"].index(k if k != "arc" else "seen") for k in d.group])
        updated = arrays["clean"][p, d.base, centered]
    return dict(
        geometry=geo,
        ref=prior,
        clean=clean,
        joint=np.concatenate((geo, prior, clean), -1),
        new_center=updated,
    )


def features(d, raw, m, a):
    x = d.arr[:, :, m]
    fixed = x[d.fixed]
    return {
        **raw,
        "fit_stats": fixed[:, :, :, 3:, 0].reshape(len(x), 8, -1),
        "normal_risk": fixed[:, :, a, 0, :],
        # These last two are deliberately *not* prospective.
        "visible_risk": x[:, :, a, 1, :],
        "first_J": margin(x[:, :, a, :3, :].swapaxes(-1, -2)),
    }


def utility(d, m, k):
    x = d.arr[:, :, m]
    if k == "win":
        return (margin(x[:, :, :, :3, 0]) > 0).astype(float)
    i = NAMES.index(k)
    return margin(x[:, :, :, :3, i])


def centered(x):
    return x - x.mean(axis=1, keepdims=True)


def ridge(x, y, train, choose, center=True):
    if center:
        x, y = centered(x), centered(y)
    a = x[train].reshape(-1, x.shape[-1])
    t = y[train].ravel()
    mu = a.mean(0)
    sd = a.std(0)
    sd[sd < 1e-9] = 1
    q = (a - mu) / sd
    offset = float(t.mean())
    gram = q.T @ q
    v = q.T @ (t - offset)
    choices = []
    for l2 in ALPHAS:
        w = np.linalg.solve(gram + l2 * np.eye(len(mu)), v)
        pred = ((x[choose] - mu) / sd) @ w + offset
        mse = float(((pred - y[choose]) ** 2).mean())
        choices.append((mse, l2, w))
    mse, l2, w = min(choices, key=lambda r: r[0])
    return dict(
        mean=mu.tolist(),
        std=sd.tolist(),
        offset=offset,
        weights=w.tolist(),
        penalty=l2,
        choose_losses=[r[0] for r in choices],
        center=center,
    )


def predict(x, model):
    if model["center"]:
        x = centered(x)
    return ((x - model["mean"]) / model["std"]) @ model["weights"] + model["offset"]


def main():
    run = parents()[0]
    d = load(run)
    raw = structural(d)
    train = d.split == "train"
    choose = d.split == "choose"
    assert not (set(d.ids[train]) & set(d.ids[choose]))
    assert np.all(d.group[train | choose] == "seen")
    assert train.sum() == 5 * choose.sum() > 0
    selected = {}
    rows = []
    for m, model in enumerate(MODELS):
        for a, b, name in CHANGES:
            x = features(d, raw, m, a)
            for target in TARGETS:
                values = utility(d, m, target)
                increment = values[:, :, b] - values[:, :, a]
                for key in LEARNED:
                    params = ridge(x[key], increment, train, choose)
                    out = predict(x[key], params)
                    assert np.isfinite(out).all()
                    if key not in ("visible_risk", "first_J"):
                        assert np.array_equal(x[key], x[key][d.fixed])
                        assert np.allclose(out, out[d.fixed])
                    selected[".".join((model, name, target, key))] = params
                    rows.append(
                        dict(
                            model=model,
                            contrast=name,
                            target=target,
                            features=key,
                            penalty=params["penalty"],
                            mse=min(params["choose_losses"]),
                            mse_zero=float((centered(increment[choose]) ** 2).mean()),
                        )
                    )
            # A separate object-level regression of the unknown-location mean,
            # not a score computed at the injected site.
            v = utility(d, m, "image")
            change = (v[:, :, b] - v[:, :, a]).mean(1, keepdims=True)
            for key in ("ref", "clean", "normal_risk"):
                z = x[key]
                q = np.concatenate((z.mean(1), z.std(1)), axis=-1)[:, None, :]
                selected[".".join((model, name, "object", key))] = ridge(q, change, train, choose, False)
    save("models.json", selected)
    table("selection.csv", rows)
    save(
        "summary.json",
        dict(
            outcomes=run,
            train=d.ids[train].tolist(),
            choose=d.ids[choose].tolist(),
            products=sorted(set(d.product[train])),
            penalties=ALPHAS,
            solutions=len(selected),
            sha=sha((OUT / "models.json").read_bytes()),
        ),
    )


if __name__ == "__main__":
    main()
