"""DINO26b4. Inputs and three feature families, separate synthetic and real roles."""

from itertools import combinations
import csv
import numpy as np
from common import OUT, expired, parent_file, save, sha
from contrast.score import P
from mapfusion.subpixel import SUB, move
from scorecard import read, parents, table
from subpatch.features import N, PENALTY, features, quantize, ridge
from subpatch.winners import labels

FAMILIES = "VHR"
MODELS = ("bias", "V", "H", "R", "VH", "VR", "HR", "VHR")
HAND = ("zero", "median", "warm", "abs_center", "grad_center")


def encode(z, mu, sd):
    ix, h, x = features(z, slice(0, 2), mu, sd)
    families = dict(
        V=x["values3"],
        H=np.hstack([x["normalized"], x["neighbors"], h["median"], h["warm"]]),
        R=np.hstack([h["grad_center"], h["abs_center"]]),
    )
    assert [v.shape[1] for v in families.values()] == [384, 22, 4]
    return ix, h, families


def load(job):
    cfg = read(job)
    assert not cfg["inactive"] and cfg["seed"] == 26115 and cfg["side"] == 280 and cfg["taps"] == [3, 9, 12]

    def unpack(name):
        with np.load(parent_file(job, name + ".npz")) as f:
            z = {k: f[k] for k in f}
        assert all(sha(a.tobytes()) == cfg[name][k]["digest"] for k, a in z.items())
        return encode(z, cfg["mu"], cfg["sd"])

    ix, hand, x = unpack("edited")
    sites, fixed, test = unpack("real")
    with np.load(parent_file(job, "truth.npz")) as f:
        rel, inside, part = labels(ix, f["index"], f["raster"])
    meta = list(csv.DictReader(parent_file(job, "metadata.csv").open()))
    assert len(meta) == 960 and ix.shape == (960, 2)
    for i, row in enumerate(meta):
        assert int(row["index"]) == i and int(row["base"]) == i // 60 and int(row["site"]) == (i // 3) % 20
        assert row["id"] == cfg["bases"][i // 60] and row["shape"] == cfg["shapes"][i % 3]
    get = lambda k, dt=float: np.repeat(np.array([dt(v[k]) for v in meta]), 2)
    center = np.stack([get("dy"), get("dx")], -1) * N / 1024.0
    expected = center - np.stack(np.divmod(ix.flatten(), N), -1) - 0.5
    np.testing.assert_allclose(rel, expected, atol=1.0e-12, rtol=0)
    dist = np.max(abs(rel), axis=-1)
    near = dist <= 1.5
    z = dict(
        near=near,
        boundary=dist == 1.5,
        contact=part > 0,
        rank=np.arange(len(rel)) % 2,
        base=get("base", int),
        shape=get("shape", str),
        area=get("area", int),
        site=get("site", int),
        strength=get("strength", int),
        phase=np.max(abs(center - np.floor(center) - 0.5), axis=1),
        rel=rel,
        tag=rel.clip(-0.5, 0.5),
    )
    templates = tuple((r["base"], r["site"], r["cy"], r["cx"], r["angle"], r["shape"]) for r in meta)
    return dict(
        job=job, cfg=cfg, templates=templates, ix=ix, sites=sites, hand=hand, fixed=fixed, x=x, test=test, z=z
    )


def datasets(root):
    cfg = read(root)
    prior = read(cfg["source"])
    data = {p: load(prior["index"][p]) for p in P}
    assert len({d["templates"] for d in data.values()}) == 1
    used = {i for d in data.values() for i in d["cfg"]["bases"]}
    assert len(used) == 96 and all(not used.intersection(d["cfg"]["ids"]) for d in data.values())
    return data


def matrix(x, key):
    keys = key if key != "bias" else ""
    if not keys:
        return np.empty((len(x["V"]), 0))
    return np.hstack([x[k] for k in keys])


def train(d, p, key, fold=None, drop=None, target=None):
    xs = []
    ys = []
    for q in P:
        if q in (p, drop):
            continue
        src = d[q]
        z = src["z"]
        sub = z["near"].copy()
        if fold is not None:
            sub &= z["base"] % 2 != fold
        xs.append(matrix(src["x"], key)[sub])
        ys.append(z["tag"][sub] if target is None else target(q, z, sub))
    x, y = np.concatenate(xs), np.concatenate(ys)
    if not x.shape[1]:
        return np.empty((0, y.shape[1])), y.mean(0), len(y)
    return (*ridge(x, y), len(y))


def convert(sites, v):
    return move(sites, N, quantize(v.reshape(-1, 2, 2)))


def predict_real(d, p, root):
    values = {k: d[p]["fixed"][k] for k in HAND}
    models = {}
    records = []
    for key in MODELS:
        b, c, n = train(d, p, key)
        models[key + ".weight"] = b
        models[key + ".bias"] = c
        values[key] = matrix(d[p]["test"], key) @ b + c
        records.append(dict(product=p, arm=key, n=n, dimension=len(b)))
    v = values["VHR"]
    values["away"] = -v
    values["turn"] = v[:, ::-1] * np.array([-1.0, 1.0])
    values["half.median"] = 0.5 * (v.clip(-0.5, 0.5) + values["median"].clip(-0.5, 0.5))
    loc = {k: convert(d[p]["sites"], x) for k, x in values.items()}
    with np.load(parent_file(root, p + ".pred.npz")) as pred, np.load(
        parent_file(root, p + ".models.npz")
    ) as source:
        np.testing.assert_array_equal(pred["sites"], d[p]["sites"])
        for key, name in (("VHR", "joined.near"), ("V", "values3.near"), ("half.median", "joined.near.half")):
            if key in MODELS:
                for suffix in (".weight", ".bias"):
                    np.testing.assert_array_equal(source[name + suffix], models[key + suffix])
            np.testing.assert_array_equal(pred[name + ".value"].reshape(-1, 2), values[key])
            np.testing.assert_array_equal(pred[name + ".ix"], loc[key])
    np.savez_compressed(
        OUT / (p + ".pred.npz"),
        sites=d[p]["sites"],
        **{k + ".value": x for k, x in values.items()},
        **{k + ".ix": x for k, x in loc.items()}
    )
    np.savez_compressed(OUT / (p + ".models.npz"), **models)
    return records


def main():
    root = parents()[0]
    data = datasets(root)
    inventory = []
    details = []
    for p, src in data.items():
        expired()
        z = src["z"]
        details.extend(predict_real(data, p, root))
        cfg = src["cfg"]
        arrays = {
            **z,
            **{"x." + k: v for k, v in src["x"].items()},
            **{"test." + k: v for k, v in src["test"].items()},
            **{"hand." + k: v for k, v in src["hand"].items()},
            "sites": src["sites"],
            "ix": src["ix"],
        }
        np.savez_compressed(OUT / (p + ".features.npz"), **arrays)
        inventory.append(
            dict(
                product=p,
                peaks=len(z["near"]),
                train=z["near"].sum(),
                boundary=z["boundary"].sum(),
                first=z["near"][::2].sum(),
                second=z["near"][1::2].sum(),
                real=len(src["sites"]),
            )
        )
        print(p, inventory[-1], flush=True)
    table("inputs.csv", inventory)
    table("models.csv", details)
    save(
        "summary.json",
        dict(
            source=root,
            index={p: d["job"] for p, d in data.items()},
            fixed=read(root)["fixed"],
            arms=MODELS,
            penalty=PENALTY,
            exact=True,
            taps=[3],
            shared_templates=960,
            template_seed=26115,
        ),
    )


def reload_data(job):
    answer = {}
    for p in P:
        with np.load(parent_file(job, p + ".features.npz")) as f:
            d = {k: f[k] for k in f}
        answer[p] = dict(
            sites=d["sites"],
            ix=d["ix"],
            z={k: v for k, v in d.items() if "." not in k},
            **{
                prefix: {k.split(".")[1]: v for k, v in d.items() if k.startswith(prefix + ".")}
                for prefix in ("x", "test", "hand")
            }
        )
    return answer


if __name__ == "__main__":
    main()
