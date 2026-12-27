"""Y05. Site allocation at fixed cost. All current-image controls are reported separately."""

import numpy as np
from common import OUT, parent_file, save, sha
from scorecard import parents, read, table
from susceptibility.design import GROUPS, SEED
from susceptibility.learning import load, structural, features, utility, predict, margin
from susceptibility.outcomes import CHANGES, MODELS, NAMES


def half(v):
    """Top half without any row-order advantage at the boundary."""
    n = v.shape[-1]
    assert n % 2 == 0
    boundary = np.sort(v, axis=-1)[..., n // 2, None]
    strict = v > boundary
    ties = v == boundary
    w = strict + ties * ((n / 2 - strict.sum(axis=-1, keepdims=True)) / ties.sum(axis=-1, keepdims=True))
    assert np.allclose(w.sum(-1), n / 2) and np.all((w >= 0) & (w <= 1))
    return w


def verify():
    source, trained = parents()[:2]
    d = load(source)
    design = read(trained)
    w = read(trained, "models.json")
    assert sha(parent_file(trained, "models.json").read_bytes()) == design["sha"]
    assert d.ids[d.split == "train"].tolist() == design["train"]
    assert d.ids[d.split == "choose"].tolist() == design["choose"]
    test = np.isin(d.split, ["same", "transfer"])
    assert not set(d.ids[test]) & set(design["train"] + design["choose"])
    return d, w, structural(d)


def policies(d, w, raw, m, model, a, b, name):
    x = features(d, raw, m, a)
    answers = {}
    for label in ("geometry", "ref", "clean", "joint", "fit_stats", "normal_risk", "visible_risk", "first_J"):
        answers[label] = predict(x[label], w[".".join((model, name, "local", label))])
    for key in ("clean", "ref"):
        answers[key + "_win"] = predict(x[key], w[".".join((model, name, "win", key))])
        answers[key + "_image"] = predict(x[key], w[".".join((model, name, "image", key))])
    answers["center_adapt"] = predict(x["new_center"], w[".".join((model, name, "local", "clean"))])
    answers["residual"] = x["clean"][:, :, 19]
    answers["rough"] = x["clean"][:, :, 5]
    score = d.arr[:, :, m, :, :, :]
    fixed = score[d.fixed]
    answers["first_normal"] = fixed[:, :, a, 0, 0]
    answers["first_edited"] = score[:, :, a, 1, 0]
    answers["fit_floor"] = fixed[:, :, a, 3, 0] - fixed[:, :, b, 3, 0]
    answers["own_floor"] = fixed[:, :, a, 0, 0] - fixed[:, :, b, 0, 0]
    answers["null"] = np.zeros_like(answers["residual"])
    for target in ("local", "image", "win"):
        y = utility(d, m, target)
        answers["oracle_" + target] = y[:, :, b] - y[:, :, a]
    for k in (
        "geometry",
        "ref",
        "clean",
        "joint",
        "fit_stats",
        "normal_risk",
        "first_normal",
        "fit_floor",
        "own_floor",
        "rough",
        "residual",
    ):
        assert np.allclose(answers[k], answers[k][d.fixed])
    return answers


def changes(d, m, a, b):
    score = d.arr[:, :, m]
    local = score[:, :, :, :3, 0]
    image = score[:, :, :, :3, NAMES.index("image")]
    all_scores = {
        "local": margin(local),
        "win": (margin(local) > 0).astype(float),
        "image": margin(image),
        "image_win": (margin(image) > 0).astype(float),
        "defect": local[:, :, :, 1] - local[:, :, :, 0],
        "nuisance": local[:, :, :, 2] - local[:, :, :, 0],
        "against_control": local[:, :, :, 1] - local[:, :, :, 2],
        "against_base_win": (local[:, :, :, 1] > local[:, :, :, 0]).astype(float),
        "fit_z": margin(local) / score[:, :, :, 4, 0],
    }
    for key in ("area", "peak2", "mean", "exact", "loose"):
        all_scores[key] = margin(score[:, :, :, :3, NAMES.index(key)])
    return {k: (v[:, :, a], v[:, :, b]) for k, v in all_scores.items()}


def bootstrap(labels):
    rng = np.random.default_rng(SEED)
    parts = []
    for label in sorted(set(labels)):
        ix = np.flatnonzero(labels == label)
        parts.append(rng.choice(ix, (5000, len(ix))))
    return np.concatenate(parts, 1)


def effects(weights, values, ix, boots):
    n = len(ix)
    z = {}
    for key, (lo, hi) in values.items():
        d = (hi - lo)[ix]
        uplift = ((weights[ix] - 0.5) * d).mean(1)
        avg = float(uplift.mean())
        z[key] = avg
        if key in ("local", "win", "image", "image_win", "area", "against_control"):
            lower, upper = np.quantile(uplift[boots].mean(1), [0.025, 0.975])
            z[key + "_lo"] = float(lower)
            z[key + "_hi"] = float(upper)
        if key in ("local", "win"):
            z[key + "_positive"] = int((uplift > 1.0e-12).sum())
            z[key + "_negative"] = int((uplift < -1.0e-12).sum())
            best = ((half(d) - 0.5) * d).mean()
            z[key + "_share"] = None if best <= 0 else float(avg / best)
            z[key + "_actual"] = float(avg + ((lo[ix] + hi[ix]) / 2).mean())
    return z


def main():
    d, w, raw = verify()
    rows, cores = [], []
    out = {}
    parts = {}
    for k in ("same", "transfer"):
        for g in GROUPS:
            ix = np.flatnonzero((d.group == g) & (d.split == k))
            if len(ix):
                assert len(set(d.ids[ix])) == len(ix)
                parts[k, g] = (ix, bootstrap(d.product[ix]))
    for m, model in enumerate(MODELS):
        for a, b, name in CHANGES:
            v = changes(d, m, a, b)
            for key, prediction in policies(d, w, raw, m, model, a, b, name).items():
                log = model + "." + name + "." + key
                out[log] = prediction
                weights = half(prediction)
                for (part, g), (ix, boot) in parts.items():
                    row = dict(model=model, contrast=name, arm=key, split=part, group=g, n=len(ix))
                    rows.append(dict(**row, **effects(weights, v, ix, boot)))
                    if key in (
                        "clean",
                        "ref",
                        "joint",
                        "geometry",
                        "fit_stats",
                        "normal_risk",
                        "visible_risk",
                        "first_edited",
                        "oracle_local",
                        "first_J",
                        "residual",
                    ):
                        for i in ix:
                            obs = dict(**row, id=d.ids[i], product=d.product[i])
                            for metric in ("local", "win", "image", "against_control"):
                                x, y = v[metric]
                                obs[metric] = float(np.mean((weights[i] - 0.5) * (y[i] - x[i])))
                            cores.append(obs)
    table("allocations.csv", rows)
    table("individual.csv", cores)
    np.savez(OUT / "predictions.npz", **out)
    save(
        "summary.json",
        dict(
            outcomes=d.raw,
            groups=sorted(k + "." + g for k, g in parts),
            rows=len(rows),
            controls=["visible_risk", "first_edited", "first_J", "center_adapt", "oracle_*"],
            bootstrap=5000,
            seed=SEED,
            objects=len(set(d.ids)),
        ),
    )


if __name__ == "__main__":
    main()
