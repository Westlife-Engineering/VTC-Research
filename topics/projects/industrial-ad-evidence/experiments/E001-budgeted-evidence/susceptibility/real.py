"""Y11. Freeze real-image site scores and labels-blind actions before any mask reads."""

import numpy as np

from common import OUT, save, sha, expired, parent_file, read_jsonl
from evidence.verify import groups
from scorecard import parents, read
from susceptibility.design import ALL, PATHS, center
from susceptibility.allocate import half
from susceptibility.learning import predict
from susceptibility.outcomes import area_weights, MODELS, CHANGES

FIELDS = ("seen", "new")


def local_maps(index, p, seq, refs):
    results = []
    for model in MODELS:
        probes = {}
        for sd in ("392", "672"):
            run = index[p][model][sd]
            cfg = read(run, "design.json")
            assert cfg["refs"] == [r["id"] for r in refs] and cfg["taps"][1] == 20
            assert (cfg["model"], cfg["product"], cfg["side"]) == (model, p, int(sd))
            rows = read_jsonl(parent_file(run, "predictions.jsonl"))[: len(seq)]
            maps = np.load(parent_file(run, "maps.npy"), mmap_mode="r")[: len(seq)]
            assert [r["id"] for r in rows] == [r["id"] for r in seq]
            assert all(r["sha"] == sha(v.tobytes()) for r, v in zip(rows, maps, strict=True))
            for j, (src, side) in enumerate(PATHS):
                if str(side) != sd:
                    continue
                k = int(src == 672)
                x = maps[:, k, k, 1, 1].astype(float)
                points = []
                for label in FIELDS:
                    scores = []
                    for t in range(8):
                        _, mask = area_weights(center(t, label), side // 28)
                        scores.append(x[:, mask].max(1))
                    points.append(np.stack(scores, 1))
                probes[j] = np.stack(points, 1)
        results.append(np.stack([probes[i] for i in range(3)], axis=1))
    return np.stack(results, 1)


def main():
    source, training, structure = parents()[:3]
    index = read(source)["index"]
    cfg = read(training)
    labels = read(training, "models.json")
    assert sha(parent_file(training, "models.json").read_bytes()) == cfg["sha"]
    design = read(structure)
    evidence = {}
    with np.load(parent_file(structure, "inputs.npz")) as f:
        bank = f["bank"]
        places = f["where"]
    for pi, p in enumerate(ALL):
        expired()
        rows, h, g, refs = groups(p)
        assert design["index"][p]["refs"] == [r["id"] for r in refs]
        used = set(design["index"][p]["base"])
        assert used.isdisjoint({r["id"] for r in rows + refs})
        score = local_maps(index, p, rows, refs)
        assert score.shape == (len(rows), 2, 3, 2, 8)
        normal = bank[pi]
        prior = np.concatenate([normal.mean(0), normal.std(0)], axis=-1)[[0, 2]]
        geometry = places[pi][[0, 2]]
        out = dict(raw=score)
        for m, model in enumerate(MODELS):
            x = score[:, m]
            mu, sd = x[:16].mean(0), x[:16].std(0)
            assert sd.min() > 0
            fit = np.stack((mu, sd), axis=-1).transpose(1, 2, 0, 3).reshape(2, 8, -1)
            for a, b, name in CHANGES:
                for key, features in [("ref", prior), ("geometry", geometry), ("fit_stats", fit)]:
                    w = labels[model + "." + name + ".local." + key]
                    out[".".join((model, name, key))] = half(predict(features, w))
                out[model + "." + name + ".first"] = half(x[:, a])
                out[model + "." + name + ".first_z"] = half((x[:, a] - mu[a]) / sd[a])
                out[model + "." + name + ".floor"] = half(mu[a] - mu[b])
        for k, v in out.items():
            assert np.isfinite(v).all()
            if k != "raw":
                assert np.allclose(v.sum(-1), 4)
        np.savez(OUT / (p + ".npz"), **out)
        evidence[p] = dict(ids=[r["id"] for r in rows], hashes={k: sha(v.tobytes()) for k, v in out.items()})
    save(
        "summary.json",
        dict(
            index=evidence,
            fields=FIELDS,
            source=source,
            training=training,
            products=ALL,
            budget=4,
            temperature=1,
            tie="equal share",
            omitted="zero gain",
            threshold="strict maximum 16 fit normals",
        ),
    )


if __name__ == "__main__":
    main()
