"""M07. Joint paired comparisons with M02 and DINO2 on six products."""

import csv

import numpy as np

from common import expired, save, sha, parent_file
from contrast.score import NAMES, P, load as old
from evidence.verify import groups, mask_cells
from reach.grid import LAYERS, SIDES, SUPPORT
from scale.audit import record, macro, effect, pooled
from scorecard import parents, read, table, metric, dump_metrics
from smalltower.score import load as dino, maps, TAPS
from vision.analyze import reduce

MODELS = ("3B", "7B")
FIELDS = "arm model side depth policy readout".split()


def load(run, p):
    cfg = read(run, "design.json")
    side, size = cfg["side"], cfg["size"]
    key = f"{p}.{side}"
    control = cfg["index"][p]
    assert cfg["support"] == list(SUPPORT) and cfg["layers"] == list(LAYERS)
    assert not cfg["pilot"] and cfg["cosine"] == "FP32 no TF32" and cfg["feature"] == "FP16"
    assert read(cfg["m02"])["index"][p][str(side)][size] == control["source"]
    product, width, model, rows, h, g, y, _ = old(control["source"])
    assert (product, width, model) == (p, side, size)
    assert control["ids"] == [r["id"] for r in rows + h]
    assert control["refs"] == [r["id"] for r in groups(p)[3]]
    heat = np.load(parent_file(run, key + ".npy"), mmap_mode="r", allow_pickle=False)
    near = np.load(parent_file(run, key + ".nearest.npy"), mmap_mode="r", allow_pickle=False)
    logs = [r for r in csv.DictReader(parent_file(run, "checks.csv").open()) if r["product"] == p]
    assert [r["id"] for r in logs] == control["ids"]
    n = (side // 28) ** 2
    assert heat.shape == (len(logs), len(LAYERS), len(SUPPORT), n, 4) and heat.dtype == np.float32
    assert near.shape == (len(logs), len(LAYERS), n, 4) and near.dtype == np.int16
    assert np.isfinite(heat).all() and np.all(heat[:, :, :-1] >= heat[:, :, 1:])
    assert np.all((near >= 0) & (near < n))
    for x, a, row in zip(heat, near, logs, strict=True):
        assert sha(x.tobytes()) == row["sha"] and sha(a.tobytes()) == row["match"]
    source = y[:, [NAMES.index(f"b{k}") for k in LAYERS]]
    err = np.abs(source - heat[:, :, 1].max(-1))
    assert err.max() <= 3.0e-6
    return heat, near, source


def sources(index, dino_run, p, side):
    rows, h, g, ref = groups(p)
    source = read(dino_run)["index"][p]
    cfg = read(source, "design.json")
    assert [r["id"] for r in rows + h] == cfg["ids"] and [r["id"] for r in ref] == cfg["refs"]
    data = dino(source, "half", side)
    yield "DINO2", 12, data[:, TAPS.index(12)], None
    for model in MODELS:
        distances, near, old_heat = load(index[model][str(side)], p)
        for i, k in enumerate(LAYERS):
            yield model, k, distances[:, i], old_heat[:, i]


def audit_raw(obs, baseline, new, model, p, side, layer):
    delta = np.abs(baseline - new)
    z, q = reduce(baseline, 2), reduce(new, 2)
    same = delta == 0
    return dict(
        model=model,
        product=p,
        side=side,
        depth=layer,
        entries=int(delta.size),
        mismatch=int((~same).sum()),
        images=int((~same).any(1).sum()),
        maxerr=float(delta.max()),
        score_mismatch=int((z != q).sum()),
        score_maxerr=float(np.abs(z - q).max()),
        flip=int(((z > z[:16].max()) != (q > q[:16].max())).sum()),
        m14_diff=obs["m14_diff"],
        hit_up=obs["hit_up"],
        hit_down=obs["hit_down"],
    )


def main():
    m02, dino_run, *jobs = parents()
    assert read(dino_run)["m02"] == m02
    index = {m: {} for m in MODELS}
    for run in jobs:
        cfg = read(run, "design.json")
        assert cfg["m02"] == m02 and not cfg["pilot"]
        index[cfg["size"]][str(cfg["side"])] = run
    sides = tuple(int(k) for k in sorted(index["3B"]))
    assert sides and all(s in SIDES for s in sides) and len(jobs) == 2 * len(sides)
    assert sorted(index["3B"]) == sorted(index["7B"])
    controls = {r["arm"]: r for r in csv.DictReader(parent_file(dino_run, "macro.csv").open())}
    individual, paired, audits, metrics = [], [], [], []
    for p in P:
        rows, h, g, ref = groups(p)
        raw = {}
        for side in sides:
            expired()
            cases = [rows[i] for i in g["pos"]]
            counts = {pitch: mask_cells(cases, side // pitch) for pitch in (14, 28)}
            modes = ("cell2", "patch1pct") + (("cell6",) if side == 672 else ())
            items = {}
            for model, k, data, m02heat in sources(index, dino_run, p, side):
                for i, support in enumerate(SUPPORT):
                    for mode in modes:
                        key = f"{side}.{model}.b{k}.{support}.{mode}"
                        pitch = 14 if mode == "patch1pct" else 28
                        mat, count = maps(data[:, i], side, "cell2" if mode == "cell6" else mode)
                        if mode == "cell6":
                            count = 6
                        entry = record(
                            p,
                            28 * (side // pitch),
                            rows,
                            g,
                            counts[pitch],
                            mat,
                            key,
                            count,
                            model=model,
                            depth=k,
                            policy=support,
                            readout=mode,
                            pitch=pitch,
                        )
                        entry[0]["side"] = side
                        raw[key] = reduce(mat, count).tolist()
                        individual.append(entry[0])
                        items[model, k, support, mode] = entry
                        if model != "DINO2" and support == "local" and mode == "cell2":
                            base = record(p, side, rows, g, counts[28], m02heat, "M02", 2)
                            audits.append(audit_raw(effect(base, entry), m02heat, mat, model, p, side, k))
            for (model, k, support, mode), entry in items.items():

                def add(kind, prior):
                    left = items[prior]
                    fields = {key: entry[0][key] for key in FIELDS}
                    paired.append(
                        dict(product=p, contrast=kind, source=left[0]["arm"], **fields, **effect(left, entry))
                    )

                if support != "local":
                    add("support", (model, k, "local", mode))
                if mode != "cell2":
                    add("readout", (model, k, support, "cell2"))
                if model == "7B":
                    add("tower", ("3B", k, support, mode))
                if model != "DINO2":
                    add("vs_dino", ("DINO2", 12, support, mode))
        save(p + ".json", dict(ids=[r["id"] for r in rows + h], scores=raw))
    aggregate = []
    for key in dict.fromkeys(r["arm"] for r in individual):
        parts = [r for r in individual if r["arm"] == key]
        summary = macro(parts, FIELDS + ["pitch", "k", "area"])
        if summary["model"] == "DINO2" and summary["readout"] != "cell6":
            baseline = controls[key.replace("DINO2", "half")]
            for field in ("m14", "m14_hit", "tiny_pixel", "micro", "fp", "tiny_hit", "win"):
                assert float(baseline[field]) == summary[field], (key, field)
        aggregate.append(summary)
        metrics.append(metric("M07", "six-dev", key, "m14", summary["m14"], "fraction", "macro.csv"))
        if summary["readout"] == "cell2":
            print(
                key, *(round(summary[f], 4) for f in "m14 m14_hit tiny_roc05 micro fp tiny_hit win".split())
            )
    effects = []
    for key, contrast in dict.fromkeys((r["arm"], r["contrast"]) for r in paired):
        choices = [r for r in paired if (r["arm"], r["contrast"]) == (key, contrast)]
        effects.append(pooled(choices, FIELDS + ["contrast", "source"]))
    for name, rows in (
        ("macro", aggregate),
        ("product", individual),
        ("effects", effects),
        ("paired", paired),
        ("audit", audits),
    ):
        table(name + ".csv", rows)
    dump_metrics(metrics)
    save(
        "summary.json",
        dict(
            m02=m02,
            dino=dino_run,
            index=index,
            products=P,
            sides=sides,
            support=SUPPORT,
            depths=LAYERS,
            n=506,
            arms=len(aggregate),
            m02_mismatch=sum(r["mismatch"] for r in audits),
            entries=sum(r["entries"] for r in audits),
            maxerr=max(r["maxerr"] for r in audits),
            orientation="arm minus source. Full FP32 matrix matching, no TF32, FP16 tower.",
            layers="Qwen after stated block. DINO2 FP16 b12 from verified DINO2-score.",
            reductions="Two strongest 28 px cells. Top ceil(1 percent) of 14 px patches. Six cells only at 672.",
        ),
    )


if __name__ == "__main__":
    main()
