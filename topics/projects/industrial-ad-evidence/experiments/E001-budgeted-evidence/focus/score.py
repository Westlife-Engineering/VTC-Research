"""R02. Separate salience, field-of-view, extra pixels, and fit-cut effects."""

import json

import numpy as np

from bias.pair_score import summary
from common import EXPAND, PRODUCTS, OUT, parent_file, save, sha, read_jsonl
from concordance.evaluate import donor, select
from evidence.verify import groups, mask_cells
from focus.patches import indices, project, raw
from scorecard import table, roc_weights
from synth.equal_fpr import operating_point
from synth.fuse import zscores
from synth.spatial import overlap
from vision.analyze import reduce


def lookup(run, p, seq, refs):
    spec = json.loads(parent_file(run, "spec.json").read_text())
    ids = [r["id"] for r in seq]
    assert spec["ids"] == ids and spec["refs"] == [r["id"] for r in refs] and spec["product"] == p
    obs = read_jsonl(parent_file(run, "records.jsonl"))
    cube = np.load(parent_file(run, "maps.npy"))
    assert [r["id"] for r in obs] == ids
    assert all(sha(x.tobytes()) == r["sha"] for x, r in zip(cube, obs, strict=True))
    return cube, spec


def candidate_maps(x, y, cube, spec):
    n = len(y)
    width = spec["width"]
    origin, block = project(x, width)
    windows = np.array(spec["origin"])
    assert np.array_equal(origin, windows[:, 0]) and np.array_equal(block, spec["block"])
    chosen = indices(origin, width)
    core = indices(block, 4)
    data = {
        "wide": (y, np.broadcast_to(np.arange(576), (n, 576))),
        "full": (np.take_along_axis(y, chosen, axis=1), chosen),
        "full_core": (np.take_along_axis(y, core, axis=1), core),
    }
    rows = np.arange(n)[:, None]
    a = overlap(14, 24)
    projected = (a @ x.reshape(n, 14, 14) @ a.T).reshape(n, -1)
    data["reuse"] = projected[rows, chosen], chosen
    for i, key in enumerate(spec["parts"]):
        coords = indices(windows[:, i], width)
        data[key] = cube[:, i], coords
        if key in ("native", "lowpass"):
            assert np.array_equal(chosen, coords)
            offset = (core // 24 - origin[:, 0, None]) * width + (core % 24 - origin[:, 1, None])
            assert np.array_equal(coords[rows, offset], core)
            data[key + "_core"] = cube[:, i][rows, offset], core
    return data


def evaluate(p, seq, g, first, arms, check, rng):
    n = len(seq) - len(g["ix"])
    ids = [r["id"] for r in seq]
    prior = json.loads(parent_file(check, p + ".json").read_text())
    assert ids == prior["ids"] and np.array_equal(first, prior["scores"]["stop"])
    gate = abs(first - first[:16].max()) <= 1
    picked, values, raw_scores = {}, {}, {}
    for name, (heat, coords) in arms.items():
        ix, score = select(heat, 6)
        picked[name] = np.take_along_axis(coords, ix, axis=1)
        raw_scores[name] = score
        second = zscores(score)
        if name == "wide":
            assert np.array_equal(second, prior["scores"]["b20.6.alone"])
        mix = (first + second) / 2
        values[name] = np.where(gate, mix, first)
        values[name + ".always"] = mix
        values[name + ".alone"] = second
    values["stop"] = first
    save(
        p + "-predictions.json",
        dict(
            ids=ids,
            gate=gate.tolist(),
            read={k: v.tolist() for k, v in raw_scores.items()},
            scores={k: v.tolist() for k, v in values.items()},
            peaks={k: v.tolist() for k, v in picked.items()},
        ),
    )
    # Start independent label-only diagnostics after freezing all outputs.
    pos, neg = g["pos"], g["neg"]
    tiny = pos[g["tiny"][pos]]
    active = tiny[gate[tiny]]
    masks = mask_cells([seq[i] for i in active], 24) if len(active) > 0 else np.zeros((0, 576))
    examples = []
    draws = {}
    bs_neg = rng.choice(neg, (5000, len(neg)))
    bs_tiny = rng.choice(tiny, (5000, len(tiny)))
    bs_visible = rng.choice(len(g["ix"]), (5000, len(g["ix"])))
    base = first > first[:16].max()
    for arm, v in values.items():
        name = arm.split(".")[0]
        z = summary(v[:n], v[n:], **g)
        alert = v > z["cut"]
        old_cut = v > first[:16].max()
        z.update(
            product=p,
            arm=arm,
            first_cut=float(first[:16].max()),
            roc05=float(roc_weights(v, neg)[tiny].mean()),
            active_tiny=len(active),
            saved=int((~base[tiny] & alert[tiny]).sum()),
            lost=int((base[tiny] & ~alert[tiny]).sum()),
            old_micro=int(old_cut[tiny].sum()),
            old_fp=int(old_cut[neg].sum()),
        )
        win = v[g["ix"]] > v[n:]
        draws[arm] = np.stack(
            [
                operating_point(v[bs_neg], v[bs_tiny]),
                alert[bs_tiny].sum(1),
                alert[bs_neg].sum(1),
                win[bs_visible].sum(1),
            ]
        )
        if name in picked:
            tile = picked[name][active]
            hits = np.take_along_axis(masks, tile, axis=1).sum(1) > 0
            field = arms[name][1][active]
            coverage = np.take_along_axis(masks, field, axis=1).sum(1) > 0
            z.update(
                active_hit=int(hits.sum()),
                active_covered=int(coverage.sum()),
                active_joint=int((hits & alert[active]).sum()),
            )
        else:
            z.update(active_hit=None, active_covered=None, active_joint=None)
        examples.append(z)
    return examples, draws


def combine(records, draws, target):
    sums = (
        "micro",
        "fp",
        "win",
        "near_win",
        "tp",
        "active_tiny",
        "active_covered",
        "active_hit",
        "active_joint",
        "old_micro",
        "old_fp",
        "saved",
        "lost",
    )
    avgs = ("auc_all", "roc05")
    cumulative = {key: np.sum([v[key] for v in draws], axis=0) for key in draws[0]}
    for m in cumulative.values():
        m[0] /= 6
    contrasts, items = {}, {}
    for key, draw in cumulative.items():
        rows = [r for r in records if r["arm"] == key]
        assert len(rows) == 6
        row = items[key] = {k: sum(r[k] for r in rows) for k in sums if rows[0][k] is not None}
        row.update({k: float(np.mean([r[k] for r in rows])) for k in avgs})
        for benchmark in ("stop", "wide", target):
            contrasts.setdefault(key, {})[benchmark] = np.quantile(
                draw - cumulative[benchmark], [0.025, 0.975], axis=1
            ).T.tolist()
        if not key.endswith(".alone"):
            print(key, *[round(row.get(k, 0), 4) for k in avgs + sums])
    return items, contrasts


def main():
    source, check, *jobs = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    index = {json.loads(parent_file(job, "spec.json").read_text())["product"]: job for job in jobs}
    assert len(index) == len(jobs) == 6
    records, draws, anchors = [], [], {}
    rng = np.random.default_rng(32749)
    for p in PRODUCTS + EXPAND:
        rows, h, g, refs = groups(p)
        seq = rows + h
        x = raw(source, p, seq, 392)
        y = raw(source, p, seq, 672)
        cube, spec = lookup(index[p], p, seq, refs)
        assert spec["source"] == source and spec["donor"] == donor(seq).tolist()
        first = zscores(reduce(x, 2))
        arms = candidate_maps(x, y, cube, spec)
        stats, d = evaluate(p, seq, g, first, arms, check, rng)
        records.extend(stats)
        draws.append(d)
        anchors[p] = dict(
            n=len(seq),
            shared=int(
                np.all(np.array(spec["origin"])[:, 0] == np.array(spec["origin"])[:, 3], axis=1).sum()
            ),
        )
    table("products.csv", records)
    scores, comparisons = combine(records, draws, "native")
    assert (
        scores["wide"]["micro"] == 104 and scores["wide"]["fp"] == 11 and scores["wide"]["active_tiny"] == 94
    )
    save(
        "summary.json",
        dict(
            index=index,
            total=scores,
            intervals=comparisons,
            indices=anchors,
            columns=["roc05", "micro", "fp", "win"],
        ),
    )


if __name__ == "__main__":
    main()
