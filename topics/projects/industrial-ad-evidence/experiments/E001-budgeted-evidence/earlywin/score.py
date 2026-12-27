"""K03. Freeze outputs before access to mask geometry, report paired failures."""

import numpy as np
from common import OUT, parent_file, read_jsonl, metrics, save, sha
from scorecard import parents, read, table, roc_weights
from earlywin.core import DEPTHS, PRODUCTS6, grid_labels, population
from earlywin.measure import ARMS
from evidence.verify import mask_cells
from vision.analyze import reduce


def collect(job):
    cfg = read(job, "design.json")
    assert not cfg["pilot"] and tuple(cfg["arms"]) == ARMS and tuple(cfg["depths"]) == DEPTHS
    refs, rows = population(cfg["product"])
    assert cfg["refs"] == [r["id"] for r in refs] and cfg["ids"] == [r["id"] for r in rows]
    with np.load(parent_file(job, "observations.npz")) as f:
        arr = {k: v for k, v in f.items()}
    seq = read_jsonl(parent_file(job, "samples.jsonl"))
    for i, (r, target) in enumerate(zip(seq, rows, strict=True)):
        assert r["id"] == target["id"] and r["match"]
        assert r["hashes"] == {k: sha(v[i].tobytes()) for k, v in arr.items()}
    cells, choices = {}, {}
    for j, k in enumerate(DEPTHS):
        for a, arm in enumerate(ARMS):
            sel = arr["chosen"][:, a][:, grid_labels()]
            assert np.all(sel.sum(1) == (196 if arm == "full" else 96))
            heat = arr["maps"][:, a, j]
            cells[arm, k] = heat
            choices[arm] = sel
            if arm not in ("full", "rounding"):
                cells[arm + "_sel", k] = np.where(sel, heat, -1e4)
                choices[arm + "_sel"] = sel
        cells["uniform", k] = arr["uniform"][:, j]
        choices["uniform"] = np.ones((len(rows), 144), bool)
    for arm in ("first", "rounding"):
        assert np.array_equal(choices[arm], choices["raw"])
    return cfg, rows, cells, choices, arr["drift"]


def score_all(cells):
    z = {a + "." + str(k): reduce(v, 2) for (a, k), v in cells.items()}

    def norm(x):
        assert np.isfinite(x).all() and x[:16].std() > 0
        return (x - x[:16].mean()) / x[:16].std()

    for a in sorted(set(key[0] for key in cells)):
        z[a + ".fusion"] = (norm(z[a + ".16"]) + norm(z[a + ".23"])) / 2
    return z


def top2(x):
    return np.argsort(-x, axis=1, kind="stable")[:, :2]


def readpos(x, ix):
    return np.take_along_axis(x, ix, axis=1)


def paired_roc(scores, neg, tiny, seed, n=2500):
    # Development bootstrap over unique workpieces conditional on the fixed trainfit.
    rng = np.random.default_rng(seed)
    negatives = np.flatnonzero(neg)
    positives = np.flatnonzero(tiny)
    sampled = rng.choice(negatives, size=(n, len(negatives)))
    pos = rng.choice(positives, size=(n, len(positives)))
    target = 0.05 * len(negatives)
    boot = {}
    for tag, z in scores.items():
        values = z[sampled]
        cut = np.sort(values, axis=1)[:, int(np.ceil(0.95 * len(negatives))) - 1, None]
        w = (target - (values > cut).sum(1)) / (values == cut).sum(1)
        assert np.all((w >= -1e-9) & (w <= 1 + 1e-9))
        hit = (z[pos] > cut) + w[:, None] * (z[pos] == cut)
        boot[tag] = hit.mean(1)
    return boot


def analyze(cfg, rows, cells, choices, drift):
    p = cfg["product"]
    scores = score_all(cells)
    save(
        p + "-predictions.json",
        dict(ids=cfg["ids"], refs=cfg["refs"], scores={k: v.tolist() for k, v in scores.items()}),
    )
    label = np.array([r["label"] for r in rows], bool)
    tiny = np.array([r["tiny"] for r in rows], bool)
    dev = np.arange(len(rows)) >= 16
    neg = dev & ~label
    assert (label <= dev).all() and (tiny <= label).all()
    count = {side: mask_cells([r for r in rows if r["label"]], side) for side in (12, 14)}
    masks = {side: v > 0 for side, v in count.items()}
    boot = paired_roc(scores, neg, tiny, [721, PRODUCTS6.index(p)])
    outcomes = []
    diagnostics = []
    details = []
    for tag, z in scores.items():
        arm, depth = tag.split(".")
        ref = scores["full." + depth]
        alert = z > z[:16].max()
        baseline = ref > ref[:16].max()
        record, _ = metrics(z[dev], label[dev], tiny[dev], z[~dev], baseline[dev])
        frozen = z > ref[:16].max()
        roc = roc_weights(z, neg)
        record.update(
            product=p,
            arm=arm,
            depth=depth,
            roc05=float(roc[tiny].mean()),
            fixed_micro=int((frozen & tiny).sum()),
            fixed_fp=int((frozen & neg).sum()),
        )
        outcomes.append(record)
        if depth == "fusion" or arm.endswith("_sel"):
            continue
        k = int(depth)
        x = cells[arm, k]
        selected = choices[arm]
        side = 12 if arm == "uniform" else 14
        mask = masks[side]
        hit = readpos(mask, top2(x)[label]).any(1)
        cov = (mask & selected[label]).any(1)
        fraction = (count[side] * selected[label]).sum(1) / count[side].sum(1)
        is_t = tiny[label]
        found = alert[label]
        basehit = readpos(masks[14], top2(cells["full", k])[label]).any(1)
        lost = baseline[label] & ~found & is_t
        gain = ~baseline[label] & found & is_t
        rec = dict(
            product=p,
            arm=arm,
            depth=depth,
            covered=int(cov[is_t].sum()),
            fully=int((fraction[is_t] == 1).sum()),
            fraction_sum=float(fraction[is_t].sum()),
            hit=int(hit[is_t].sum()),
            alarm_hit=int((hit & is_t & found).sum()),
            true_missed_removed=int((lost & ~cov & basehit).sum()),
            lost_removed=int((lost & ~cov).sum()),
            lost_covered=int((lost & cov).sum()),
            lost_fully=int((lost & (fraction == 1)).sum()),
            gain_hit=int((gain & hit).sum()),
            negative_dropped_peak=int((~readpos(selected, top2(x))[neg, 0]).sum()),
            fp_dropped=int((~readpos(selected, top2(x))[neg & alert, 0]).sum()),
        )
        if arm not in ("full", "uniform"):
            err = np.abs(x - cells["full", k])
            rec.update(
                sel_err=float(err[dev[:, None] & selected].mean()),
                omit_err=float(err[dev[:, None] & ~selected].mean()),
                max_err=float(err[dev].max()),
                sel_max=float(err[dev[:, None] & selected].max()),
                score_mae=float(np.abs(z - ref)[dev].mean()),
                norm_mae=float(np.abs(z - ref)[dev].mean() / ref[:16].std()),
                avg7=float(drift[dev, ARMS.index(arm), 0].mean()),
                max7=float(drift[dev, ARMS.index(arm), 2].max()),
                omit7=float(drift[dev, ARMS.index(arm), 3].mean()),
            )
        diagnostics.append(rec)
        for i, r in enumerate(np.flatnonzero(label)):
            details.append(
                dict(
                    product=p,
                    arm=arm,
                    depth=depth,
                    id=rows[r]["id"],
                    tiny=int(tiny[r]),
                    coverage=float(fraction[i]),
                    hit=int(hit[i]),
                    fullhit=int(basehit[i]),
                    score=float(z[r]),
                    ref=float(ref[r]),
                    alert=int(alert[r]),
                    full=int(baseline[r]),
                )
            )
    return outcomes, diagnostics, details, boot


def main():
    jobs = parents()[:6]
    out, diag, items, boots = [], [], [], []
    for job, p in zip(jobs, PRODUCTS6, strict=True):
        batch = collect(job)
        assert batch[0]["product"] == p
        a, b, c, d = analyze(*batch)
        out.extend(a)
        diag.extend(b)
        items.extend(c)
        boots.append(d)
    table("per_product.csv", out)
    table("geometry.csv", diag)
    table("positives.csv", items)
    global_rows = []
    for tag in boots[0]:
        arm, k = tag.split(".")
        select = lambda x: [r for r in x if r["arm"] == arm and r["depth"] == k]
        rows = select(out)
        boot = np.mean([u[tag] - u["full." + k] for u in boots], 0)
        low, high = np.quantile(boot, [0.025, 0.975])
        stats = dict(
            arm=arm,
            depth=k,
            auc=np.mean([r["auc"] for r in rows]),
            roc05=np.mean([r["roc05"] for r in rows]),
            roc_delta_low=low,
            roc_delta_high=high,
        )
        for name in (
            "tp",
            "micro",
            "fp",
            "micro_up",
            "micro_down",
            "neg_up",
            "neg_down",
            "fixed_micro",
            "fixed_fp",
        ):
            stats[name] = sum(r[name] for r in rows)
        geom = select(diag)
        if geom:
            for name in geom[0]:
                if name in ("arm", "depth", "product"):
                    continue
                reducer = {
                    "max7": max,
                    "max_err": max,
                    "sel_max": max,
                    "sel_err": np.mean,
                    "omit_err": np.mean,
                    "avg7": np.mean,
                    "omit7": np.mean,
                    "score_mae": np.mean,
                    "norm_mae": np.mean,
                }.get(name, sum)
                stats[name] = (
                    reducer(r[name] for r in geom) if reducer != np.mean else np.mean([r[name] for r in geom])
                )
        global_rows.append(stats)
    table("summary.csv", global_rows)
    save(
        "summary.json",
        dict(
            summary=global_rows,
            products=PRODUCTS6,
            index=dict(zip(PRODUCTS6, jobs)),
            population="fixed refs8 trainfit16, development labels, no hidden positives",
            roc_ci="2500 paired within product and label-group bootstrap Δ vs full at same tap, fit fixed",
        ),
    )


if __name__ == "__main__":
    main()
