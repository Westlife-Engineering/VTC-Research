"""K29. Physical wide prefix, narrow suffix, and alert-stratified spatial transfer."""

import numpy as np
from common import save, expired, auc
from decision.sequence import decisions, reference
from decision.width import ARMS as RULES
from earlywin.core import PRODUCTS6
from earlywin.width import load as old_load, FILL, DEPTHS, ARMS as FIXED
from earlywin.taper import load, ARMS, SPECS
from earlywin.score import top2, readpos
from evidence.policy import standard
from evidence.verify import mask_cells
from scorecard import parents, read, table, roc_weights
from scale.score import alerts
from vision.analyze import reduce

SCHEDULE = ("only16", "only20", "only23", "full12_20", "full16_23", "tri12", "tri", "four_wide", "clip16_50")
SPEC = dict(zip(ARMS, SPECS))
SPEC.update({name: (0, name[:-3], int(name[-3:])) for name in FIXED if name != "full"})
SPEC["full"] = (0, "full", 784)


def components(g):
    pos, neg = g["pos"], g["neg"]
    return pos[g["tiny"][pos]], pos, neg


def plan(raw, arm, key):
    pair, steps = RULES[key]
    z = {k: standard(y) for k, y in raw.items()}
    score = reference(z, pair, steps)
    cut = score[:16].max()
    reported, depth, reads = decisions(z, cut, pair, steps)
    assert np.array_equal(score > cut, reported)
    before, choice, n = SPEC[arm]
    # Peak selection needs a retrieval when the schedule would have skipped that depth.
    stage_reads = set(pair) | {j for j, _ in steps}
    extra = (depth > before) & (choice in ("peak", "single")) & (before not in stage_reads)
    cost = 784 * np.minimum(depth.astype(np.int64), before) + n * np.maximum(
        depth.astype(np.int64) - before, 0
    )
    return score, reported, depth, reads + extra, cost


def run_item(raw, arm, key, g, n, stored):
    score, alert, d, r, cost = plan(raw, arm, key)
    before, choice, width = SPEC[arm]
    if arm in FIXED:
        gold = stored["plans"][arm][key]
        np.testing.assert_array_equal(score, gold["scores"])
        np.testing.assert_array_equal(d, gold["depth"])
        np.testing.assert_array_equal(r, gold["reads"])
    tiny, pos, neg = components(g)
    beats = score[tiny, None] > score[neg]
    m = alerts(beats, 14)
    dev = np.arange(16, n)
    matched = score[g["ix"]] - score[n:]
    rec = dict(
        arm=arm,
        rule=key,
        before=before,
        select=choice,
        width=width,
        auc=auc(score[dev], np.isin(dev, pos)),
        m14=m.mean(),
        all14=alerts(score[pos, None] > score[neg], 14).mean(),
        roc05=roc_weights(score, neg)[tiny].mean(),
        micro=int(alert[tiny].sum()),
        fp=int(alert[neg].sum()),
        tp=int(alert[pos].sum()),
        win=int((matched > 0).sum()),
        tie=int((matched == 0).sum()),
        near=int((matched[g["close"]] > 0).sum()),
        rows=int(cost[dev].sum()),
        reads=int(r[dev].sum()),
        blocks=int(d[dev].sum()),
        normal_reads=int(r[neg].sum()),
        normal_rows=int(cost[neg].sum()),
        continued=int((d[dev] > before).sum()),
    )
    return rec, dict(m=m, beats=beats, alert=alert, score=score)


def geometry(p, maps, arm, k, g, counts, raw):
    before, choice, n = SPEC[arm]
    tiny, pos, neg = components(g)
    first = maps[arm, before]
    start = raw[before] > raw[before][:16].max()
    end = raw[k] > raw[k][:16].max()
    picks = top2(first[tiny])
    retained = maps[arm, k][tiny] != FILL
    carry = readpos(retained, picks)
    first_mask = readpos(counts, picks) > 0
    early = first_mask.any(1)
    covered = (counts * retained).sum(1) > 0
    preserved = (first_mask & carry).any(1)
    tail = readpos(counts, top2(maps[arm, k][tiny])).any(1)
    assert (preserved <= early).all() and (tail <= covered).all()
    groups = {"all": np.ones(len(tiny), bool), "alert": start[tiny], "quiet": ~start[tiny]}
    records = []
    for group, sel in groups.items():
        m = lambda a: int((sel & a).sum())
        records.append(
            dict(
                product=p,
                arm=arm,
                end=k,
                group=group,
                n=int(sel.sum()),
                early_hit=m(early),
                early_hit_retained=m(preserved),
                early_peak_retained=m(carry.any(1)),
                covered=m(covered),
                hit=m(tail),
                hit_up=m(tail & ~early),
                hit_down=m(~tail & early),
                alarm=m(end[tiny]),
                hit_alert=m(tail & end[tiny]),
                ncases=int(np.sum(start[pos] == (group == "alert"))) if group != "all" else len(pos),
                normals=int(np.sum(start[neg] == (group == "alert"))) if group != "all" else len(neg),
                fp=(
                    int((end[neg] & (start[neg] == (group == "alert"))).sum())
                    if group != "all"
                    else int(end[neg].sum())
                ),
            )
        )
    return records


def aggregate(rows, fields, means=()):
    data = {}
    for r in rows:
        data.setdefault(tuple(r[k] for k in fields), []).append(r)
    result = []
    for key, records in data.items():
        assert len(records) == 6
        rec = dict(zip(fields, key))
        for name in records[0]:
            if name in ("product", *fields):
                continue
            agg = np.mean if name in means else sum
            rec[name] = agg([r[name] for r in records])
        result.append(rec)
    return result


def main():
    jobs = parents()
    base, u30 = jobs[6:8]
    baseline = read(base)["index"]
    assert read(u30)["index"] == baseline
    index = {}
    reports = []
    contrasts = []
    spatial = []
    for job in jobs[:6]:
        expired()
        p, rows, h, g, ref, maps = load(job)
        assert p not in index
        index[p] = job
        maps.update(old_load(baseline[p])[-1])
        prior = read(u30, p + ".json")
        assert prior["ids"] == [r["id"] for r in rows + h]
        tiny, pos, neg = components(g)
        masks = mask_cells([rows[i] for i in tiny], 14)
        summaries = {}
        for arm in SPEC:
            raw = {k: reduce(maps[arm, k], 2) for k in DEPTHS}
            if arm in ARMS:
                for k in (16, 20, 23):
                    spatial.extend(geometry(p, maps, arm, k, g, masks, raw))
            for key in SCHEDULE:
                r, signals = run_item(raw, arm, key, g, len(rows), prior)
                r["product"] = p
                summaries[arm, key] = signals
                reports.append(r)
        for arm in ARMS:
            before, choice, width = SPEC[arm]
            for key in SCHEDULE:
                target = summaries[arm, key]
                candidates = ["full", "mean" + str(width), "fixed" + str(width), f"mean{width}_at{before}"]
                for control in dict.fromkeys(candidates):
                    if arm == control:
                        continue
                    prev = summaries[control, key]
                    shared = alerts(target["beats"] & prev["beats"], 14)
                    gain = target["alert"] & ~prev["alert"]
                    loss = ~target["alert"] & prev["alert"]
                    contrasts.append(
                        dict(
                            product=p,
                            arm=arm,
                            rule=key,
                            control=control,
                            gain=float((target["m"] - shared).sum()),
                            loss=float((prev["m"] - shared).sum()),
                            delta=float((target["m"] - prev["m"]).mean()),
                            positive=int(target["m"].mean() > prev["m"].mean()),
                            micro_up=int(gain[tiny].sum()),
                            micro_down=int(loss[tiny].sum()),
                            fp_up=int(gain[neg].sum()),
                            fp_down=int(loss[neg].sum()),
                        )
                    )
    assert set(index) == set(PRODUCTS6)
    table("products.csv", reports)
    table("effects.csv", contrasts)
    table("locations.csv", spatial)
    combined = aggregate(
        reports, ("arm", "rule", "before", "select", "width"), ("auc", "m14", "all14", "roc05")
    )
    for r in combined:
        for k in ("rows", "reads", "blocks"):
            r["mean_" + k] = r[k] / 506
    table("summary.csv", combined)
    table("paired.csv", aggregate(contrasts, ("arm", "rule", "control"), ("delta",)))
    table("spatial.csv", aggregate(spatial, ("arm", "end", "group")))
    save("summary.json", dict(index=index, source=base, u30=u30, policies=ARMS, plans=SCHEDULE))


if __name__ == "__main__":
    main()
