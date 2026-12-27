"""Review outcomes are opened after all transfer predictions are immutable."""
import numpy as np
import pandas as pd
from common import OUT, parent_file, save, read_jsonl
from contrast.score import P
from scorecard import read, parents
from actionvalue.opportunity import share
from dose.rise_score import quota

ANCHOR = "280.g2.12.r15.need784"
CACHE = "784.far32.12.only."
TIME = dict(weak=ANCHOR, high11="280.g2.12.r15.back784", high12="280.g2.12.r15.positive784",
            last=CACHE+"fixed", hold=CACHE+"blank11", earlier=CACHE+"cache11")


def timing(job, labels):
    d = pd.DataFrame(read_jsonl(parent_file(job, "latency.jsonl")))
    d = d[d.phase.isin(["forward", "reverse"]) & d.arm.isin(TIME.values())].copy()
    times = d.pivot(index=["phase", "id"], columns="arm", values="ms")
    assert len(times) == 1012 and np.isfinite(times.to_numpy()).all()
    ids = labels.id
    result = {}
    for key, code in TIME.items():
        z = d[d.arm == code].set_index(["phase", "id"])
        assert d[d.arm == code].shape[0] == 1012
        result[key] = np.stack([z.loc[ph].loc[ids].ms.to_numpy() for ph in ("forward", "reverse")])
        if key in ("high11", "high12", "weak"):
            for ph in ("forward", "reverse"):
                state = z.loc[ph].loc[ids]
                np.testing.assert_array_equal(state.flag, labels.alarm)
                np.testing.assert_array_equal(state.called, labels.mandatory | (labels.eligible & (key != "weak")))
    rows = []
    for key, x in result.items():
        delta = x - result["hold" if key in ("last", "hold", "earlier") else "weak"]
        rows.append(dict(arm=key, recorded=TIME[key], mean=x.mean(), p95=np.percentile(x, 95),
                         delta_forward=delta[0].mean(), delta_reverse=delta[1].mean(),
                         tiny=x[:, labels.tiny].mean(), early=x[:, labels.eligible].mean()))
    pd.DataFrame(rows).to_csv(OUT / "timing.csv", index=False)
    return result


def synth(data, p):
    raw = data["held_truth"]
    pred = data["held_predict"]
    idx = data["held_id"]
    assert len(np.unique(idx)) * 2 == len(idx)
    delta = (raw[:, 1] >= .5).astype(int) - (raw[:, 0] >= .5)
    records = []
    for key, score in zip(data["names"], pred.T, strict=True):
        for q, k in (("quarter", 4), ("half", 2)):
            w = share(score, (len(delta) + k // 2) // k)
            size = len(delta)
            records.append(dict(product=p, key=key, budget=q, n=size / 2, k=w.sum()/2,
                rescue=(delta > 0).sum()/2, damage=(delta < 0).sum()/2,
                up=w @ (delta > 0)/2, down=w @ (delta < 0)/2, net=w @ delta/2,
                random=w.mean()*delta.sum()/2))
    return records


def real(learned, v, mode, cost):
    x = v[v.eligible]
    ix = v.eligible.to_numpy()
    assert list(x.id) == list(learned.id)
    tiny = v.tiny.to_numpy()
    prod = x["product"].to_numpy()
    out, by = [], []
    for style, area in (("geometry", 2048), ("geometry", 512), ("geometry", 8192), ("circle", 2048)):
        before = v[f"before_{style}_{area}"].to_numpy()
        after = v[f"after_{style}_{area}"].to_numpy()
        net = (after >= .5).astype(int) - (before >= .5)
        dx = net[ix] * tiny[ix]
        hit = ((after > 0).astype(int) - (before > 0))[ix] * tiny[ix]
        cov = (after - before)[ix] * tiny[ix]
        total = (tiny & (before >= .5)).sum()
        for budget, den in (("quarter", 4), ("half", 2), ("far_k", 0)):
            weights = {}
            for rule in learned.columns[1:]:
                z = learned[rule].to_numpy()
                w = np.zeros_like(z, dtype=float)
                for p in P:
                    use = prod == p
                    n = use.sum()
                    k = (n + den//2)//den if den else int((x[use].sep > 100).sum())
                    w[use] = share(z[use], k)
                weights[rule] = w
            for rule, w in weights.items():
                h = dict(mode=mode, style=style, area=area, budget=budget, rule=rule)
                diffs = []
                for p in P:
                    u = prod == p
                    g = w[u] @ dx[u]
                    diffs.append(g)
                    if style == "geometry" and area == 2048:
                        by.append(dict(**h, product=p, k=w[u].sum(), gain=g, delta=w[u] @ cov[u]))
                e, tail = (quota(dx, w > 0, prod) if not np.any((w > 0) & (w < 1)) else (None, None))
                expense = {}
                if style == "geometry" and area == 2048:
                    sel = np.zeros(len(v))
                    sel[ix] = w
                    a = cost["weak"] + (cost[mode] - cost["weak"]) * sel[None]
                    dev = []
                    for p in P:
                        good = (v["product"] == p).to_numpy()
                        pos = v.label.to_numpy()
                        dev.append(.99 * a[:, good & ~pos].mean() + .01 * a[:, good & pos].mean())
                    expense.update(replay_mean=a.mean(), replay_1pc=np.mean(dev),
                                   replay_p95=np.percentile(a, 95) if not np.any((w>0)&(w<1)) else None)
                out.append(dict(**h, k=w.sum(), fp_spend=w @ (~x.label).to_numpy(), total=total + w @ dx,
                    better=w @ (dx>0), worse=w @ (dx<0), hit_gain=w @ hit, delta=w @ cov,
                    gain=w @ dx, min5=sum(diffs)-max(diffs), max5=sum(diffs)-min(diffs),
                    positive=sum(val>0 for val in diffs), negative=sum(val<0 for val in diffs),
                    mean_random=e, ge=tail, all_delta=w @ net[ix], agree_display=np.minimum(w,weights["display"]).sum(),
                    **expense))
    return out, by


def main():
    model, replay, timing_job = parents()[:3]
    v = pd.read_csv(parent_file(replay, "events.csv"), float_precision="round_trip")
    targets = ["high11", "high12"]
    low = v[v["mode"] == targets[0]].reset_index(drop=True)
    costs = timing(timing_job, low)
    training, data = [], []
    for p in P:
        with np.load(parent_file(model, p + ".pred.npz")) as f:
            pred = f["real"].mean(0)
            s = pd.DataFrame(pred, columns=f["names"])
            s.insert(0, "id", f["ids"])
            x = low[low.eligible & (low["product"] == p)]
            assert x.id.tolist() == s.id.tolist()
            np.testing.assert_allclose(f["low"][:, 3], x.distance, atol=1.e-10, rtol=0.)
            np.testing.assert_allclose(f["low"][:, 1], x.gap, atol=1.e-10, rtol=0.)
            s["display"] = x.distance.to_numpy()
            s["sep"] = x.sep.to_numpy()
            s["gap"] = -x.gap.to_numpy()
            s["weak"] = -x.margin.to_numpy()
            s["random"] = 0.
            for j in range(4):
                s[f"split_{j}"] = f["real"][j, :, f["names"].tolist().index("local_net")]
            data.append(s)
            training.extend(synth(f, p))
    tr = pd.DataFrame(training)
    tr.to_csv(OUT/"synthetic_by.csv", index=False)
    tr.drop(columns="product").groupby(["key","budget"]).sum().to_csv(OUT/"synthetic.csv")
    learned = pd.concat(data, ignore_index=True)
    main_rows = []
    controls = []
    for mode in targets:
        cur = v[v["mode"] == mode].reset_index(drop=True)
        assert low.id.equals(cur.id)
        main, by = real(learned, cur, mode, costs)
        main_rows += main
        controls += by
    pd.DataFrame(main_rows).to_csv(OUT / "transfer.csv", index=False)
    pd.DataFrame(controls).to_csv(OUT / "transfer_by.csv", index=False)
    save("summary.json", dict(model=model, source=replay, time=timing_job, n=len(learned),
                               synthetic=read(model)["n"], scores=len(main_rows), early=168))


if __name__ == "__main__":
    main()
