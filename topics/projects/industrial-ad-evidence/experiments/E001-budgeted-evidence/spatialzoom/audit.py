"""DINO13b. Offline verification without using the timed calls to generate expectations."""

import csv, json
from collections import defaultdict
from dataclasses import asdict
import numpy as np
from accelerated.verify import exclusive
from common import expired, parent_file, read_jsonl, save
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups, mask_cells
from scorecard import read, parents, table, metric, dump_metrics
from smalltower.paired_time import evaluate
from smalltower.service import shuffle
from smalltower.view_audit import budget as full_budget
from smalltower.view_quality import study
from smalltower.views import views
from spatialzoom.bench import BASE, MAIN, ZoomView, config, plan, oracle
from spatialzoom.regions import specs


def compare(_):
    arms = plan()
    return [
        (a, b)
        for a in arms
        for b in arms
        if a != b and (a == MAIN or arms[a].mode == "need" and b in (BASE, "588b12", "588b11_12"))
    ]


def budget(event, active):
    if isinstance(active[-1], ZoomView):
        view = active[1]
        first, second = event["obs"]
        assert len(active) == 2 and first[3:] == [[400], [1]]
        _, n, mode = specs()[view.key]
        q = 4 * n
        assert second[3:] == [[q], [1]]
        keys = (3136 if view.bank == 0 else q) * 8
        context = 0 if mode == "only" else 588
        event.update(
            patches=400 + q + context,
            pixels=280**2 + 784**2,
            views=2,
            dots=8 * 400**2 + q * keys,
            rounds=2,
            reads=2,
            calls=1,
        )
    else:
        full_budget(event, active)


def gold(p, data, arms, rows, g, meta):
    tiny = g["pos"][g["tiny"][g["pos"]]]
    mask = {s: mask_cells([rows[i] for i in tiny], s // 14) > 0 for s in {v.side for v in data}}
    z = {}
    hits = {}
    usage = []
    for v, (raw, where) in data.items():
        fit = meta["fit"][v.name]
        train = np.asarray(fit["raw"])
        error = abs(raw[:16] - train).max()
        assert error < 2.0e-6
        np.testing.assert_array_equal(train.mean(0), fit["mu"])
        np.testing.assert_array_equal(train.std(0), fit["sd"])
        np.testing.assert_array_equal(((train - train.mean(0)) / train.std(0)).mean(1), fit["z"])
        usage.append(
            dict(
                product=p,
                view=v.name,
                fit_error=error,
                setup_s=fit["setup"]["seconds"],
                build_s=fit["build"]["seconds"] if fit["build"] else None,
                full_bytes=fit["full_bytes"],
                tile_bytes=fit["tile_bytes"],
                resident_mib=meta["resident_mib"],
                zoom_all_s=meta["zoom_build"]["seconds"],
            )
        )
        z[v] = np.mean(np.stack([standard(x) for x in raw.T]), axis=0)
        hits[v] = np.take_along_axis(mask[v.side], where[tiny, -1], axis=1).any(1)
    expected = {}
    for name, a in arms.items():
        info = {}
        d, s, call = study(a, rows, g, z, hits, info)
        cut = s[:16].max()
        assert abs(cut - meta["cut"][name]) < 1.0e-4
        if a.mode == "perm":
            assert name == MAIN.replace(".need", ".perm")
            forced = shuffle(p, len(rows) - 16, int(call[16 : len(rows)].sum()))
            assert meta["mask"] == forced
            call[16 : len(rows)] = forced
            s = np.where(call, s, z[a.x])
        last = np.where(call[tiny], hits[a.y or a.x], hits[a.x])
        expected[name] = dict(flag=s > cut, call=call, last=last, stats=d if a.mode != "perm" else None)
    return expected, usage, tiny, mask


def audit(run):
    arms = plan()
    info = read(run)
    uuid, nobs = exclusive(run)
    assert info["arms"] == json.loads(json.dumps({k: asdict(a) for k, a in arms.items()}))
    assert info["products"] == list(P) and info["batch"] == 1 and info["warm"] == 10 and not info["probe"]
    log = read_jsonl(parent_file(run, "latency.jsonl"))
    assert len(log) == info["total"] == len(arms) * (2 * 506 + 6 * 10)
    ref = config(info["quality"])
    events = defaultdict(list)
    pieces = []
    items = []
    setup = []
    off = 0
    for p in P:
        expired()
        rows, h, g, refs = groups(p)
        ids = [r["id"] for r in rows + h]
        meta = read(run, p + ".json")
        dev = rows[16:]
        n = len(dev)
        assert meta["ids"] == ids[16 : len(rows)] and meta["train"] == ids[:16]
        assert meta["references"] == [r["id"] for r in refs]
        items += dev
        data = oracle(p, ids, ref, info["scores"], arms)
        expected, usage, tiny, mask = gold(p, data, arms, rows, g, meta)
        setup.extend(usage)
        offset = 3 * P.index(p) % len(arms)
        order = list(arms)[offset:] + list(arms)[:offset]
        collected = {}
        seen = {}
        for phase in ("warm", "forward", "reverse"):
            seq = list(range(10 if phase == "warm" else n))
            if phase == "reverse":
                seq.reverse()
                order.reverse()
            for name in order:
                a = arms[name]
                truth = expected[name]
                for i in seq:
                    e = log[off]
                    off += 1
                    j = 16 + i
                    assert (e["phase"], e["product"], e["arm"], e["index"], e["id"]) == (
                        phase,
                        p,
                        name,
                        i,
                        ids[j],
                    )
                    assert (e["alert"], e["called"]) == (truth["flag"][j], truth["call"][j])
                    assert e["threshold"] == meta["cut"][name] and e["ms"] > 0 and e["cpu_ms"] >= 0
                    active = (a.x, a.y) if e["called"] else (a.x,)
                    budget(e, active)
                    err = 0.0
                    for v, obs in zip(active, e["obs"], strict=True):
                        z, values, locations, _, _ = obs
                        cfg = meta["fit"][v.name]
                        raw, coord = data[v]
                        assert locations == coord[j].tolist()
                        err = max(err, float(np.abs(raw[j] - values).max()))
                        assert abs(z - np.mean((np.asarray(values) - cfg["mu"]) / cfg["sd"])) < 1e-10
                    assert err == e["error"] and err < 2e-6
                    assert seen.setdefault((name, i), e["obs"]) == e["obs"]
                    if phase != "warm":
                        collected[name, i, phase] = e
        for name, a in arms.items():
            v = [(collected[name, i, "forward"], collected[name, i, "reverse"]) for i in range(n)]
            events[name] += v
            hit = []
            for t, j in enumerate(tiny):
                e = v[j - 16][0]
                view = a.y if e["called"] else a.x
                hit.append(mask[view.side][t, e["obs"][-1][2][-1]].any())
            np.testing.assert_array_equal(hit, expected[name]["last"])
            b = np.array([pair[0]["alert"] for pair in v])
            d = dict(
                product=p,
                arm=name,
                n=n,
                checks=2 * n + 10,
                max_error=max(e[0]["error"] for e in v),
                calls=sum(e[0]["calls"] for e in v),
                micro=b[tiny - 16].sum(),
                fp=b[g["neg"] - 16].sum(),
                tp=b[g["pos"] - 16].sum(),
                hit=sum(hit),
                alert_hit=(b[tiny - 16] & hit).sum(),
                mean_ms=np.mean([e["ms"] for pair in v for e in pair]),
            )
            stats = expected[name]["stats"]
            if stats:
                assert all(d[k] == stats[k] for k in ("micro", "fp", "tp", "hit", "alert_hit", "calls"))
                d.update({k: stats[k] for k in ("m14", "m14_hit", "roc05", "auc_all", "win")})
            pieces.append(d)
    assert len(items) == 506 and len(set(r["id"] for r in items)) == 506 and off == len(log)
    return info, uuid, nobs, events, items, pieces, setup


def report(info, parts, agg):
    q = {}
    for job in [info["quality"], *info["scores"]]:
        q.update({x["arm"]: x for x in csv.DictReader(parent_file(job, "macro.csv").open())})
    for d in agg:
        name = d["arm"]
        a = plan()[name]
        rows = [p for p in parts if p["arm"] == name]
        for field in ("micro", "fp", "tp", "calls"):
            assert d[field] == sum(p[field] for p in rows)
        for field in ("hit", "alert_hit"):
            d[field] = sum(p[field] for p in rows)
        if a.mode == "perm":
            continue
        for field in ("m14", "m14_hit", "roc05", "auc_all"):
            d[field] = np.mean([p[field] for p in rows])
        d["win"] = sum(p["win"] for p in rows)
        orig = q[a.y.source] if isinstance(a.y, ZoomView) else q[name]
        for k in ("micro", "fp", "tp", "m14", "win", "calls", "hit", "alert_hit", "m14_hit"):
            if a.mode == "all" and k in ("calls", "hit", "alert_hit", "m14_hit"):
                continue
            field = (
                {"hit": "last_hit", "alert_hit": "last_both", "m14_hit": "joint"}.get(k, k)
                if isinstance(a.y, ZoomView)
                else k
            )
            assert abs(float(orig[field]) - d[k]) < 1.0e-10, (name, k, orig[field], d[k])


def main():
    run = parents()[0]
    info, uuid, nobs, events, items, parts, setup = audit(run)
    agg, pairs = evaluate(items, events, compare)
    report(info, parts, agg)
    for d in agg:
        v = events[d["arm"]]
        ms = np.array([[e["ms"] for e in pair] for pair in v])
        call = np.array([pair[0]["called"] for pair in v])
        d["p99_ms"] = np.percentile(ms, 99)
        d["p95_piece_mean_ms"] = np.percentile(ms.mean(1), 95)
        if call.any():
            d.update(called_mean_ms=ms[call].mean(), called_p95_ms=np.percentile(ms[call], 95))
        if (~call).any():
            d.update(stopped_mean_ms=ms[~call].mean())
    for d in pairs:
        a = events[d["arm"]]
        b = events[d["base"]]
        same = np.array([x[0]["called"] and y[0]["called"] for x, y in zip(a, b, strict=True)])
        d.update(shared_calls=same.sum())
        if same.any():
            time = lambda v: np.array([[e["ms"] for e in pair] for pair in v])[same]
            d["shared_ms"] = (time(a) - time(b)).mean()
    for k, x in (("macro", agg), ("paired", pairs), ("product", parts), ("setup", setup)):
        table(k + ".csv", x)
    dump_metrics(
        [metric("DINO13b", "six-dev", r["arm"], "mean_ms", r["mean_ms"], "ms", "macro.csv") for r in agg]
    )
    save(
        "summary.json",
        dict(
            source=run,
            n=len(items),
            uuid=uuid,
            samples=nobs,
            checks=info["total"],
            repeated="Warmup excluded. Each of 506 workpieces measured forward and reverse, counts once.",
            scope="Single upload RGB in memory to host decision and original peak IDs. All views resident.",
            policy="Paired 4096 resamples within product/label/tiny, seed 704, both passes together.",
            work="patches counts tokens excluding CLS in the encoder. pixels includes the full embedding grids.",
            shuffled="Matched call count with unchanged threshold; no offline m14 for shuffled assignment.",
        ),
    )


if __name__ == "__main__":
    main()
