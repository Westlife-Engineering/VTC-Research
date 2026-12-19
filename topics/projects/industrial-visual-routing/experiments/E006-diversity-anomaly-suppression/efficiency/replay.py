"""Offline historical quality and a separate 110-image acceptance oracle. No online imports here."""
from collections import Counter, defaultdict
import numpy as np
import gzip
import math

from common_eff import *
from history_eff import ENDS, Archive, tag, original
import signals as sg


def signed(name, ph, d, keys, sources, q):
    folder = run_dir(name)
    inp = load(folder / "inputs.json")
    rec = load(folder / "accepted.json")
    assert rec["inputs"] == hashfile(folder / "inputs.json") and inp["datasets"][d][ph] == keyset(q)
    table = R / "extension" / name.replace("-", "_") / "results/signals.csv"
    assert hashfile(table) == inp["risk"]["sha256"]
    rows = csv_rows(table)
    result = {}
    for field in ("risk", "CP31"):
        stem = f"{field}-{ph}-{d}"
        path = folder / (stem + ".npy")
        assert hashfile(path) == inp["axes"][stem]
        x = np.load(path, allow_pickle=False)
        assert x.dtype == np.float64 and np.isfinite(x).all()
        if field == "CP31":
            result[field] = x
        else:
            for k in keys:
                idx, = [int(r["index"]) for r in rows if r["arm"] == k]
                result[k] = x[idx]
        sources[path] = inp["axes"][stem]
    for path in [table, folder / "inputs.json", folder / "accepted.json"]:
        sources[path] = hashfile(path)
    return result


def arrays(d, ph, q, sources):
    folder = run_dir("shape-" + tag(d, ph))
    rec, meta = load(folder / "accepted.json"), load(folder / "maps.json")
    assert rec["maps"] == hashfile(folder / "maps.json") and meta["order"] == rec["order"] == keyset(q)
    assert hashfile(folder / "normalized.npy") == meta["files"]["normalized"]
    for f in ["accepted.json", "maps.json", "normalized.npy"]:
        sources[folder / f] = hashfile(folder / f)
    data = np.load(folder / "normalized.npy", mmap_mode="r", allow_pickle=False)
    ans = {k: data[:, meta["columns"].index(k)] for k in (*sg.MEAN4, "MS0297")}
    ans["mean4"] = (ans["MS1339"] + ans["MS0025"] + ans["MS0924"] + ans["MS1266"])/4.
    if ph != "dev":
        u = signed("dual-scale", ph, d, ["MS0297", "TM0190"], sources, q)
        b = signed("peak-balance", ph, d, ["PKB0131", "TM0190"], sources, q)
        k = signed("peak-prefix", ph, d, ["K041", "K178"], sources, q)
        assert np.array_equal(u["MS0297"], ans["MS0297"]) and np.array_equal(b["TM0190"], u["TM0190"])
        assert np.array_equal(u["CP31"], b["CP31"]) and np.array_equal(u["CP31"], k["CP31"])
        ans.update(b, **k)
    return ans


def gold_route(values, k41, k178):
    """Independent offline decisions, from the original releases and full prefix sets."""
    v = values
    low = v["mean4"] < 1.2
    result = {"D": ("D", "D", 0, None),
              "P24b": ("low" if low else "high", "X_RO_2_FO" if low else "X_RO_8_FO", 192, None)}
    high_cp = v["CP31"] >= 0.435696935861624
    for key in ARM[2:]:
        l, action, x = 192, "A5_side_3", None
        if key == "P53-72463":
            if v["TM0190"] < 1.32:
                branch, action = "L", "X_RO_2_LR" if high_cp else "X_RO_2_FO"
            elif high_cp:
                branch, action = "U", "X_OO_8_FR"
            else:
                branch = "B"
        elif v["PKB0131"] < 1.255:
            alt = key == "P61-160510" and v["MS0297"] >= .75
            branch, action = "L", "X_RO_2_FO" if alt else "X_RO_2_LR"
        elif not high_cp:
            branch = "B"
        else:
            branch = "U"
            if key == "P61-36231":
                x, l, alt = int(k41), 233, k41 < 1
            else:
                x, l, alt = int(k178), 370, k178 >= 4
            action = "X_OO_8_FO" if alt else "X_OO_8_FR"
        result[key] = (branch, action, l, x)
    return result


def rank_metrics(y, scores):
    """Descending, tied positives and negatives enter together. AUROC ties count one half."""
    labels = np.asarray(y, int)
    order = np.argsort(-scores, kind="stable")
    last = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    tp = np.cumsum(labels[order])[last]
    fp = last+1-tp
    assert tp[-1] and fp[-1]
    ap = np.sum(np.diff(np.r_[0, tp]) * tp/(last+1))/tp[-1]
    auc = np.sum(np.diff(np.r_[0, fp]) * (tp+np.r_[0, tp[:-1]]))/(2.*tp[-1]*fp[-1])
    return float(auc), float(ap)


def ground_truth(sources):
    path = X / "results/overview/fixed.csv"
    corner = X / "coupled_axes/results/corners.csv"
    short = X / "normal_switch/results/comparison/representatives.csv"
    long = X / "peak_prefix/results/comparison/representatives.csv"
    for f in (path, corner, short, long):
        sources[f] = source_check(f)["sha256"]
    fixed = {r["arm"]: r for r in csv_rows(path)}
    targets = {"D": fixed["D"]}
    items = [r for r in csv_rows(corner) if (r["rect"], r["index"], r["signal"], r["t"]) ==
             ("CA0212", "11798", "mean4", "1.2")]
    assert len(items) == 7
    targets[sg.P24] = {dict(V="VisA", M="MVTec", K="KSDD2")[r["metric"][0]] + "_"
        + {"ap":"AP", "auroc":"AUROC"}.get(r["metric"][2:], r["metric"][2:]): r["left"] for r in items}
    p53, = [r for r in csv_rows(short) if r["position"] == "72463"]
    assert p53["t_sample"] == "1.32" and p53["risk"] == "TM0190" and p53["mask_index"] == "4"
    targets[sg.P53] = p53
    for a in ARM[3:]:
        pos = a.split("-")[1]
        row, = [r for r in csv_rows(long) if r["position"] == pos]
        assert row["signal"] == "PKB0131" and float(row["u"]) == sg.CP and int(row["k"]) == sg.WIDTH[a]
        assert float(row["t"]) == 1.255 and row["low_id"] == ("0" if a == sg.SHORT else "28")
        targets[a] = row
        for d in DS:
            for metric in ("micro", "fp", "tp", "AUROC", "AP"):
                field = d + "_" + metric
                assert abs(float(row[field])-float(fixed[pos][field])) <= 1.e-12
    return targets


def calibrate(rows, a):
    v = np.array([r["arms"][a]["s"] for r in rows], dtype=np.float64)
    cut = float(np.sort(v)[(95*len(rows)+99)//100-1])
    assert np.sum(v > cut) <= len(rows)//20
    return cut


def counts(q, a):
    return dict(n=len(q), normal=sum(r["gold"] == 0 for r in q), positive=sum(r["gold"] == 1 for r in q),
        micro_n=sum(r["micro"] for r in q), micro=sum(r["micro"] and r["arms"][a]["alarm"] for r in q),
        fp=sum(not r["gold"] and r["arms"][a]["alarm"] for r in q),
        tp=sum(r["gold"] and r["arms"][a]["alarm"] for r in q))


def quality(rows, products, targets):
    sums, per_product = [], []
    elapsed = {a: 0. for a in ARM}
    for d in DS:
        subsets = {p: {ph: [r for r in rows[d, ph] if r["product"] == p] for ph in ("cal", "test")}
                   for p in products if p.startswith(d + "/")}
        for a in ARM:
            local, test = [], rows[d, "test"]
            for product, parts in subsets.items():
                cal, q = parts["cal"], parts["test"]
                start = time()
                cut = calibrate(cal, a)
                elapsed[a] += time()-start
                products[product]["cuts"][a] = cut
                for r in cal + q:
                    r["arms"][a]["alarm"] = r["arms"][a]["s"] > cut
                roc, ap = rank_metrics([r["gold"] for r in q], np.array([r["arms"][a]["s"] for r in q]))
                info = dict(dataset=d, method=a, product=product, cal=len(cal), threshold=cut,
                            **counts(q, a), AUROC=roc, AP=ap)
                local.append(info)
                per_product.append(info)
            row = dict(dataset=d, method=a, products=len(local), cal=len(rows[d, "cal"]), **counts(test,a),
                       AUROC=float(np.mean([u["AUROC"] for u in local])), AP=float(np.mean([u["AP"] for u in local])))
            assert (row["micro_n"], row["normal"]) == {"VisA": (722, 962), "MVTec": (123, 467), "KSDD2": (8, 894)}[d]
            errors = {}
            for key in ("micro", "fp", "tp", "AUROC", "AP"):
                source = d+"_"+key
                if source not in targets[a]:
                    assert a == sg.P24
                    continue
                errors[key] = abs(row[key] - float(targets[a][source]))
                require(errors[key] <= (1.e-12 if key in ("AUROC", "AP") else 0),
                        f"point mismatch: {row}, {key}, {targets[a][source]}")
            print("verified", d, a, row["micro"], row["fp"], row["AUROC"], row["AP"], flush=True)
            sums.append(dict(**row, verified_fields=" ".join(errors), max_abs_error=max(errors.values())))
    return sums, per_product, elapsed


def product_stats(stock, sources):
    products = {}
    for product, lib in stock.items():
        d, cat = product.split("/")
        folder = R / "extension/adaptive/library" / (d+"-"+cat)
        ack = load(folder / "accepted.json")
        path = folder / "normal.npy"
        assert ack["order"] == lib["keyset"] and ack["references"] == lib["n"]
        assert ack["bank"] == lib["sha256"] and ack["parent"] == load(HISTORIC)["inference_sha256"]
        assert ack["sources"] == hashfile(X / "adaptive/normal_support.py")
        assert ack["maps"] == ["a0", "a2_block8", "a2_block16", "a2_block24"]
        assert hashfile(path) == ack["sha256"]
        sources[path], sources[folder/"accepted.json"] = ack["sha256"], hashfile(folder/"accepted.json")
        normal = np.load(path, allow_pickle=False)
        t0 = time()
        values = sg.fit(normal)
        products[product] = dict(stats={k: [v.tolist() for v in vals] for k,vals in values.items()},
            fit_s=time()-t0, normal_sha=ack["sha256"], normal_bytes=path.stat().st_size,
            loo_wall_s=ack["end"]-ack["start"], loo_cpu_s=ack["cpu_seconds"], cuts={})
    return products


def reconstruct(d, ph, evidence, products, sources):
    name = tag(d, ph)
    q = cohort(d, ph)[1]
    assert evidence["keyset"] == keyset(q)
    saved = evidence["private"]
    assert hashfile(saved["path"]) == saved["sha256"]
    x = np.load(saved["path"])
    scores, prefixes = x["scores"], x["prefix"]
    orig = arrays(d, ph, q, sources)
    maps = np.load(R/"extension/adaptive/maps"/name/"input.npy", mmap_mode="r")[:, :4]
    if ph != "dev":
        assert np.array_equal(orig["K041"], prefixes[:, 0]) and np.array_equal(orig["K178"], prefixes[:, 1])
    for cat in sorted({s["category"] for s in q}):
        pos = np.array([i for i, s in enumerate(q) if s["category"] == cat])
        stats = sg.coefficients(products[d+"/"+cat]["stats"])
        values = sg.fields(maps[pos], stats)
        for k, v in values.items():
            if k not in orig:
                assert ph == "dev"
                orig[k] = np.full(len(q), np.nan)
            if ph == "dev" and k in ("CP31", "PKB0131", "TM0190"):
                orig[k][pos] = v
            require(np.array_equal(v.view(np.uint64), orig[k][pos].view(np.uint64)), f"FP64 {name} {cat} {k}")
    out = []
    for i, sample in enumerate(q):
        vals = {k: float(v[i]) for k,v in orig.items() if k not in ("K041", "K178")}
        policy = gold_route(vals, *prefixes[i])
        arms = {}
        for a, (branch, act, steps, diff) in policy.items():
            if a != "D":
                b, k = sg.gate(a, vals)
                assert branch == b and act == (sg.decide(a, diff) if k is None else k)
            arms[a] = dict(branch=branch, action=act, steps=steps, x=diff, s=float(scores[i, ENDS.index(act)]))
        out.append(dict(id=sample["id"], product=d+"/"+sample["category"], split=ph, group=sample["group_id"],
            gold=sample["gold"], micro=bool(sample.get("micro")), signals=vals, arms=arms,
            maps_sha=sha(maps[i].tobytes())))
    return out


def oracle(rows, products, timing, folder):
    hist = Archive()
    by_id = {s["id"]: s for d, ph in rows for s in cohort(d, ph)[1]}
    inventory = {r["id"]:r for items in rows.values() for r in items}
    assert len(inventory) == len(by_id) == 17030
    ids = [r["id"] for r in timing["warm"] + timing["timed"]]
    dev = [min(r["id"] for r in rows["KSDD2","dev"] if r["gold"] == y) for y in (0, 1)]
    checks = {sid:list(ARM) for sid in dev + ids}
    for a in ARM[1:]:
        used = {inventory[sid]["arms"][a]["action"] for sid in ids}
        for act in sorted(set(sg.POLICIES[a]["actions"]) - used):
            sid = min(r["id"] for r in inventory.values()
                      if r["split"] == "test" and r["arms"][a]["action"] == act)
            checks.setdefault(sid, []).append(a)
    extra = [s for s in checks if s not in ids + dev]
    seeds = dict(dev=dev, cohort=ids, extra=extra, checks=checks, fixed=timing["fixed"][0]["id"])
    epoch = {}
    for sid, wanted in checks.items():
        s, r = by_id[sid], inventory[sid]
        ends, prior, crossed = original(s, hist)
        route = {}
        for a in wanted:
            rec = r["arms"][a]
            endpoint = ends[rec["action"]]
            assert endpoint["s"] == rec["s"]
            prediction = rec["s"] > products[r["product"]]["cuts"][a]
            compare = dict(**rec)
            if s["split"] != "dev":
                assert compare["alarm"] == prediction
            compare["alarm"] = prediction
            if a in sg.WIDTH and rec["branch"] == "U":
                compare["prefixes"] = {z: ends[z]["selection_order"][:sg.WIDTH[a]] for z in (sg.FR, sg.FO)}
            route[a] = dict(route=compare, endpoint=endpoint)
        epoch[sid] = dict(methods=route, mapping=prior["mapping"], library=crossed["library"],
                          signals=r["signals"], maps_sha=r["maps_sha"], bank=prior["bank"])
    with gzip.open(folder / "oracle.json.gz", "xb", compresslevel=3) as out:
        out.write(encode(epoch))
    put(folder / "schedule.json", seeds)
    return seeds


def main():
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    begin = time()
    path = U / "replays" / run_id()
    path.mkdir(parents=True)
    sources = {}
    raw = load(U / "historical.json")
    assert tuple(raw["columns"]) == ENDS
    historic = {r["name"]:r for r in raw["raw"]}
    assets = load(U / "assets.json")
    targets = ground_truth(sources)
    products = product_stats(assets["banks"], sources)
    data = {}
    for ph in ("cal", "test", "dev"):
        for d in DS if ph != "dev" else ("KSDD2",):
            data[d, ph] = reconstruct(d, ph, historic[tag(d, ph)], products, sources)
    sums, details, elapsed = quality(data, products, targets)
    put(path / "products.json", products)
    with gzip.open(path / "observations.jsonl.gz", "xb", compresslevel=3) as out:
        for records in data.values():
            for r in records:
                out.write(encode(r)+b"\n")
    schedule = oracle(data, products, assets["timing"], path)
    rows_csv(path/"quality.csv", sums)
    rows_csv(path/"calibration.csv", details)
    print("checks", len(schedule["cohort"]), "extra", schedule["extra"], "dev", schedule["dev"])
    receipt(U / "replay.json", dict(start=begin, seconds=time()-begin,
        inputs={str(f): h for f,h in sources.items()}, sources=[ref(U/"historical.json"), ref(U/"assets.json")],
        scripts=[ref(f) for f in (F/"replay.py", F/"signals.py")], offline_cut_seconds=elapsed,
        products=28, calibration=11508, test=4891, dev=631, status="verified",
        files={f.name:ref(f) for f in sorted(path.iterdir())}))


if __name__ == "__main__":
    main()
