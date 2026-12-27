"""V05-cost. Early truncation of the DINO5 local upper-bound ordering on V03 maps."""
import csv

import numpy as np

from common import expired, paired, parent_file, save, sha
from crossdata.records import CATS, LOCK, samples
from scorecard import parents, read, table
from smalltower.bounds import MARGIN, simulate, score, reduce_order
from vfive.predict import SIDES, SUPPORT
from vfive.score import conditions
from crossdata.score import reduce_table

SCORE = "20261226T231040Z-gpu39-fa5b66b1eb2d4a5faa19dfd0b926942e"


def certify(upper, truth, k):
    index = np.argsort(-upper.reshape(len(upper),-1),kind="stable",axis=1)
    keep = np.zeros_like(index,dtype=bool)
    np.put_along_axis(keep, index[:,:k], True, axis=1)
    keep = keep.reshape(upper.shape)
    lower = np.where(keep,truth,-MARGIN)
    higher = np.where(keep,truth,upper)
    return lower, higher


def effects(run, s, ref, rows, routes):
    p = ref[0]["product"]
    d = read(run)
    assert d["manifest_sha256"]==LOCK and d["product"]==p and tuple(d["support"])==SUPPORT
    assert [r["id"] for r in ref]==d["refs"] and [r["id"] for r in rows]==d["ids"]
    checks = [r for r in csv.DictReader(parent_file(run,"checks.csv").open()) if int(r["side"])==s]
    paired(checks,rows)
    data = np.load(parent_file(run,f"{s}.npy"),allow_pickle=False)
    assert all(r["sha"]==sha(v.tobytes()) for r,v in zip(checks,data,strict=True))
    a, b = data[:,1], data[:,2]
    full = score(b)
    cut = max(full[:16])
    order = reduce_order(b)
    route = simulate(a,b,cut,"patch",MARGIN)
    for j,r in enumerate(rows[16:],16):
        old = routes[r["group"],r["source_lighting"],f"dino-{s}-global-2"]
        assert all(int(old[k])==v[j] for k,v in route.items())
    out = []
    for k in (64,256):
        low,high = certify(a.astype(float)+MARGIN,b,k)
        approx,hi = score(low),score(high)
        pred_order = reduce_order(low)
        approx_cut = max(approx[:16])
        assert approx_cut<=cut and (approx<=full).all() and (full<=hi).all()
        exact = approx==full
        same = (pred_order==order).all(axis=1)
        done = (approx>cut)|(hi<=cut)
        assert np.array_equal(route["binary"]<=k,done)
        assert np.all(exact[route["exact"]<=k]) and np.all(same[route["exact"]<=k])
        if k==64:
            assert np.array_equal(exact,route["eq64"])
        for i,r in enumerate(rows[16:],16):
            base,bounded,refit = full[i]>cut,approx[i]>cut,approx[i]>approx_cut
            y = bool(r["label"])
            assert not bounded or base
            assert not done[i] or bounded==base
            out.append(dict(product=p,group=r["group"],light=r["source_lighting"],side=s,k=k,
                cut=float(cut),approx_cut=float(approx_cut),y=int(y),tiny=int(r["tiny"]),deficit=float(full[i]-approx[i]),
                score_changed=int(not exact[i]),location_changed=int(not same[i]),need_more=int(route["exact"][i]>k),
                alarm_unresolved=int(not done[i]),baseline=int(base),refit=int(refit),original_cut=int(bounded),
                tp_lost=int(y and base and not bounded),fp_cleared=int(not y and base and not bounded),
                tp_refit_up=int(y and refit and not base),tp_refit_down=int(y and base and not refit),
                fp_refit_up=int(not y and refit and not base),fp_refit_down=int(not y and base and not refit),
                tiny_lost=int(r["tiny"] and base and not bounded),
                exact=int(route["exact"][i]),binary=int(route["binary"][i])))
    return out


def summarize(blocks,keys):
    reduced = reduce_table(blocks,keys)
    for r in reduced:
        part = [v for v in blocks if all(v[k]==r[k] for k in keys)]
        r["n"] = len(part)
        r["max_deficit"] = max(v["deficit"] for v in part)
        for k in ("y tiny score_changed location_changed need_more alarm_unresolved baseline refit original_cut "
                  "tp_lost fp_cleared tp_refit_up tp_refit_down fp_refit_up fp_refit_down tiny_lost").split():
            r[k] = sum(v[k] for v in part)
        if "product" not in keys:
            del r["cut"],r["approx_cut"]
    return reduced


def main():
    assert parents()==[SCORE,"20261226T231227Z-gpu39-a773b28a578a4b27a01842bc5d9f6541"]
    score_info = read(SCORE)
    assert score_info["manifest"]==LOCK
    known = {read(run)["product"]:run for run in score_info["parents"][1:]}
    routes = {(r["group"],r["light"],r["arm"]):r for r in csv.DictReader(parent_file(SCORE,"routes.csv").open())}
    assert set(known)==set(CATS) and len(routes)==542*4
    results = []
    for p in CATS:
        ref,rows = samples(p)
        for s in SIDES:
            expired()
            results.extend(effects(known[p],s,ref,rows,routes))
    table("truncation.csv",results)
    table("fixed_lights.csv",summarize(results,["product","side","k","light"]))
    grouped = conditions(results,["product","group","side","k"])
    assert len(grouped)==87*len(SIDES)*2*2
    table("fixed_products.csv",summarize(grouped,["product","side","k","condition"]))
    pooled = summarize(grouped,["side","k","condition"])
    assert all((r["y"],r["tiny"],r["n"])==(60,35,87) for r in pooled)
    table("fixed.csv",pooled)
    save("summary.json",dict(parent=SCORE,checks=len(routes),margin=MARGIN,
        action="DINO5 local 3x3, truncate after first k patches ranked by local upper bound, global scores for those k",
        denominator="regular scenes once, shifted scenes averaged, count flips out of 87 scenes",
        location="ordered pair of selected merged cell IDs differs, with no masks",
        caution="same development set, no t4 measurements, no speed claim"))


if __name__=="__main__":
    main()
