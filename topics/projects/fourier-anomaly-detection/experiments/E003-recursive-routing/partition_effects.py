"""D104j. A-only signed contrasts of assignment, representation and calibration."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

MODES = ("dp", "shift", "uniform", "gain", "risk")
NAMES = tuple(f"m104_{m}_{op}" for m in MODES for op in ("mean", "medoid")) + (
    "m104_static_mean", "uniform")
MATCHED = tuple(zip(NAMES[::2], NAMES[1::2]))
LAYOUTS = (("dp", "shift"), ("dp", "uniform"), ("dp", "gain"),
           ("gain", "risk"), ("gain", "uniform"), ("risk", "uniform"))
PAIRS = tuple(dict.fromkeys((*MATCHED,
    *((f"m104_{a}_{op}", f"m104_{b}_{op}") for a,b in LAYOUTS for op in ("mean","medoid")),
    *((a,b) for a in NAMES[:-2] for b in NAMES[-2:]))))
FACTORS = dict(allocation_merge=["m104_shift_medoid","m104_dp_medoid","m104_shift_mean","m104_dp_mean"],
               distortion_merge=["m104_risk_medoid","m104_gain_medoid","m104_risk_mean","m104_gain_mean"])
METRICS = {"tiny":"tiny_recall", "anomaly":"recall", "normal":"fpr"}
TABLES = ("cuts", "arms", "pairs", "interaction", "leave_product")


def config(name="D104j"):
    return dict(name=name, kind="analysis", program="partition_effects.py",
                parents=["R104","R01","S104","D101f"], pred=["R104","R01"],
                samples=["A","calibration"], decision="records/D104j.md",
                code=["partition_check.py","partition_verify.py","paired.py","test_partition_effects.py"],
                arms=list(NAMES), pairs=[list(p) for p in PAIRS], factorials=FACTORS,
                outputs=["summary.json", "cases.jsonl", *(t+".csv" for t in TABLES)],
                reserve_bytes=100_000_000)


def threshold(scores):
    assert scores.ndim == 2 and len(scores) and np.isfinite(scores).all()
    return np.sort(scores, axis=0)[len(scores)-len(scores)//20-1]


def target(s):
    if not s["label"]:
        return None
    ids, areas = s["target"]
    assert 0 < len(ids) == len(set(ids)) == len(areas)
    assert all(type(i) is int and 0 <= i < 576 for i in ids)
    assert all(math.isfinite(a) and a > 0 for a in areas)
    # Exact relative area weights of the stored binary floats. The common
    # denominator is a power of two. No rounding to nominal pixel counts.
    ratios = [float(a).as_integer_ratio() for a in areas]
    denom = max(b for _,b in ratios)
    weights = [a*(denom//b) for a,b in ratios]
    return ids, areas, weights


def geometry(mask, anchors, members, counts=None, loss=None):
    assert members.shape == (192,4) and anchors.shape == (192,)
    valid = members >= 0
    size = valid.sum(axis=1)
    assert np.array_equal(np.sort(members[valid]), np.arange(576))
    assert (members[~valid] == -1).all() and (members == anchors[:,None]).any(axis=1).all()
    assert (np.diff(anchors) > 0).all()
    g = {f"clusters_{k}": int((size == k).sum()) for k in range(1,5)}
    if counts is not None:
        assert counts.shape == (144,) and counts.sum() == 192 and np.all((1 <= counts) & (counts <= 4))
        assert math.isfinite(loss) and loss >= 0
        g.update(sse=loss, **{f"blocks_{k}": int((counts == k).sum()) for k in range(1,5)})
    else:
        assert loss is None
    if mask is None:
        return g, (None,None,None)
    ids, area, weights = mask
    sizes = np.empty(576, int)
    sizes[members[valid]] = np.repeat(size,size)
    keep = set(anchors.tolist())
    hit = sum(i in keep for i in ids)
    coverage = sum(w for i,w in zip(ids,area) if i in keep)/sum(area)
    # In units of 1/12 of the common area weight, exact for all cluster sizes.
    den = 12*sum(weights)
    anchor = 12*sum(w for i,w in zip(ids,weights) if i in keep)
    singleton = 12*sum(w for i,w in zip(ids,weights) if sizes[i] == 1)
    avg = sum(w*(12//int(sizes[i])) for i,w in zip(ids,weights))
    assert 0 <= singleton <= min(anchor,avg) <= max(anchor,avg) <= den and 4*avg >= den
    g.update(anchor_hits=hit, defect_cells=len(ids), anchor_any=int(hit>0), anchor_all=int(hit==len(ids)),
             anchor_share=anchor/den, singleton_share=singleton/den, inverse_size_share=avg/den,
             _anchor=anchor, _avg=avg)
    if counts is not None:
        g["split_share"] = sum(w for i,w in zip(ids,weights)
                               if counts[(i//48)*12 + (i%24)//2] > 1)/sum(weights)
    return g, (hit,len(ids),coverage)


def _reading(r, s, signature, anchors, evidence):
    assert all(r[k] == s[k] for k in ("id","role","sha256"))
    assert all(r[k] == v for k,v in signature.items())
    assert r["k"] == 192 and r["selected"] == anchors.tolist() and len(r["position_hash"]) == 64
    assert math.isfinite(r["score"]) and r["score"] == r["yes"] - r["no"]
    assert (r["hit"],r["defect"],r["coverage"]) == evidence


def _source(st,state):
    cfg = config(state["name"])
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == "" and state["config"] == cfg
    assert state["samples"] == {k:st.sha(st.manifest(k)) for k in cfg["samples"]}
    roots, meta, paths = {}, {}, {}
    for j,tag in enumerate(cfg["parents"]):
        root,f,reg,files = st.info(tag)
        assert root.name == state["parents"][j] and reg["receipt"] == state["receipts"][tag]
        assert all(f["samples"][k] == v for k,v in state["samples"].items())
        roots[tag],meta[tag],paths[tag] = root,f,files
    r,sc = meta["R104"],meta["S104"]
    assert r["config"]["level"] == "complete" and r["config"]["arms"] == list(NAMES[:-1])
    assert r["config"]["cache_run"] == r["config"]["reference_run"] == roots["R01"].name
    assert r["cpu"]["D101f"] == dict(run_id=roots["D101f"].name,receipt=state["receipts"]["D101f"])
    assert meta["D101f"]["receipts"]["R01"] == state["receipts"]["R01"]
    assert sc["config"]["pred"] == ["R01","R104"]
    assert sc["receipts"] == {t:state["receipts"][t] for t in cfg["pred"]}
    for name in ("partition_verify.py","partition_check.py"):
        assert r["code"][name] == state["code"][name]
    assert sc["code"]["paired.py"] == state["code"]["paired.py"]
    assert all(paths[t] and all(Path(p).name=="predictions.jsonl" for p in paths[t]) for t in cfg["pred"])
    return roots,r,paths


def load(state):
    import study as st
    import paired
    import partition_verify as pv
    from verify_run import readlines

    roots,f,paths = _source(st,state)
    assert pv.ARMS == list(NAMES[:-1]) and tuple(pv.MODES) == MODES
    samples = paired.manifests(st.manifest("A"),st.manifest("calibration"))
    risk = pv.source(f)
    root = roots["R01"]
    assert st.sha(root/"cache_index.json") == st.get(root/"review.json")["details"]["cache_index"]
    cache = st.get(root/"cache_index.json")
    assert cache.keys() == risk.keys() == samples.keys() and len(samples) == 12221
    static = {}
    for path in paths["R01"]:
        st.check_stop()
        for rec in readlines(path):
            sid = rec["id"]
            assert sid in samples
            if rec["arm"] != "uniform":
                continue
            assert sid not in static
            g,ev = geometry(target(samples[sid]), pv.STATIC,pv.STATIC_GROUP)
            _reading(rec,samples[sid],cache[sid]["signature"],pv.STATIC,ev)
            static[sid] = rec["score"],rec["position_hash"],g,ev
    assert static.keys() == samples.keys()
    data = []
    root = roots["R104"]
    checks = st.get(root/"audit_files.json")
    for file in map(Path, paths["R104"]):
        proof,done = file.parent/"plans.jsonl", file.parent/"done.json"
        assert st.sha(done) == checks[str(done.relative_to(root))]
        receipt = st.get(done)
        assert receipt["run_id"] == root.name and receipt["arms"] == pv.ARMS
        assert set(receipt["files"]) == {str(file),str(proof)}
        assert receipt["files"][str(proof)] == dict(sha256=st.sha(proof),bytes=proof.stat().st_size)
        order = []
        predictions = readlines(file)
        for record in readlines(proof):
            if len(order)%100 == 0:
                st.check_stop()
            sid = record["id"]
            s,ref = samples[sid],cache[sid]
            assert sid == ref["id"] and ref["image"] == s["sha256"] and record["cache_sha"] == ref["file"]
            base,center,sg,sev = static.pop(sid)
            order.append(sid)
            plans,_ = pv.recover(record,risk[sid])
            mask = target(s)
            pairs = [geometry(mask,p.anchors,p.members,p.counts,p.loss)
                     for p in (plans[m] for m in MODES)] + [(sg,sev)]
            scores,positions,active = [],[],[]
            for j,arm in enumerate(pv.ARMS):
                r = next(predictions)
                m,how = pv.CASES[arm]
                assert r["arm"] == r["readout_arm"] == arm and (r["branch"],r["how"]) == (m,how)
                anchors = pv.STATIC if m == "static" else plans[m].anchors
                _reading(r,s,ref["signature"],anchors,pairs[j//2][1])
                scores.append(r["score"])
                positions.append(r["position_hash"])
                active.append(r["active_sha"])
            positions.append(center)
            assert positions[::2] == positions[1::2]
            scores.append(base)
            data.append(dict(id=sid,group=s["group_id"],dataset=s["dataset"],product=s["product"],
                             role=s["role"],size=paired.label(s),scores=scores,
                             positions=positions,active=active,
                             layouts=[g for g,_ in pairs] if s["role"]=="A" else None))
        assert next(predictions,None) is None and len(order) == receipt["images"]
        assert receipt["rows"] == receipt["primary_forwards"] == len(pv.ARMS)*len(order)
        assert receipt["id_hash"] == st.digest(order)
    assert not static and sum(r["role"] == "A" for r in data) == 2381
    summary = st.get(st.path_for("S104","out/summary.json"))
    details = st.get(st.path_for("S104","out/details.json"))
    assert summary["split"]=="A" and summary["seed"]==42 and summary["resamples"]==2000
    assert summary["design"]["factorials"] == FACTORS
    assert all(summary["selected_counts"][a] == 192 for a in NAMES)
    assert set(PAIRS) <= set(map(tuple,summary["design"]["pairs"]))
    return sorted(data,key=lambda x:x["id"]),summary,details


def _rate(delta,n):
    return 100*float(delta)/n if n else None


def _check(point, expected):
    if expected is None:
        assert point is None
    else:
        assert math.isclose(point,expected,rel_tol=0,abs_tol=1e-10), (point,expected)


def _index(rows,*keys):
    index = {tuple(r[k] for k in keys):r for r in rows}
    assert len(index)==len(rows)
    return index


def _summarize_arm(meta, arm, layouts, scores, cuts):
    row = dict(meta,arm=arm)
    if not layouts:
        return row
    row.update(alarm=int((scores>cuts).sum()), at_cut=int((scores==cuts).sum()),
               score_avg=scores.mean())
    for key in layouts[0]:
        if not key.startswith("_"):
            row[key+"_avg"] = math.fsum(x[key] for x in layouts)/len(layouts)
    if meta["size"] != "normal":
        row.update(any_n=sum(x["anchor_any"] for x in layouts), all_n=sum(x["anchor_all"] for x in layouts))
        proxy = "inverse_size_share" if arm.endswith("_mean") else "anchor_share"
        row["input_proxy_avg"] = row[proxy+"_avg"]
    return row


def changes(meta, pair, score, cuts, positions, active, groups, proxy):
    """Compare actual calls to the path reference -> new rows -> new cutoff."""
    a,b = pair
    i,j = NAMES.index(a),NAMES.index(b)
    row = dict(meta,candidate=a,reference=b)
    if not len(score):
        return row, {}
    x,r = score[:,i],score[:,j]
    p = positions[:,i] == positions[:,j]
    if pair in MATCHED:
        assert p.all()
    row.update(same_position=p.sum(),higher=(x>r).sum(),lower=(x<r).sum(),equal=(x==r).sum(),
               score_delta_avg=(x-r).mean(),abs_delta_avg=np.abs(x-r).mean(),
               cut_delta_avg=(cuts[:,i]-cuts[:,j]).mean())
    if max(i,j) < active.shape[1]:
        same = p & (active[:,i] == active[:,j])
        assert np.all(~same | (x==r))
        row.update(same_input=same.sum(), changed_input_tied=(~same & (x==r)).sum())
    ref = r > cuts[:,j]
    fixed = x > cuts[:,j]
    own = x > cuts[:,i]
    row.update(ref_alarm=ref.sum(),cut_up=(own & ~fixed).sum(),cut_down=(fixed & ~own).sum(),
               cut_only=((own != ref) & (fixed == ref)).sum(),
               canceled=((own == ref) & (fixed != ref)).sum(),
               same_score_flip=((x == r) & (own != ref)).sum())
    assert row["cut_only"]+row["canceled"] == row["cut_up"]+row["cut_down"]
    flags = {}
    for key,current in (("fixed",fixed),("own",own)):
        up,down = current & ~ref, ref & ~current
        won,lost = (down,up) if meta["size"]=="normal" else (up,down)
        row[key+"_alarm"] = current.sum()
        row[key+"_rescued"], row[key+"_lost"] = won.sum(),lost.sum()
        row[key+"_changed_groups"] = len(set(groups[won|lost]))
        row[key+"_pp"] = _rate(up.sum()-down.sum(),len(x))
        flags[key+"_lost"] = lost
    if proxy is not None:
        # Exact integer comparisons within an image. No cross-image ratios.
        better = proxy[:,i] > proxy[:,j]
        worse = proxy[:,i] < proxy[:,j]
        row.update(proxy_up=better.sum(),proxy_down=worse.sum(),
                   up_score_not_higher=(better & (x<=r)).sum(),
                   up_missed=(better & ~own).sum(),up_own_lost=(better & ref & ~own).sum(),
                   up_fixed_lost=(better & ref & ~fixed).sum(),
                   up_own_rescued=(better & ~ref & own).sum(),
                   down_own_rescued=(worse & ~ref & own).sum())
        flags.update(up_missed=better & ~own,up_lost_both=better & ref & ~own & ~fixed)
    return row, flags


def interactions(scores,cuts):
    """Column order low medoid, high medoid, low mean, high mean."""
    def did(x):
        x = x.astype(np.int8) if x.dtype.kind=="b" else x
        return (x[:,3]-x[:,2])-(x[:,1]-x[:,0])
    own = did(scores>cuts)
    matched = did(scores>cuts[:,[0,1,0,1]])
    return dict(own=own,matched=matched,common=did(scores>cuts[:,[0]]),
                recalibration=own-matched,raw=did(scores))


def _effects(meta,s,cuts,factor):
    ii = [NAMES.index(a) for a in FACTORS[factor]]
    row = dict(meta,factorial=factor)
    if len(s):
        for key,v in interactions(s[:,ii],cuts[:,ii]).items():
            row[key+"_pos"] = (v>0).sum()
            row[key+"_neg"] = (v<0).sum()
            if key=="raw":
                row["score_interaction_avg"] = v.mean()
            else:
                row[key+"_net"] = int(v.sum())
                row[key+"_pp"] = _rate(v.sum(),len(v))
    return row


def _verify(report, arms, pairs, effects, metric):
    q = _index(report["quality"],"arm")
    p = _index(report["pairs"],"candidate","reference")
    e = _index(report["effects"],"factorial","effect")
    for row in arms:
        v = q[row["arm"],]
        n = row["n"]
        assert v["denominator"][metric]==n and v["numerator"][metric]==row.get("alarm",0)
        _check(v[metric]["point"],_rate(row.get("alarm",0),n))
        if metric != "fpr":
            for event in ("any","all"):
                key = ("tiny_" if metric=="tiny_recall" else "")+event
                assert v["denominator"][key]==n and v["numerator"][key]==row.get(event+"_n",0)
    bypair = _index(pairs,"candidate","reference")
    for key,row in bypair.items():
        v = p[key]
        _check(v[metric]["point"],row.get("own_pp"))
        _check(v["fixed_threshold"][metric]["point"],row.get("fixed_pp"))
        assert v["transitions"][metric]==dict(n=row["n"],rescued=int(row.get("own_rescued",0)),
                                               lost=int(row.get("own_lost",0)))
    for row in effects:
        factor = row["factorial"]
        _check(e[factor,"interaction"][metric]["point"],row.get("own_pp"))
        a,b,c,d = FACTORS[factor]
        for key,version in (("own","own"),("matched","fixed")):
            high,low = bypair[d,b],bypair[c,a]
            value = high.get(version+"_alarm",0)-high.get("ref_alarm",0)
            value -= low.get(version+"_alarm",0)-low.get("ref_alarm",0)
            assert value == row.get(key+"_net",0)


def _cases(meta, data, index, pair, flags, scores, cuts):
    # One trace per event, lexicographically first ID. Never exported.
    i,j = (NAMES.index(a) for a in pair)
    for event,mask in flags.items():
        where = np.flatnonzero(mask)
        if not len(where):
            continue
        k = int(index[where[0]])
        sample = data[k]
        entry = dict(dataset=meta["dataset"],product=meta["product"],size=meta["size"],
                     id=sample["id"],group_id=sample["group"],event=event)
        for label,col in (("candidate",i),("reference",j)):
            layout = sample["layouts"][col//2]
            entry[label] = dict(arm=NAMES[col],score=float(scores[k,col]),cut=float(cuts[k,col]),
                position_hash=sample["positions"][col],
                active_sha=sample["active"][col] if col<len(sample["active"]) else None,
                geometry={key:v for key,v in layout.items() if not key.startswith("_")})
        yield entry


def _leave(tables,base,remove,check):
    """Products have disjoint calibration sets. Removing one never changes the others' cuts."""
    for typ in ("pairs","interaction"):
        for full,part in zip(base[typ],remove[typ],strict=True):
            ds,size,prod = full["dataset"],full["size"],part["product"]
            assert part["dataset"]==ds and part["size"]==size
            n = full["n"]-part["n"]
            r = dict(dataset=ds,removed=prod,size=size,n=n,groups=full["groups"]-part["groups"])
            if typ == "pairs":
                a,b = full["candidate"],full["reference"]
                assert (a,b)==(part["candidate"],part["reference"])
                r.update(candidate=a,reference=b)
                for key in ("own","fixed"):
                    def net(t):
                        return t.get(key+"_alarm",0) - t.get("ref_alarm",0)
                    r[key+"_pp"] = _rate(net(full)-net(part),n)
                if size in METRICS:
                    _check(check[ds,prod,a,b][METRICS[size]],r["own_pp"])
            else:
                assert full["factorial"] == part["factorial"]
                r.update(factorial=full["factorial"])
                for key in ("own","matched","common"):
                    r[key+"_pp"] = _rate(full.get(key+"_net",0)-part.get(key+"_net",0),n)
            r["all_own_pp"] = full.get("own_pp")
            if n:
                r["reversed"] = int(r["own_pp"]*r["all_own_pp"] < 0)
            tables["leave_product"].append(r)


def summarize(data,summary,details):
    reports = _index(details["products"],"dataset","product")
    deletion = _index(details["leave_product"],"dataset","removed","candidate","reference")
    groups = defaultdict(list)
    for i,r in enumerate(data):
        groups[r["dataset"],r["product"],r["role"]].append(i)
    assert set(groups)=={(*k,role) for k in reports for role in ("A","calibration")}
    tables = {name:[] for name in TABLES}
    cases = []
    scores = np.asarray([r["scores"] for r in data],np.float64)
    assert scores.shape==(len(data),len(NAMES)) and np.isfinite(scores).all()
    cuts = np.full_like(scores,np.nan)
    gid = np.asarray([r["group"] for r in data])
    size = np.asarray([r["size"] for r in data])
    positions = np.asarray([r["positions"] for r in data],object)
    active = np.asarray([r["active"] for r in data],object)
    for (ds,p),report in reports.items():
        ci,ai = groups[ds,p,"calibration"],groups[ds,p,"A"]
        assert (size[ci]=="normal").all() and report["calibration"]==len(ci)
        assert report["calibration_groups"] == len(set(gid[ci]))
        v = threshold(scores[ci])
        cuts[ai+ci] = v
        for j,arm in enumerate(NAMES):
            assert report["thresholds"][arm]["point"] == v[j], (ds,p,arm)
            z = scores[ci,j]
            tables["cuts"].append(dict(dataset=ds,product=p,arm=arm,calibration=len(ci),
                groups=len(set(gid[ci])),threshold=v[j],above=(z>v[j]).sum(),equal=(z==v[j]).sum(),
                score_avg=z.mean()))
    assert np.isfinite(cuts).all()
    for ds in sorted({d for d,_ in reports}):
        products = sorted(p for d,p in reports if d==ds)
        assert "ALL" not in products
        aggregate = {}
        for product in ["ALL",*products]:
            if product == "ALL":
                ix = np.asarray([i for p in products for i in groups[ds,p,"A"]])
                report = {key:[r for r in summary[key] if r["dataset"]==ds]
                          for key in ("quality","pairs","effects")}
            else:
                ix = np.asarray(groups[ds,product,"A"])
                report = reports[ds,product]
            for label in ("normal","tiny","other","anomaly"):
                index = ix[size[ix]!="normal" if label=="anomaly" else size[ix]==label]
                meta = dict(dataset=ds,product=product,size=label,n=len(index),groups=len(set(gid[index])))
                s,c = scores[index],cuts[index]
                pos,act,g = positions[index],active[index],gid[index]
                layouts = [data[k]["layouts"] for k in index]
                proxy = None
                if label!="normal" and len(index):
                    proxy = np.asarray([[v[j//2]["_avg" if j%2==0 else "_anchor"]
                                         for j in range(len(NAMES))] for v in layouts],dtype=object)
                arms = [_summarize_arm(meta,arm,[v[j//2] for v in layouts],s[:,j],c[:,j])
                        for j,arm in enumerate(NAMES)]
                pairs = []
                for pair in PAIRS:
                    row,flags = changes(meta,pair,s,c,pos,act,g,proxy)
                    pairs.append(row)
                    if product!="ALL" and label!="anomaly":
                        cases.extend(_cases(meta,data,index,pair,flags,scores,cuts))
                effects = [_effects(meta,s,c,factor) for factor in FACTORS]
                if label in METRICS:
                    _verify(report,arms,pairs,effects,METRICS[label])
                tables["arms"].extend(arms)
                tables["pairs"].extend(pairs)
                tables["interaction"].extend(effects)
                subset = dict(pairs=pairs,interaction=effects)
                if product=="ALL":
                    aggregate[label] = subset
                elif len(products)>1:
                    _leave(tables,aggregate[label],subset,deletion)
    return tables,cases


def main(path):
    import study as st
    state = st.get(path)
    data,summary,details = load(state)
    assert len(details["products"])==27 and {r["dataset"] for r in data}=={"VisA","MVTec"}
    tables,cases = summarize(data,summary,details)
    st.check_stop()
    out = path.parent/"out"
    out.mkdir()
    for table,rows in tables.items():
        with (out/(table+".csv")).open("x",newline="") as f:
            names = list(dict.fromkeys(k for r in rows for k in r))
            writer = csv.DictWriter(f,names,lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with (out/"cases.jsonl").open("x") as f:
        for r in cases:
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
    st.put(out/"summary.json",dict(phase=state["name"],parents=state["receipts"],samples=state["samples"],
            split="A",images=2381,calibration=len(data)-2381,products=len(details["products"]),
            reconstructed_plans=len(data)*len(MODES),arms=list(NAMES),s104_pairs=len(PAIRS),
            thresholds_checked=len(tables["cuts"]),factorials=list(FACTORS),resamples=0,
            cases=len(cases),rows={k:len(v) for k,v in tables.items()}),new=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
