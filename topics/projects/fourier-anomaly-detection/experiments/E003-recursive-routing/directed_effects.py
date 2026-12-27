"""D105j. Join verified probe witnesses to real same-image decisions, development A only."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np

from partition_effects import (METRICS, _check, _index, _leave, _rate, interactions,
                               target, threshold)

MODES = ("pos","neg","abs","mass","uniform","none","rewind_pos","rewind_mass",
         "pre48","pre123","pre124","lattice","pre_lattice")
ARMS = tuple("m105_"+m for m in MODES)
ANCHORS = ("P61-160510","merger-only","AP192","Full","uniform","A192","ag")
NAMES = ARMS + ANCHORS
PAIRS = tuple(dict.fromkeys([
    *((ARMS[0],b) for b in NAMES[1:]),
    *((a,b) for a in ARMS for b in ("P61-160510","merger-only","Full","uniform")),
    *(("m105_"+a,"m105_"+b) for a in ("uniform","none","abs","mass","rewind_pos")
      for b in ("pos","uniform","mass","none","pre48","pre123","pre124","rewind_mass") if a!=b),
    *(("m105_"+a,"m105_"+b) for a,b in (
        ("lattice","pre_lattice"),("lattice","uniform"),("pre_lattice","pre48"),
        ("lattice","pre123"),("lattice","pre124"),("none","lattice"),("mass","lattice"),
        ("abs","lattice")))]))
FACTOR = "signed_context"
CELLS = ["m105_rewind_mass","m105_rewind_pos","m105_mass","m105_pos"]
FACTORS = {FACTOR:CELLS, "geometry_context":["m105_pre48","m105_pre_lattice",
                                             "m105_uniform","m105_lattice"]}
TABLES = ("cuts","arms","pairs","interaction","leave_product")


def config(name="D105j"):
    return dict(name=name,kind="analysis",program="directed_effects.py",
                parents=["R105","R01","S105"],pred=["R105","R01"],
                samples=["A","calibration"],decision="records/D105j.md",
                code=["paired.py","directed_verify.py","partition_effects.py","test_directed_effects.py"],
                arms=list(NAMES),pairs=[list(p) for p in PAIRS],factorials=FACTORS,
                budgets={a:0 if a in ARMS or a=="Full" else 192 for a in NAMES},
                outputs=["summary.json","cases.jsonl",*(t+".csv" for t in TABLES)],
                reserve_bytes=100_000_000)


def schedule(arm):
    """Independent per-deployment shape ledger. Rewind pays the full probe first."""
    m = arm.removeprefix("m105_")
    if arm in ANCHORS:
        k = 576 if arm=="Full" else 192
    else:
        assert arm in ARMS
        k = {"none":0,"pre123":123,"pre124":124}.get(m,48)
    full = 4 if arm in ARMS and not m.startswith("pre") else 0
    thin = 24 if full and not m.startswith("rewind") else 28
    seq = [613]*full + [37+k]*thin
    return dict(mode=m,k=k,full_depth=full,thin_depth=thin,projected=seq[-1],
                lm_layer_rows=sum(seq),lm_dense_pairs=sum(n*n for n in seq),
                visual_layer_rows=sum(n-37 for n in seq))


def witness(ids,mask,g,mass):
    """Sum the actual per-key evidence, never interpret it as a joint intervention."""
    assert ids==sorted(set(ids)) and all(type(i) is int and 0<=i<576 for i in ids)
    picked = set(ids)
    x = g[ids]
    w = dict(bits=sum(1<<i for i in ids),signed=math.fsum(x),absolute=math.fsum(abs(x)),
             mass=math.fsum(mass[ids]),positive=int((x>0).sum()))
    if mask is None:
        return w,(None,None,None)
    cells,areas,weights = mask
    take = [i for i,c in enumerate(cells) if c in picked]
    w.update(contact=len(take),defect=len(cells),area=sum(areas[i] for i in take)/sum(areas),
             units=sum(weights[i] for i in take))
    return w,(len(take),len(cells),w["area"])


def consistent(batch):
    """Same positions within a common stage must lead to identical active states and outputs."""
    pos,inv,states = {},{},{}
    for arm in ARMS:
        r = batch[arm]
        ids,key = tuple(r["retained"]),r["position_hash"]
        assert re.fullmatch("[0-9a-f]{64}",key)
        assert pos.setdefault(ids,key)==key and inv.setdefault(key,ids)==ids
        value = (r["active_sha"],r["yes"],r["no"],r["score"])
        assert states.setdefault((key,r["how"]),value)==value
    for a,b in (("pos","rewind_pos"),("mass","rewind_mass"),("uniform","pre48"),
                ("lattice","pre_lattice")):
        p,q = batch["m105_"+a],batch["m105_"+b]
        assert p["position_hash"]==q["position_hash"] and p["active_sha"]!=q["active_sha"]
    assert batch["m105_lattice"]["position_hash"]!=batch["m105_uniform"]["position_hash"]


def _parents(st,state):
    cfg = config(state["name"])
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="" and cfg==state["config"]
    assert state["samples"]=={k:st.sha(st.manifest(k)) for k in cfg["samples"]}
    roots,meta,files = {},{},{}
    for j,tag in enumerate(cfg["parents"]):
        root,f,reg,paths = st.info(tag)
        assert root.name==state["parents"][j] and reg["receipt"]==state["receipts"][tag]
        assert f["samples"]==state["samples"]
        roots[tag],meta[tag],files[tag] = root,f,paths
    r,sc = meta["R105"],meta["S105"]
    assert r["code"]["directed_verify.py"]==state["code"]["directed_verify.py"]
    assert sc["code"]["paired.py"]==state["code"]["paired.py"]
    assert r["config"]["cache_run"]==r["config"]["reference_run"]==roots["R01"].name
    assert roots["R01"].name in r["parent_run_ids"]
    assert r["config"]["level"]=="complete" and not r["config"]["audit"]
    assert sc["config"]["pred"]==["R01","R105"]
    assert sc["receipts"]=={t:state["receipts"][t] for t in cfg["pred"]}
    assert all(files[t] and all(Path(p).name=="predictions.jsonl" for p in files[t]) for t in cfg["pred"])
    summary,details = (st.get(st.path_for("S105",f"out/{k}.json")) for k in ("summary","details"))
    assert summary["split"]=="A" and summary["seed"]==42 and summary["resamples"]==2000
    assert summary["design"]=={k:cfg[k] for k in ("arms","pairs","factorials","budgets")}
    assert summary["selected_counts"]==cfg["budgets"]
    return roots,files,r["config"],summary,details


def _anchors(st,paths,samples,cache,readlines):
    anchors = {sid:{} for sid in samples}
    for path in paths:
        st.check_stop()
        for r in readlines(path):
            arm,sid = r["arm"],r["id"]
            if arm not in ANCHORS:
                continue
            s = samples[sid]
            assert arm not in anchors[sid] and all(r[k]==s[k] for k in ("role","sha256"))
            assert all(r[k]==v for k,v in cache[sid]["signature"].items())
            assert r["score"]==r["yes"]-r["no"] and math.isfinite(r["score"])
            assert r["k"]==schedule(arm)["k"] and len(r["selected"])==(0 if arm=="Full" else 192)
            anchors[sid][arm] = (r["score"],r["selected"] if s["role"]=="A" else None,
                                 (r["hit"],r["defect"],r["coverage"]))
    assert all(set(row)==set(ANCHORS) for row in anchors.values())
    return anchors


def load(state):
    import study as st
    import paired
    import directed_verify as dv
    from verify_run import readlines

    roots,files,cfg,summary,details = _parents(st,state)
    dv.validate(cfg)
    assert tuple(dv.ARMS)==ARMS and tuple(dv.MODES)==MODES
    samples = paired.manifests(st.manifest("A"),st.manifest("calibration"))
    base,root = roots["R01"],roots["R105"]
    assert st.sha(base/"cache_index.json")==st.get(base/"review.json")["details"]["cache_index"]
    cache = st.get(base/"cache_index.json")
    assert cache.keys()==samples.keys() and len(samples)==12221
    anchors = _anchors(st,files["R01"],samples,cache,readlines)
    review = st.get(root/"review.json")["details"]
    assert review["schedule"]==cfg["schedule"]=={a:schedule(a) for a in ARMS}
    checks = st.get(root/"audit_files.json")
    data,positions = [],{}
    for path in map(Path,files["R105"]):
        proof,done = path.parent/"evidence.jsonl",path.parent/"done.json"
        assert st.sha(done)==checks[str(done.relative_to(root))]
        receipt = st.get(done)
        assert receipt["run_id"]==root.name and receipt["arms"]==list(ARMS) and not receipt["audit"]
        assert receipt["refs"]==review["refs"] and set(receipt["files"])=={str(path),str(proof)}
        assert receipt["files"][str(proof)]==dict(bytes=proof.stat().st_size,sha256=st.sha(proof))
        pred,order = readlines(path),[]
        for p in readlines(proof):
            if len(order)%100==0:
                st.check_stop()
            sid = p["id"]
            order.append(sid)
            s,ref,prior = samples[sid],cache[sid],anchors.pop(sid)
            assert ref["id"]==sid and ref["image"]==s["sha256"] and p["cache_sha"]==ref["file"]
            assert p["ref_hash"]==receipt["refs"]
            picks = dv.proof(p,False)
            batch = {}
            for arm,m in zip(ARMS,MODES,strict=True):
                r = next(pred)
                # Original coordinates were certified by R105. Even across images, repeated
                # sets under one prompt must yield the same compact coordinates.
                sig = ref["signature"]
                key = (sig["position_hash_full"],sig["ids_hash"],sum(1<<i for i in picks[m]))
                pos = positions.setdefault(key,r["position_hash"])
                dv.check_score(r,s,arm,m,picks[m],sig,pos,p["pre_hash"])
                assert r["k"]==cfg["schedule"][arm]["k"]
                batch[arm] = r
            consistent(batch)
            item = dict(id=sid,group=s["group_id"],dataset=s["dataset"],product=s["product"],
                        role=s["role"],size=paired.label(s),
                        scores=[batch[a]["score"] for a in ARMS]+[prior[a][0] for a in ANCHORS])
            if s["role"]=="A":
                g,mass = (dv.decode(p["probe"][key]) for key in ("signed","mass"))
                mask = target(s)
                obs = []
                for arm in NAMES:
                    if arm in ARMS:
                        r = batch[arm]
                        w,_ = witness(r["retained"],mask,g,mass)
                        w.update(active=r["active_sha"],how=r["how"])
                    else:
                        _,ids,ev = prior[arm]
                        w,v = witness(ids if arm!="Full" else list(range(576)),mask,g,mass)
                        assert ev==v
                    obs.append(w)
                item.update(obs=obs)
            data.append(item)
        assert next(pred,None) is None and receipt["images"]==receipt["prefix_runs"]==len(order)
        assert receipt["rows"]==receipt["primary_forwards"]==len(ARMS)*len(order)
        assert receipt["id_hash"]==st.digest(order)
    assert not anchors and review["images"]==len(data) and review["predictions"]==len(data)*len(ARMS)
    return sorted(data,key=lambda r:r["id"]),summary,details


def arrays(data):
    result = {}
    for k in ("bits","active","how","signed","absolute","mass","positive","contact","defect","area","units"):
        values = [[w.get(k) for w in r["obs"]] for r in data]
        result[k] = np.asarray(values,dtype=object if k in ("bits","active","how","units") else float)
        assert result[k].shape==(len(data),len(NAMES))
    return result


def _arms(meta,x,c,o):
    for j,arm in enumerate(NAMES):
        r = dict(meta,arm=arm,**schedule(arm))
        if len(x):
            r.update(score_avg=x[:,j].mean(),alarm=(x[:,j]>c[:,j]).sum(),at_cut=(x[:,j]==c[:,j]).sum())
            for k in ("signed","absolute","mass","positive"):
                r[k+"_avg"] = o[k][:,j].mean()
            if meta["size"]!="normal":
                n,t = o["contact"][:,j],o["defect"][:,j]
                r.update(any_n=(n>0).sum(),all_n=(n==t).sum(),contact_avg=n.mean(),
                         area_avg=o["area"][:,j].mean(),all_missed=((n==t)&(x[:,j]<=c[:,j])).sum(),
                         no_contact_alarm=((n==0)&(x[:,j]>c[:,j])).sum())
        yield r


def changes(meta,pair,scores,cuts,groups,o):
    a,b = pair
    i,j = NAMES.index(a),NAMES.index(b)
    row = dict(meta,candidate=a,reference=b)
    if not len(scores):
        return row,{}
    x,y = scores[:,i],scores[:,j]
    u,v = cuts[:,i],cuts[:,j]
    ref,fixed,own = y>v,x>v,x>u
    same = o["bits"][:,i]==o["bits"][:,j]
    common = [t.bit_count() for t in (o["bits"][:,i] & o["bits"][:,j])]
    row.update(score_delta_avg=(x-y).mean(),abs_delta_avg=np.abs(x-y).mean(),
               higher=(x>y).sum(),lower=(x<y).sum(),equal=(x==y).sum(),
               same_position=same.sum(),overlap_avg=np.mean(common),
               ref_alarm=ref.sum(),cut_delta_avg=(u-v).mean(),
               cut_only=((own!=ref)&(fixed==ref)).sum(),canceled=((own==ref)&(fixed!=ref)).sum(),
               same_score_flip=((x==y)&(own!=ref)).sum())
    for field in ("signed","absolute","mass"):
        diff = o[field][:,i]-o[field][:,j]
        row[field+"_delta_avg"] = diff.mean()
        row[field+"_up"] = (diff>0).sum()
        assert np.all(diff[same]==0)
    if a in ARMS and b in ARMS:
        identical = same & (o["how"][:,i]==o["how"][:,j])
        assert np.all(~identical | ((o["active"][:,i]==o["active"][:,j]) & (x==y)))
        row.update(same_input=identical.sum(),same_input_flip=(identical & (own!=ref)).sum(),
                   same_position_diff_score=(same & (x!=y)).sum())
    normal = meta["size"]=="normal"
    flags = {}
    for key,current in (("own",own),("fixed",fixed)):
        up,down = current & ~ref,~current & ref
        won,lost = (down,up) if normal else (up,down)
        row[key+"_alarm"] = current.sum()
        row[key+"_rescued"],row[key+"_lost"] = won.sum(),lost.sum()
        row[key+"_pp"] = _rate(up.sum()-down.sum(),len(x))
        row[key+"_changed_groups"] = len(set(groups[won|lost]))
        flags[key+"_lost"] = lost
    # Both arms classified at each of two common cutoffs, including the candidate's.
    low,high = np.minimum(u,v),np.maximum(u,v)
    down,up = (x<=low)&(y>high),(x>high)&(y<=low)
    robust = up if normal else down
    assert np.all(~robust | (flags["fixed_lost"] & flags["own_lost"]))
    better = o["signed"][:,i]>o["signed"][:,j]
    row.update(robust_lost=robust.sum(),robust_rescued=(down if normal else up).sum(),
               signed_up_score_down=(better & (x<y)).sum(),
               signed_up_robust_lost=(better & robust).sum())
    flags.update(robust_lost=robust,same_score_flip=(x==y)&(own!=ref))
    if not normal:
        area = o["units"][:,i]>o["units"][:,j]
        full = o["contact"][:,i]==o["defect"][:,i]
        empty = o["contact"][:,j]==0
        strong = better & area & robust
        row.update(area_delta_avg=(o["area"][:,i]-o["area"][:,j]).mean(),
                   area_up=area.sum(),area_up_score_down=(area & (x<y)).sum(),
                   area_up_own_lost=(area & ref & ~own).sum(),area_up_robust_lost=(area & robust).sum(),
                   signed_area_up_robust_lost=strong.sum(),all_vs_zero_robust_lost=(full & empty & robust).sum())
        flags.update(signed_area_up_robust_lost=strong,all_vs_zero_robust_lost=full & empty & robust)
    return row,flags


def _interaction(meta,scores,cuts,factor=FACTOR):
    ii = [NAMES.index(a) for a in FACTORS[factor]]
    r = dict(meta,factorial=factor)
    if len(scores):
        for key,v in interactions(scores[:,ii],cuts[:,ii]).items():
            r[key+"_pos"],r[key+"_neg"] = (v>0).sum(),(v<0).sum()
            if key=="raw":
                r["score_interaction_avg"] = v.mean()
            else:
                r[key+"_net"] = int(v.sum())
                r[key+"_pp"] = _rate(v.sum(),len(v))
    return r


def _verify(report,armrows,pairrows,effects,metric):
    q = _index(report["quality"],"arm")
    p = _index(report["pairs"],"candidate","reference")
    e = _index(report["effects"],"factorial","effect")
    for row in armrows:
        arm,n = row["arm"],row["n"]
        v = q[arm,]
        assert v["denominator"][metric]==n and v["numerator"][metric]==row.get("alarm",0)
        _check(v[metric]["point"],_rate(row.get("alarm",0),n))
        if metric!="fpr":
            for k in ("any","all"):
                name = ("tiny_" if metric=="tiny_recall" else "")+k
                count = row.get(k+"_n",0) if arm in ANCHORS else 0
                den = n if arm in ANCHORS else 0
                assert v["denominator"][name]==den and v["numerator"][name]==count
                _check(v[name]["point"],_rate(count,den))
    index = _index(pairrows,"candidate","reference")
    for key,r in index.items():
        v = p[key]
        _check(v[metric]["point"],r.get("own_pp"))
        _check(v["fixed_threshold"][metric]["point"],r.get("fixed_pp"))
        assert v["transitions"][metric]==dict(n=r["n"],rescued=r.get("own_rescued",0),
                                               lost=r.get("own_lost",0))
        assert v["guard"][metric]["changed_groups"]==r.get("own_changed_groups",0)
    for factor,effect in zip(FACTORS,effects,strict=True):
        assert effect["factorial"]==factor
        _check(e[factor,"interaction"][metric]["point"],effect.get("own_pp"))
        a,b,c,d = FACTORS[factor]
        for label,k in (("own","own"),("matched","fixed")):
            def net(row):
                return row.get(k+"_alarm",0)-row.get("ref_alarm",0)
            assert net(index[d,b])-net(index[c,a])==effect.get(label+"_net",0)


def _auc(x,size):
    """Positive-negative comparisons within one product. No threshold, half credit for ties."""
    pos,neg = x[size!="normal"],x[size=="normal"]
    if not len(pos) or not len(neg):
        return None
    return np.asarray([100*((a[:,None]>b).mean()+0.5*(a[:,None]==b).mean())
                       for a,b in zip(pos.T,neg.T,strict=True)])


def _rank(report,armrows,pairrows,values):
    q = _index(report["quality"],"arm")
    p = _index(report["pairs"],"candidate","reference")
    avg = np.mean(values,axis=0) if values else [None]*len(NAMES)
    for row,a in zip(armrows,avg,strict=True):
        v = q[row["arm"],]
        assert v["denominator"]["macro_auroc"]==len(values)
        _check(v["macro_auroc"]["point"],a)
        row.update(auc_products=len(values),macro_auroc=a)
    for row in pairrows:
        key = row["candidate"],row["reference"]
        i,j = map(NAMES.index,key)
        delta = avg[i]-avg[j] if values else None
        _check(p[key]["macro_auroc"]["point"],delta)
        row["macro_auroc_pp"] = delta


def _cases(pair,flags,subset,cuts):
    # Deterministic witnesses for internal comparisons only. Keep all IDs off repository tables.
    if pair[1] not in ARMS:
        return
    for event,mask in flags.items():
        hits = np.flatnonzero(mask)
        if not len(hits):
            continue
        i = int(hits[0])
        r = subset[i]
        record = {k:r[k] for k in ("dataset","product","id","group","size")}
        record["event"] = event
        for side,arm in zip(("candidate","reference"),pair,strict=True):
            j = NAMES.index(arm)
            w = r["obs"][j]
            record[side] = dict(arm=arm,score=r["scores"][j],cut=float(cuts[i,j]),
                                retained_hex=hex(w["bits"]),
                                **{k:v for k,v in w.items() if k not in ("bits","units")})
        yield record


def summarize(data,summary,details):
    reports = _index(details["products"],"dataset","product")
    deletion = _index(details["leave_product"],"dataset","removed","candidate","reference")
    data = sorted(data,key=lambda r:r["id"])
    assert len({r["id"] for r in data})==len(data)
    groups = defaultdict(list)
    for i,r in enumerate(data):
        groups[r["dataset"],r["product"],r["role"]].append(i)
    assert set(groups)=={(*k,role) for k in reports for role in ("A","calibration")}
    scores = np.asarray([r["scores"] for r in data],float)
    assert scores.shape==(len(data),len(NAMES)) and np.isfinite(scores).all()
    gid = np.asarray([r["group"] for r in data])
    size = np.asarray([r["size"] for r in data])
    cuts = np.full_like(scores,np.nan)
    tables,cases = {name:[] for name in TABLES},[]
    for (ds,p),report in reports.items():
        ci,ai = groups[ds,p,"calibration"],groups[ds,p,"A"]
        z = scores[ci]
        assert report["calibration"]==len(ci) and (size[ci]=="normal").all()
        assert report["calibration_groups"]==len(set(gid[ci]))
        v = threshold(z)
        cuts[ai] = v
        for j,arm in enumerate(NAMES):
            assert report["thresholds"][arm]["point"]==v[j],(ds,p,arm)
            tables["cuts"].append(dict(dataset=ds,product=p,arm=arm,calibration=len(ci),
                groups=len(set(gid[ci])),threshold=v[j],above=(z[:,j]>v[j]).sum(),
                equal=(z[:,j]==v[j]).sum(),score_avg=z[:,j].mean()))
    for ds in sorted({d for d,_ in reports}):
        products = sorted(p for d,p in reports if d==ds)
        assert "ALL" not in products
        auc = {}
        for p in products:
            ii = groups[ds,p,"A"]
            auc[p] = _auc(scores[ii],size[ii])
        base = {}
        for p in ["ALL",*products]:
            if p=="ALL":
                ix = np.asarray([i for prod in products for i in groups[ds,prod,"A"]])
                report = {key:[r for r in summary[key] if r["dataset"]==ds]
                          for key in ("quality","pairs","effects")}
            else:
                ix = np.asarray(groups[ds,p,"A"])
                report = reports[ds,p]
            assert np.isfinite(cuts[ix]).all()
            for label in ("normal","tiny","other","anomaly"):
                ii = ix[size[ix]!="normal" if label=="anomaly" else size[ix]==label]
                meta = dict(dataset=ds,product=p,size=label,n=len(ii),groups=len(set(gid[ii])))
                subset = [data[i] for i in ii]
                o = arrays(subset) if len(ii) else {}
                s,c = scores[ii],cuts[ii]
                arms = list(_arms(meta,s,c,o))
                pairs = []
                for pair in PAIRS:
                    row,flags = changes(meta,pair,s,c,gid[ii],o)
                    pairs.append(row)
                    if p!="ALL" and label!="anomaly":
                        cases.extend(_cases(pair,flags,subset,c))
                effects = [_interaction(meta,s,c,factor) for factor in FACTORS]
                if label in METRICS:
                    _verify(report,arms,pairs,effects,METRICS[label])
                if label=="anomaly":
                    values = [v for name,v in auc.items() if (p=="ALL" or name==p) and v is not None]
                    _rank(report,arms,pairs,values)
                tables["arms"].extend(arms)
                tables["pairs"].extend(pairs)
                tables["interaction"].extend(effects)
                rows = dict(pairs=pairs,interaction=effects)
                if p=="ALL":
                    base[label] = rows
                elif len(products)>1:
                    _leave(tables,base[label],rows,deletion)
    return tables,cases


def main(path):
    import study as st
    state = st.get(path)
    data,summary,details = load(state)
    assert len(details["products"])==27 and {r["dataset"] for r in data}=={"VisA","MVTec"}
    assert sum(r["role"]=="A" for r in data)==2381
    tables,cases = summarize(data,summary,details)
    st.check_stop()
    out = path.parent/"out"
    out.mkdir()
    for table,rows in tables.items():
        with (out/(table+".csv")).open("x",newline="") as f:
            writer = csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with (out/"cases.jsonl").open("x") as f:
        for r in cases:
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
    st.put(out/"summary.json",dict(phase=state["name"],parents=state["receipts"],samples=state["samples"],
           split="A",images=2381,calibration=len(data)-2381,products=len(details["products"]),
           arms=list(ARMS),anchors=list(ANCHORS),pairs=len(PAIRS),schedules={a:schedule(a) for a in NAMES},
           thresholds_checked=len(tables["cuts"]),factorial=FACTOR,factorials=FACTORS,
           resamples=0,cases=len(cases),
           rows={k:len(v) for k,v in tables.items()}),new=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
