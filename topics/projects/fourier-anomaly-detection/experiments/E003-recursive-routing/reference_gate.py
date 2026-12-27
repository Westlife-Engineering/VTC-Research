"""R09 and R10. Fit fixed binary gates on support, then replay exact LF/UB inputs on A."""
from __future__ import annotations
from collections import Counter,defaultdict
import csv
from pathlib import Path
import sys
import numpy as np
import binary_gate as bg
import binary_inputs as inputs
import gate_replay as gate
import map_store as maps
import support_pairs
from study import R,get,sha,path_for,check_stop
from runio import rows,product
from control import digest
from paired import write,label

CAPS=(4,8,16)
SELECTION=("random","cover")
REQUESTS=[(m,c) for m in SELECTION for c in CAPS]
TYPES=("near","roll","within","self")
LAYER_SPECS={f"r10_{b}_{kind}":(b,tuple(maps.FEATURES.index(f"{kind}_{t}") for t in layers))
             for kind in TYPES for b,layers in [("p",maps.TAPS),("s",(16,))]}
LAYER_SPECS.update({f"r10_{v}":("s",(maps.FEATURES.index(v),)) for v in ("gradient","adjacent")})
SUBSETS={f"r09_{key[0][0]}{key[1]}_{fit}":(*key,fit) for key in REQUESTS for fit in ("loo","out")}
ARMS={"G09":SUBSETS,"G10":LAYER_SPECS}
BYTES_PER_IMAGE=3*2304*1280*2
GAP=1.e-10


def estimate(values):
    """Only the layers and PKB terms can be read by a bin gate."""
    assert values.ndim==3 and len(values)>=2 and values.shape[1] in (1,2,3,4)
    assert values.shape[2]==576 and np.isfinite(values).all()
    fit=gate.stats(values,tuple(range(values.shape[1])))
    return {k:fit[k] for k in ("layers","PKB0131")}


def route(x,fit):
    key={1:"m",2:"s",3:"h",4:"p"}[len(x)]
    branch,action,signals=bg.classify(f"b6_{key}_bin",x,fit)
    risk=signals["PKB0131"]
    assert np.isfinite(risk) and (branch,action)==(("L",inputs.LOW) if risk<gate.old.RISK_THRESHOLD else ("H",inputs.HIGH))
    return branch,action,signals


def as_list(fit):
    return {k:[z.tolist() for z in v] for k,v in fit.items()}


def partial_fit(normal,distances,ids,variant):
    """D09 is indexed by support-ID order. The full merger column never changes."""
    n=len(normal)
    assert normal.shape==(n,4,576) and normal.dtype==np.float32
    assert len(distances)==3 and variant in ("loo","out")
    assert tuple(sorted(set(ids)))==tuple(ids) and 2<=len(ids)<=n
    rest=sorted(set(range(n))-set(ids))
    held=variant=="out" and len(rest)>=2
    source=rest if held else list(ids)
    assert not held or not set(source)&set(ids)
    out=normal[source].copy()
    for i,d in enumerate(distances,1):
        assert d.shape==(n,n,2304) and np.isposinf(d[np.arange(n),np.arange(n)]).all()
        out[:,i]=support_pairs.pool(d,source,ids)
    assert np.array_equal(out[:,0],normal[source,0])
    if len(ids)==n:
        assert np.array_equal(out,normal)
    return out,source,held


def join(merger,controls,indices):
    """Stack an unchanged merger source and label-free R10 statistics, support or query."""
    assert merger.shape[-1]==576 and controls.shape==(*merger.shape[:-1],maps.FIELDS,576)
    assert merger.dtype==controls.dtype==np.float32
    return np.concatenate([merger[...,None,:],np.take(controls,indices,axis=-2)],axis=-2)


def fit_product(key,support,normal,orders,d09,evidence,name):
    n=len(normal)
    assert len(support)==n==orders["n"]==d09["n"]
    ids=[r["id"] for r in support]
    assert digest(ids)==orders["ordered_id_hash"]
    anchors={b:estimate(normal[:,idx,:]) for b,idx in bg.KEEP.items()}
    params={};overview={}
    if name=="G09":
        distances=[]
        for tap in maps.TAPS:
            path=path_for("D09",f"out/{key}/tap{tap}.npy")
            assert sha(path)==d09["taps"][str(tap)]["sha"]
            distances.append(np.load(path,allow_pickle=False))
        for arm,(method,cap,variant) in SUBSETS.items():
            order=orders["methods"][method]["order"]
            assert sorted(order)==list(range(n))
            idx=sorted(order[:cap])
            x,source,held=partial_fit(normal,distances,idx,variant)
            params[arm]=estimate(x)
            overview[arm]=dict(source=source,refs=idx,held=held,
                               taps_per_query=len(idx),identity=len(idx)==n,
                               nfit=len(x),taps_per_fit=len(idx)-int(not held),normal_sha=gate.sha_array(x))
    else:
        assert name=="G10"
        for j,rec in enumerate(support):
            assert evidence.index[rec["id"]]["support_index"]==j
        controls=np.stack([evidence.read(r,shortcut=True)["aux"] for r in support])
        for arm,(b,idx) in LAYER_SPECS.items():
            x=join(normal[:,0,:],controls,idx)
            assert x.shape==(n,len(bg.KEEP[b]),576)
            params[arm]=estimate(x)
            overview[arm]=dict(fields=[maps.FEATURES[i] for i in idx],nfit=n,
                               normal_sha=gate.sha_array(x),kind=b)
    for arm,fit in params.items():
        overview[arm]["values"]=as_list(fit)
    return anchors,params,overview


def prepare(name,evidence):
    products=defaultdict(list)
    for r in rows(["support"]):
        products[product(r)].append(r)
    d09=get(path_for("D09","out/summary.json"))["products"]
    orders=get(path_for("D01","out/orders.json"))
    assert set(products)==set(d09)==set(orders) and len(products)==27
    out={};report={}
    for key,support in products.items():
        check_stop()
        path=R/"bank"/key
        assert sha(path/"normal.npy")==d09[key]["normal"]
        assert sha(path/"verified.json")==d09[key]["source"]
        assert [r["id"] for r in get(path/"verified.json")["refs"]]==[r["id"] for r in support]
        normal=np.load(path/"normal.npy",allow_pickle=False)
        anchors,fit,overview=fit_product(key,support,normal,orders[key],d09[key],evidence,name)
        report[key]=dict(arms=overview,ids=orders[key]["ordered_id_hash"],n=len(support),
                         anchors={b:as_list(x) for b,x in anchors.items()})
        out[key]=(anchors,fit,orders[key])
    return out,report


def check_anchors(full,anchors,gates):
    for b,idx in bg.KEEP.items():
        data=full[list(idx)]
        origin=gates[b]
        assert gate.sha_array(data)==origin["maps_sha"]
        assert route(data,anchors[b])==(origin["branch"],origin["action"],origin["signals"])
    return gates["p"]["signals"]["PKB0131"]


def upper_bound(subset,full,fit):
    """Conditional certificate. Only valid for the original fit on a fixed merger."""
    assert np.array_equal(subset[0],full[0]) and np.all(subset[1:]>=full[1:])
    return route(subset,fit)[2]["PKB0131"]


def prefix_fields(sim,orders,full,fit,risk):
    assert len(sim)==orders["n"] and 2<=len(sim)<=32
    for method in SELECTION:
        order=orders["methods"][method]["order"]
        prev=np.inf
        for cap in CAPS:
            chosen=sorted(order[:cap])
            small=maps.middle_only(sim,chosen)
            bound=upper_bound(small,full,fit)
            assert prev+GAP>=bound and bound+GAP>=risk
            prev=bound
            terminal=len(chosen)==len(sim)
            if terminal:
                assert bound==risk and np.array_equal(full,small)
            threshold=gate.old.RISK_THRESHOLD
            early=not terminal and bound<threshold-GAP
            if early:
                assert risk<threshold and not terminal
            yield (method,cap),small,dict(eligible=early,complete=terminal,
                near_cutoff=abs(bound-threshold)<=GAP,equal_risk=bound==risk,
                full=len(sim),loaded=len(chosen) if early else len(sim),
                saved=(len(sim)-len(chosen))*int(early),prefix=len(chosen),high=risk>=threshold)


def emit(arm,maps,fit,group):
    b,action,signals=route(maps,fit)
    assert group[action]["steps"]==192
    out=inputs.copy_action(group[action],arm,b=="H",action,signals)
    out["maps_sha"]=gate.sha_array(maps)
    return out


def derive(record,group,gates,index,features,settings,name,counts):
    key=product(record)
    row=index[record["id"]]
    anchors,params,orders=settings[key]
    assert row["key"]==key and row["visual"]==group[inputs.LOW]["visual_hash"]
    sim=features["maxima"]
    full=maps.expand(sim)
    risk=check_anchors(full,anchors,gates)
    assert gate.sha_array(full)==row["maps"]
    bucket=(record["dataset"],record["product"],record["role"],label(record))
    if name=="G09":
        reduced={}
        for k,small,meta in prefix_fields(sim,orders,full,anchors["p"],risk):
            reduced[k]=small
            counts[(*bucket,*k)].update(images=1,**{i:int(v) for i,v in meta.items()})
        for arm,(method,cap,variant) in SUBSETS.items():
            small=reduced[method,cap]
            entry=emit(arm,small,params[arm],group)
            if cap>=len(sim):
                assert entry["signals"]==gates["p"]["signals"] and entry["branch"]==gates["p"]["branch"]
            yield entry
    else:
        assert name=="G10"
        counts[bucket].update(images=1,roll_changed=row["roll_changed"],cells=576)
        for arm,(_,idx) in LAYER_SPECS.items():
            x=join(full[0],features["aux"],idx)
            yield emit(arm,x,params[arm],group)


def main(path):
    frozen=get(path);cfg=frozen["config"];name=cfg["name"]
    assert name in ARMS and cfg["arms"]==list(ARMS[name])
    assert cfg["kind"]=="replay" and cfg["parents"]==["R01","G06","D01","D09",cfg["maps"]]
    assert cfg["samples"]==["support","A","calibration"]
    folder=path.parent/"out"
    counts=defaultdict(Counter);arms=list(ARMS[name])
    with maps.Evidence(cfg["maps"]) as evidence,inputs.Replay(folder,arms) as replay:
        settings,report=prepare(name,evidence)
        write(folder/"fits.json",report)
        for i,(rec,group,gates) in enumerate(inputs.sources(frozen),1):
            if i%500==0:
                print(i,len(replay.seen),flush=True)
                check_stop()
            data=evidence.read(rec,full=True,shortcut=name=="G10")
            replay.emit(rec,derive(rec,group,gates,evidence.index,data,settings,name,counts))
    fields=["dataset","product","role","size"]
    if name=="G09":
        fields+=["method","cap"]
        assert sum(r["images"] for r in counts.values())==12221*len(REQUESTS)
        for v in counts.values():
            assert v["loaded"]+v["saved"]==v["full"]
            assert v["high"]+v["eligible"]<=v["images"]
    else:
        assert sum(r["images"] for r in counts.values())==12221
    entries=[{**dict(zip(fields,k,strict=True)),**d} for k,d in sorted(counts.items())]
    with (folder/"analysis.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(entries[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(entries)
    replay.finish(frozen,anchor_checks=4*12221,maps=cfg["maps"],support_products=len(report),
                  per_image_tap_bytes=BYTES_PER_IMAGE,observations=len(entries))


if __name__=="__main__":
    main(Path(sys.argv[1]))
