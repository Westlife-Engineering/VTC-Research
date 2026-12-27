"""R42. Reference identity within a merger cell. Computation is strictly CPU-only."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np

from control import R,sha,get,digest
from paired import label,write
from runio import rows,product
from study import info,path_for,check_stop
from tables import output
import binary_inputs as bi
import gate_replay as gate
import map_store as maps
import reference_gate as ref
from donor_cell import summarize

PARENT="b6_p_bin"
MODES=["independent","joint","shuffled"]
SPECS={f"r42_{k}_{m}":(k,m) for k in ("full","eight") for m in MODES if (k,m)!=("full","independent")}
ARMS=list(SPECS)
PARENTS=["R01","G06","D01","D09","Q09"]
SAMPLES=["support","A","calibration"]


def company(d,k=None):
    """d is donor by layer by cell by sub-row, after removal of an omitted image."""
    n=len(d)
    assert d.shape==(n,3,576,4) and d.dtype==np.float32 and 7<=n<=32
    v=summarize(d.transpose(1,2,3,0),k=k)
    original=d.min(axis=0).max(axis=-1)
    assert np.array_equal(original,v["independent"])
    assert (v["joint"]>=original).all() and (v["shuffled"]>=original).all()
    # An independent check using rotated donor-major reductions for each corner.
    rotated=np.stack([np.roll(d[...,p],-p,axis=0) for p in range(4)],axis=-1)
    assert np.array_equal(rotated.min(axis=0).max(axis=-1),original)
    assert np.array_equal(rotated.max(axis=-1).min(axis=0),v["shuffled"])
    if k:
        assert np.array_equal(v["intersection"]>0,v["joint"]==original)
        assert (v["min_supply"]>=1).all() and (v["common"]<=v["probability"]).all()
    return v


def support(normal,distances,order):
    n=len(normal)
    assert normal.shape==(n,4,576) and normal.dtype==np.float32
    assert sorted(order)==list(range(n)) and n in (12,32)
    assert len(distances)==3 and all(x.shape==(n,n,2304) and x.dtype==np.float32 for x in distances)
    assert all(np.isposinf(x[np.arange(n),np.arange(n)]).all() for x in distances)
    data={arm:normal.copy() for arm in ARMS}
    for j in range(n):
        choices={}
        for size,indices in (("full",order),("eight",order[:8])):
            keep=[i for i in indices if i!=j]
            assert len(keep)==len(indices)-int(j in indices)
            d=np.stack([x[j,keep,:] for x in distances],axis=1).reshape(len(keep),3,576,4)
            choices[size]=company(d)
        assert np.array_equal(choices["full"]["independent"],normal[j,1:])
        for a,(size,rule) in SPECS.items():
            data[a][j,1:]=choices[size][rule]
            assert (data[a][j,1:]>=normal[j,1:]).all()
    assert all(np.array_equal(x[:,0],normal[:,0]) for x in data.values())
    return data


def prepare():
    ordered=defaultdict(list)
    for r in rows(["support"]):
        ordered[product(r)].append(r["id"])
    d09=get(path_for("D09","out/summary.json"))["products"]
    orders=get(path_for("D01","out/orders.json"))
    assert set(d09)==set(orders)==set(ordered) and len(d09)==27
    settings={}
    report={}
    for key,ids in ordered.items():
        check_stop()
        bank=R/"bank"/key
        rec=d09[key]
        n=len(ids)
        assert n==orders[key]["n"]==rec["n"]
        assert digest(ids)==orders[key]["ordered_id_hash"]
        assert sha(bank/"normal.npy")==rec["normal"] and sha(bank/"verified.json")==rec["source"]
        assert [r["id"] for r in get(bank/"verified.json")["refs"]]==ids
        normal=np.load(bank/"normal.npy",allow_pickle=False)
        order=orders[key]["methods"]["random"]["order"]
        distances=[]
        for layer in maps.TAPS:
            path=path_for("D09",f"out/{key}/tap{layer}.npy")
            assert sha(path)==rec["taps"][str(layer)]["sha"]
            distances.append(np.load(path,allow_pickle=False))
        new=support(normal,distances,order)
        fit={a:ref.estimate(v) for a,v in new.items()}
        base={b:ref.estimate(normal[:,idx,:]) for b,idx in ref.bg.KEEP.items()}
        settings[key]=base,fit,order
        report[key]=dict(n=n,ids=digest(ids),order=order,source=rec["normal"],
                         anchors={b:ref.as_list(v) for b,v in base.items()},
                         fits={a:dict(values=ref.as_list(v),normal=gate.sha_array(new[a])) for a,v in fit.items()})
    return settings,report


def online(sim,order):
    n=len(order)
    assert n==len(sim) and sorted(order)==list(range(n))
    full=maps.expand(sim)
    d=(np.float32(1)-np.clip(sim[order,576:],-1.,1.)).reshape(n,3,576,4)
    candidates={"full":company(d,k=8),"eight":company(d[:8])}
    assert np.array_equal(full[1:],candidates["full"]["independent"])
    assert np.array_equal(maps.middle_only(sim,sorted(order[:8]))[1:],candidates["eight"]["independent"])
    result={}
    for a,(k,m) in SPECS.items():
        x=full.copy()
        x[1:]=candidates[k][m]
        assert (x[1:]>=full[1:]).all()
        result[a]=x
    return full,result,candidates


def doses(out,bucket,peaks,values):
    full=values["full"]
    eight=values["eight"]
    for field,idx in (("grid",slice(None)),("peaks",peaks)):
        for j,t in enumerate(maps.TAPS):
            z=out[(*bucket,t,field)]
            raw=full["independent"][j,idx]
            truth=full["joint"][j,idx]
            placebo=full["shuffled"][j,idx]
            p=full["probability"][j,idx]
            common=full["common"][j,idx]
            z.update(images=1,cells=len(raw),sum_probability=float(p.sum()),sum_common=float(common.sum()),
                     sum_cross_only=float((p-common).sum()),single_corner=int((full["min_supply"][j,idx]==1).sum()),
                     same_image=int((truth==raw).sum()),same_shuffled=int((placebo==raw).sum()),
                     fixed_eight=int((eight["independent"][j,idx]==raw).sum()),
                     fixed_eight_joint=int((eight["joint"][j,idx]==raw).sum()),
                     supply=int(full["min_supply"][j,idx].sum()),intersection=int(full["intersection"][j,idx].sum()),
                     joint_rise=float((truth-raw).sum(dtype=float)),
                     shuffled_rise=float((placebo-raw).sum(dtype=float)),
                     joint_eight_rise=float((eight["joint"][j,idx]-eight["independent"][j,idx]).sum(dtype=float)),
                     shuffled_eight_rise=float((eight["shuffled"][j,idx]-eight["independent"][j,idx]).sum(dtype=float)))


def increment(counts,bucket,arm,risk,reference,high,prior):
    counts[(*bucket,arm)].update(images=1,high=int(high),original_high=int(prior),changed=int(high!=prior),
                                 up=int(high and not prior),down=int(prior and not high),
                                 risk=float(risk),risk_ref=float(reference),risk_delta=float(risk-reference))


def derive(item,group,gates,row,sim,settings,cells,counts):
    base,fit,order=settings[product(item)]
    full,candidates,values=online(sim,order)
    risk=ref.check_anchors(full,base,gates)
    assert row["key"]==product(item) and row["visual"]==group[bi.LOW]["visual_hash"]
    assert gate.sha_array(full)==row["maps"] and gates["p"]["arm"]==PARENT
    x=ref.bg.old.standardize(full[None].astype(float),base["p"]["layers"]).mean(axis=1)[0]
    peaks=np.argsort(-x,kind="stable")[:2]
    bucket=(item["dataset"],item["product"],item["role"],label(item) if item["role"]=="A" else "calibration")
    doses(cells,bucket,peaks,values)
    for a,features in candidates.items():
        out=ref.emit(a,features,fit[a],group)
        assert out["branch"] in ("H","L")
        increment(counts,bucket,a,out["signals"]["PKB0131"],risk,out["branch"]=="H",gates["p"]["branch"]=="H")
        yield out


def export(folder,cells,counts):
    fields=["dataset","product","role","size"]
    assert sum(v["images"] for v in cells.values())==12221*3*2
    assert sum(v["images"] for v in counts.values())==12221*len(ARMS)
    for k,v in cells.items():
        assert v["cells"]==v["images"]*(2 if k[-1]=="peaks" else 576)
        assert 0<=v["fixed_eight_joint"]<=v["fixed_eight"]<=v["cells"]
    for v in counts.values():
        assert v["changed"]==v["up"]+v["down"]
        assert v["high"]==v["original_high"]+v["up"]-v["down"]
    for table,data,keys in (("cells",cells,["layer","field"]),("gates",counts,["arm"])):
        output(folder,table,({**dict(zip(fields+keys,k,strict=True)),**v} for k,v in sorted(data.items())))


def main(path):
    state=get(path)
    cfg=state["config"]
    assert cfg["kind"]=="replay" and cfg["name"]=="G42" and cfg["arms"]==ARMS
    assert cfg["parents"]==PARENTS and cfg["samples"]==SAMPLES and cfg["maps"]=="Q09"
    runs=[info(x) for x in PARENTS]
    assert [r[0].name for r in runs]==state["parents"]
    assert all(r[2]["receipt"]==state["receipts"][s] for s,r in zip(PARENTS,runs,strict=True))
    assert all(runs[-1][1]["samples"][x]==state["samples"][x] for x in SAMPLES)
    folder=path.parent/"out"
    counts,cells=defaultdict(Counter),defaultdict(Counter)
    with maps.Evidence("Q09") as evidence,bi.Replay(folder,ARMS) as replay:
        settings,report=prepare()
        write(folder/"fits.json",report)
        for i,(item,group,gates) in enumerate(bi.sources(state),1):
            if i%250==0:
                print(i,flush=True)
                check_stop()
            sim=evidence.read(item,full=True)["maxima"]
            replay.emit(item,derive(item,group,gates,evidence.index[item["id"]],sim,settings,cells,counts))
    export(folder,cells,counts)
    replay.finish(state,anchor_checks=4*12221,maps="Q09",support_products=len(report),
                  support_queries=sum(y["n"] for y in report.values()),total_cells=12221*576*3,
                  baseline=PARENT,gate=gate.old.RISK_THRESHOLD,new_forwards=0)


if __name__=="__main__":
    main(Path(sys.argv[1]))
