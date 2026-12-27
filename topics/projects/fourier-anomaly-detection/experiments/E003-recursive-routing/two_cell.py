"""D20. Numerical witnesses for the two possible decisions of the no-mean gate."""
import json
import sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from control import get, digest
from study import info, check_stop, path_for
from runio import product, rows
from verify_run import readlines
from paired import write, label
from tables import output
import map_store as maps
import simple_gate as sg
from gate_replay import sha_array, old

T = old.RISK_THRESHOLD
GAP = 1.e-10
MIDDLE = 3*2304*1280*2
QUERY = 3*2*1280*2
TARGET = "e17_p_no_mean"
PARENTS = ["D01","D09","Q09","G17"]
ACTIONS = ["prefix","zero",*[where+str(m) for where in ("upper","merger","shift") for m in (1,4)]]


def energy(fields, model):
    layer, stats = model
    z = old.standardize(fields.astype(float),layer["layers"]).mean(1)
    val = sg.raw(z)["no_mean"]
    high, risk = sg.classify(stats["no_mean"],val)
    assert np.array_equal(risk>=T,high) and np.isfinite(risk).all()
    return risk,z


def top(v):
    assert v.shape==(576,) and np.isfinite(v).all()
    return np.argsort(-v,kind="stable")[:2]


def refine(part, exact, indices, count):
    # 'exact' is a measurement witness only. Access is limited to the two
    # requested cells and to coordinates fixed before inspecting the complement.
    assert part.shape==exact.shape==(3,576,4)
    assert len(indices)==len(set(indices))==2 and count in (1,4)
    pending=part[:,indices]
    if count==4:
        lo=hi=exact[:,indices].max(2)
    else:
        far=pending.argmax(2)
        layers=np.arange(3)[:,None]
        lo=exact[layers,indices[None],far]
        assert lo.shape==(3,2)
        pending[layers,np.arange(2)[None],far]=lo
        hi=pending.max(2)
    return lo,hi


def bounds(pre,exact,starts):
    # Order is prefix-low + zero-high, then 2 maps (lo/hi) per refinement.
    base=starts.copy()
    base[1:]=0
    grow=[base,starts]
    for ix in (top(pre),top(starts[0]),(top(pre)+288)%576):
        for count in (1,4):
            lo,hi=refine(exact[0],exact[1],ix,count)
            left,right=base.copy(),starts.copy()
            left[1:,ix]=lo; right[1:,ix]=hi
            grow.extend((left,right))
    return np.stack(grow)


def decide(lo,hi,truth):
    assert np.isfinite([lo,hi,truth]).all()
    assert lo<=truth+GAP and truth<=hi+GAP
    high=lo>T+GAP
    low=hi<T-GAP
    assert not (high and low)
    assert not high or truth>=T
    assert not low or truth<T
    return "L" if low else "H" if high else "?"


def simulate(sim,idx,model):
    assert sim.shape in ((12,maps.WIDTH),(32,maps.WIDTH)) and sim.dtype==np.float32
    assert sorted(set(idx))==list(idx) and len(idx)==8 and 0<=idx[0]<=idx[-1]<len(sim)
    full=maps.expand(sim)
    first=maps.middle_only(sim,idx)
    pre,true=[(np.float32(1)-np.clip(s[:,576:].max(0),-1.,1.)).reshape(3,576,4) for s in (sim[idx],sim)]
    assert np.array_equal(first[1:],pre.max(2)) and np.array_equal(full[1:],true.max(2))
    assert (pre>=true).all()
    values,z=energy(np.stack((full,first)),model)
    truth,upper=map(float,values)
    sub=bounds(z[1],(pre,true),first)
    assert (sub[::2]<=full).all() and (sub[1::2]>=full).all()
    risk,_=energy(sub,model)
    assert risk[1]==upper
    decisions=[decide(l,h,truth) for l,h in risk.reshape(-1,2)]
    assert len(decisions)==len(ACTIONS)-1
    for a,b in zip(decisions[1::2],decisions[2::2],strict=True):
        assert a=="?" or a==b
    if decisions[0]!="?":
        assert decisions==[decisions[0]]*len(decisions)
    prefix="L" if upper<T-GAP else "?"
    assert prefix=="?" or prefix==decisions[0]
    decisions.insert(0,prefix)
    return dict(risk=truth,lower=float(risk[0]),upper=upper,branch="H" if truth>=T else "L",
                maps_sha=sha_array(full),decisions=decisions,
                bounds=[[float(a),float(b)] for a,b in risk.reshape(-1,2)])


def costs(report,n):
    pre,free=report["decisions"][:2]
    for method,verdict in zip(ACTIONS,report["decisions"],strict=True):
        first=method in ("prefix","zero")
        entered=not first and free=="?"
        count=int(method[-1]) if entered else 0
        high=verdict=="H"
        low=verdict=="L"
        saved=(n-8)*MIDDLE if low or high else 0
        base=(n-8)*MIDDLE if pre=="L" else 0
        assert saved>=base
        assert verdict in (report["branch"],"?")
        yield method,dict(images=1,high=int(report["branch"]=="H"),low_exit=int(low),high_exit=int(high),
                 supplement=int(entered),fallback=int(not (low or high)),
                 full_bytes=n*MIDDLE,host_scan_min=int(entered)*(n-8)*MIDDLE,
                 query_return_min=count*QUERY,host_mode_saved=saved,host_mode_extra=saved-base,
                 gpu_mode_saved=((n-8)*MIDDLE if (not entered and (low or high)) else 0))


def main(file):
    state=get(file);cfg=state["config"]
    assert cfg["parents"]==PARENTS and cfg["methods"]==ACTIONS
    assert cfg["samples"]==["support","A","calibration"] and cfg["kind"]=="analysis"
    out=file.parent/"out"; out.mkdir()
    for t in PARENTS:
        directory,spec,s,files=info(t)
        assert s["receipt"]==state["receipts"][t] and directory.name in state["parents"]
        if t=="G17":
            assert spec["samples"]==state["samples"]
            predictions=files
    data={r["id"]:r for r in rows(["A","calibration"])}
    orders=get(path_for("D01","out/orders.json"))
    keys=sg.grouped(rows(["support"]))
    models,verified=sg.prepare()
    assert verified==get(path_for("G17","out/fits.json"))
    perms={}
    for name,v in orders.items():
        assert v["ordered_id_hash"]==digest([r["id"] for r in keys[name]])
        perms[name]=sorted(v["methods"]["random"]["order"][:8])
    groups=defaultdict(Counter);seen=set()
    with maps.Evidence("Q09") as ev, (out/"diagnostic.jsonl").open("x") as raw:
        for path in predictions:
            for item in readlines(path):
                if item["arm"]!=TARGET:continue
                sid=item["id"]; rec=data[sid]; name=product(rec)
                assert sid not in seen and item["role"]==rec["role"]
                seen.add(sid)
                assert item["visual_hash"]==ev.index[sid]["visual"]
                sim=ev.read(rec,full=True)["maxima"]
                assert len(sim)==orders[name]["n"]
                report=simulate(sim,perms[name],models[name]["p"])
                assert report["maps_sha"]==item["maps_sha"] and report["risk"]==item["signals"]["gate_value"]
                assert report["branch"]==item["branch"]
                raw.write(json.dumps(dict(id=sid,**report),allow_nan=False,separators=(",",":"))+"\n")
                size="calibration" if rec["role"]=="calibration" else label(rec)
                for method,counts in costs(report,len(sim)):
                    for key in ((rec["product"],size),("ALL",size),("ALL","all")):
                        groups[(rec["dataset"],rec["role"],*key,method)].update(counts)
                if len(seen)%500==0:
                    check_stop(); print(len(seen),flush=True)
    assert seen==data.keys() and len(seen)==12221
    report=[]
    for (d,r,p,z,m),v in sorted(groups.items()):
        assert v["low_exit"]+v["high_exit"]+v["fallback"]==v["images"]
        assert v["high_exit"]<=v["high"] and v["low_exit"]<=v["images"]-v["high"]
        assert v["gpu_mode_saved"]<=v["host_mode_saved"]
        if z=="all":
            assert v["images"]=={("VisA","A"):1516,("MVTec","A"):865,("VisA","calibration"):6932,
                                  ("MVTec","calibration"):2908}[d,r]
        report.append(dict(dataset=d,role=r,product=p,size=z,method=m,**v,
                       extra_pct=100*v["host_mode_extra"]/v["full_bytes"],
                       saved_pct=100*v["host_mode_saved"]/v["full_bytes"],
                       gpu_saved_pct=100*v["gpu_mode_saved"]/v["full_bytes"]))
    output(out,"costs",report)
    write(out/"summary.json",dict(checked=len(seen),methods=ACTIONS,parents=state["receipts"],
                 aggregates=[r for r in report if r["size"]=="all"]))
    print("verified",len(seen),len(ACTIONS),"upper and lower bounds")


if __name__=="__main__":
    main(Path(sys.argv[1]))
