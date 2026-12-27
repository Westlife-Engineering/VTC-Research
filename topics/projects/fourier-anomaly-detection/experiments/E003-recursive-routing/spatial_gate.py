"""R32. Pool at corresponding or displaced locations, then challenge all correspondence."""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
import sys
import json

import numpy as np

import layer_drop as d
from paired import label, write
from runio import product
from study import R,get,path_for,info,check_stop,sha

BASES={h:d.MOTHERS["nom",h] for h in d.HIGH}
MODES=("move8","move_m","move_pair","middle","middle_move8","peaks","middle_peaks")
SPECS={f"r32_{t}_{h}":(t,h) for t in MODES for h in BASES}
ARMS=list(SPECS)
PARENTS=[*d.PARENTS,"G30"]
PRED=[*d.PRED,"G30"]
OUTPUTS=[*d.OUTPUTS,"gate_effects.csv"]
old=d.g.old


def reduce(z):
    return d.sg.raw(z)["no_mean"]


def fields(z):
    assert z.dtype==np.float64 and z.ndim==3 and z.shape[1:]==(4,576) and np.isfinite(z).all()
    m,l,b,t=z.transpose(1,0,2)
    mb,lb=(np.roll(x,288,axis=1) for x in (m,l))
    all_raw=reduce(z.mean(1))
    # A simultaneous shift must retain sorted values, including ties.
    assert np.array_equal(all_raw,reduce(np.roll(z,288,axis=2).mean(1)))
    per_layer=reduce(z.reshape(-1,576)).reshape(len(z),4)
    return dict(original=all_raw,
                move8=reduce(((m+lb)+b+t)*.25),
                move_m=reduce(((mb+l)+b+t)*.25),
                move_pair=reduce(((mb+lb)+b+t)*.25),
                middle=reduce((l+b+t)/3),
                middle_move8=reduce((lb+b+t)/3),
                peaks=per_layer.mean(1),
                middle_peaks=per_layer[:,1:].mean(1))


def fit(normal,ref):
    assert normal.shape[1:]==(4,576) and normal.dtype==np.float32
    layers=old.location_scale(normal.astype(float),(0,2))
    assert all(np.array_equal(a,b) for a,b in zip(ref[0]["layers"],layers,strict=True))
    raw=fields(old.standardize(normal.astype(float),layers))
    stats={};report={}
    assert list(raw)==["original",*MODES]
    for name,v in raw.items():
        stat=dict(mad=old.location_scale(v))
        loc,spread=stat["mad"]
        if name=="original":
            assert all(np.array_equal(a,b) for a,b in zip(stat["mad"],ref[1]["no_mean"]["mad"],strict=True))
        hit,_=d.sg.classify(stat,v)
        report[name]=dict(n=len(normal),high=int(hit.sum()),loc=loc.item(),spread=spread.item(),
                          support_sha=d.g.sha_array(v))
        stats[name]=stat
    return (layers,stats),report


def prepare(ev):
    material,proof=d.prepare(ev)
    assert json.loads(json.dumps(proof))==get(path_for("G30","out/fits.json"))
    fits={}; report={}
    for name,raw in material.items():
        src=R/"bank"/name/"normal.npy"
        assert sha(src)==get(R/"bank/certified.json")["products"][name]
        fits[name],report[name]=fit(np.load(src,allow_pickle=False),raw[2]["all"])
    return material,fits,report,proof


def registry(state):
    cfg=state["config"]
    root,f,r,paths=info("G30")
    assert cfg["samples"]==f["config"]["samples"] and state["samples"]==f["samples"]
    assert cfg["parents"]==PARENTS and cfg["pred"]==PRED and cfg["arms"]==ARMS
    assert state["parents"]==[*f["parents"],root.name]
    assert state["receipts"]=={**f["receipts"],"G30":r["receipt"]}
    assert len(paths)==1 and cfg["outputs"]==OUTPUTS
    ids,specs,prompts,proof=d.registry(f)
    return ids,specs,prompts,proof,d.stream((paths,d.ARMS),ids)


def decisions(full,model):
    layers,stats=model
    assert full.shape==(4,576) and full.dtype==np.float32
    z=old.standardize(full[None].astype(float),layers)
    values=fields(z)
    result={}
    for mode,y in values.items():
        hit,r=d.sg.classify(stats[mode],y)
        frozen=d.sg.classify(stats["original"],y)[0] if mode!="original" else hit
        result[mode]=(bool(hit.item()),r.item(),bool(frozen.item()),y.item())
    return result


def readout(mode,h,choice,original,trajectories,field_hash):
    high,risk,_,_=choice
    action=d.HIGH[h] if high else d.bi.LOW
    owner="R12" if action==d.dm.jd.JOINT else "R01"
    source=trajectories if owner=="R12" else original
    name=BASES[h] if mode=="original" else f"r32_{mode}_{h}"
    row=d.bi.copy_action(source[action],name,high,action,dict(gate_value=risk))
    row.update(maps_sha=field_hash,parent_arm=BASES[h],action_source=owner,
               readout_source="R01" if row["readout_arm"].startswith("@R01/") else owner)
    return row


def derive(item,full,model,blocks,baseline,totals):
    original,_,trajectory,_,_,_,g17,g18=blocks
    raw_hash=d.g.sha_array(full)
    values=decisions(full,model)
    parents={**g17,**g18}
    for h,arm in BASES.items():
        row=readout("original",h,values["original"],original,trajectory,raw_hash)
        d.witness(row,parents[arm])
    prior=values["original"][0]
    no8=baseline["r30_no8_nom_j"]["branch"]=="H"
    assert no8==(baseline["r30_no8_nom_ub"]["branch"]=="H")
    size=label(item) if item["role"]=="A" else "calibration"
    for mode in MODES:
        flag,_,frozen,v=values[mode]
        ref=values["middle" if mode=="middle_peaks" else "original"][3]
        for place in ("ALL",item["product"]):
            counts=totals[item["dataset"],place,size,mode]
            counts.update(images=1,high=int(flag),ref_high=int(prior),flip=int(flag!=prior),
                          to_low=int(prior and not flag),to_high=int(not prior and flag),
                          frozen_flip=int(frozen!=prior),refit_flip=int(frozen!=flag),
                          no8_flip=int(no8!=prior),both_flip=int(no8!=prior and prior!=flag),
                          raw_less=int(v<ref),raw_more=int(v>ref),raw_equal=int(v==ref))
        for h in BASES:
            row=readout(mode,h,values[mode],original,trajectory,raw_hash)
            assert row["arm"] in SPECS
            if flag==prior:
                assert all(row[k]==parents[BASES[h]][k] for k in d.bi.SOURCE)
            yield row


def main(path):
    from tables import output
    state=get(path)
    ids,specs,prompts,stamp,source=registry(state)
    out=path.parent/"out"
    totals=defaultdict(Counter); prior_totals=Counter()
    with d.maps.Evidence("Q09") as ev,d.bi.Replay(out,ARMS) as replay:
        material,models,report,proof=prepare(ev)
        write(out/"fits.json",report)
        for i,((item,blocks),(sid,prior)) in enumerate(zip(d.aligned(ids,specs),source,strict=True)):
            if i%500==0:check_stop();print(i,flush=True)
            key=product(item)
            assert item["id"]==sid
            full=d.query_maps(ev,item,prompts[sid],blocks[0][d.g.P61],proof[key]["all"]["support"])
            assert prior=={r["arm"]:r for r in d.derive(item,full,material[key],blocks,prior_totals)}
            replay.emit(item,derive(item,full,models[key],blocks,prior,totals))
    rows=[dict(dataset=s,product=p,size=sz,mode=m,**v) for (s,p,sz,m),v in sorted(totals.items())]
    assert sum(r["images"] for r in rows)==2*12221*len(MODES)
    assert sum(prior_totals.values())==12221*12
    output(out,"gate_effects",rows)
    replay.finish(state,cache_index=stamp,original_checks=2*12221,
                  g30_checks=12221*len(d.ARMS),new_forwards=0)


if __name__=="__main__":main(Path(sys.argv[1]))
