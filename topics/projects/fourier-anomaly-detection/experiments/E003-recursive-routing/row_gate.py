"""R22 and R24. Same four-map gate and immutable actions, changing only the middle bank."""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np

from control import R,get,sha,digest
from runio import grouped,product,rows
from study import path_for,select_paths,check_stop
from paired import label,write
import map_store as maps
import binary_inputs as inp
import reference_gate as ref
import simple_gate as sg
import row_verify as rv
from switches import blocks
from tables import output

SPECS={"G22":rv.mem.POLICIES,"G24":rv.MODES}
BGS={"pkb":"b6_p_bin","no_mean":"e17_p_no_mean"}


def named(study,key,bg):
    assert key in SPECS[study] and bg in BGS
    return f"r{study[1:]}_{key}_{bg}"


def names(study):
    return [named(study,m,b) for m in SPECS[study] for b in BGS]


def fit(x):
    assert x.shape[1:]==(4,576) and len(x) in (12,32) and x.dtype==np.float32
    params,report=sg.learn(x)
    actual=params["p"]
    return actual,dict(layers=ref.as_list(actual[0])["layers"],fits={k:report["p"][k] for k in BGS},
                       normal_sha=rv.sha_array(x),examples=len(x))


def score(x,fitted):
    assert x.shape==(4,576) and x.dtype==np.float32
    norm,stat=fitted
    z=sg.bg.old.standardize(x[None].astype(float),norm["layers"]).mean(1)
    signals=sg.raw(z)
    result={}
    for k in BGS:
        flag,v=sg.classify(stat[k],signals[k])
        result[k]=(bool(flag[0]),float(v[0]))
    return result


def prepare(study,source):
    book=get(path_for("D22","out/summary.json"))["products"]
    d09=get(path_for("D09","out/summary.json"))["products"]
    result={};meta={}
    for key,records in grouped(rows(["support"])).items():
        check_stop()
        stats=book[key]
        n=stats["n"]
        assert len(records)==n and stats["ids"]==digest([r["id"] for r in records])
        filename=R/"bank"/key/"normal.npy"
        assert sha(filename)==stats["normal"]==d09[key]["normal"]
        normal=np.load(filename,allow_pickle=False)
        values={};report={}
        values["full"],report["full"]=fit(normal)
        series=[]
        for j,r in enumerate(records):
            assert r["label"]==0 and source.index[r["id"]]["support_index"]==j
            series.append(source.read(r))
        for mode in SPECS[study]:
            x=np.stack([rv.four(s,mode) for s in series])
            assert np.array_equal(x[:,0],normal[:,0])
            values[mode],report[mode]=fit(x)
        if study=="G22":
            # Quantify possible GPU/CPU prefix differences separately from the principal physical result.
            direct=rv.normal_whole(key,stats,d09[key])
            values["check"],report["check"]=fit(direct)
        result[key]=values
        meta[key]=dict(models=report,ids=stats["ids"],n=n,whole=stats["whole"])
    assert len(meta)==27
    return result,meta


def decision(flag,value,a,b,x,group):
    action=inp.HIGH if flag else inp.LOW
    assert group[action]["steps"]==192
    key="PKB0131" if b=="pkb" else "gate_value"
    v=inp.copy_action(group[action],a,flag,action,{key:value})
    v["maps_sha"]=rv.sha_array(x)
    return v


def derive(study,rec,group,gates,original,x,sim,values,stats,tallies):
    full=maps.expand(sim)
    assert np.array_equal(x[0],full[0])
    baseline=score(full,values["full"])
    for b,(flag,v) in baseline.items():
        old=gates["p"] if b=="pkb" else original
        assert old["arm"]==BGS[b] and old["maps_sha"]==rv.sha_array(full)
        expected=decision(flag,v,BGS[b],b,full,group)
        assert all(expected[k]==old[k] for k in expected), (rec["id"],b)
    bucket=rec["dataset"],rec["product"],rec["role"],label(rec)
    for m in SPECS[study]:
        z=rv.four(x,m)
        joint_check={};fit_check={};query_check={}
        if m=="whole":
            witness=maps.middle_only(sim,stats["whole"])
            rv.compare(z,witness)
            joint_check=score(witness,values["check"])
            fit_check=score(z,values["check"])
            query_check=score(witness,values["whole"])
        calc=score(z,values[m])
        for b,(flag,v) in calc.items():
            a=named(study,m,b)
            was,w=baseline[b]
            changes=dict(images=1,original_high=int(was),high=int(flag),
                         changed=int(was!=flag),to_high=int(flag and not was),to_low=int(was and not flag),
                         abs_difference=abs(v-w),witness_checked=int(m=="whole"))
            if m=="whole":
                changes.update(cross_path=int(flag!=joint_check[b][0]),
                               cross_fit=int(flag!=fit_check[b][0]),
                               cross_query=int(flag!=query_check[b][0]),
                               joint_shift=abs(v-joint_check[b][1]))
            tallies[(*bucket,a,BGS[b])].update(changes)
            yield decision(flag,v,a,b,z,group)


def main(path):
    state=get(path);cfg=state["config"];study=cfg["name"]
    assert cfg["samples"]==["support","A","calibration"] and cfg["arms"]==names(study)
    assert cfg["pred"]==["R01","G06"] and cfg["kind"]=="replay"
    assert cfg["parents"]==["R01","G06","G17","Q09","D09","D22",cfg["maps"]]
    assert cfg["maps"].startswith("Q22")
    arm_list=names(study)
    folder=path.parent/"out"
    book=get(path_for("D22","out/summary.json"))["products"]
    e17=blocks(select_paths(["G17"]),sg.ARMS)
    counts=defaultdict(Counter)
    with rv.RowEvidence(cfg["maps"]) as raw,maps.Evidence("Q09") as q09,inp.Replay(folder,arm_list) as replay:
        fitted,audit=prepare(study,raw)
        write(folder/"fits.json",audit)
        for i,((r,g,old),(sid,opts)) in enumerate(zip(inp.sources(state),e17,strict=True),1):
            if i%500==0:
                check_stop()
                print(i,flush=True)
            assert sid==r["id"] and raw.index[sid]["visual"]==q09.index[sid]["visual"]==g[inp.LOW]["visual_hash"]
            x=raw.read(r)
            sim=q09.read(r,full=True)["maxima"]
            key=product(r)
            replay.emit(r,derive(study,r,g,old,opts[BGS["no_mean"]],x,sim,fitted[key],book[key],counts))
    assert sum(c["images"] for c in counts.values())==len(arm_list)*12221
    assert all(c["changed"]==c["to_high"]+c["to_low"] for c in counts.values())
    cols=["dataset","product","role","size","arm","parent"]
    output(folder,"dispatch",(dict(zip(cols,k),**dict(v)) for k,v in sorted(counts.items())))
    replay.finish(state,anchor_checks=12221*2,maps=cfg["maps"],products=len(audit),
                  witness_checked=sum(c["witness_checked"] for c in counts.values()),
                  witness_flips=sum(c["cross_path"] for c in counts.values()) if study=="G22" else None)


if __name__=="__main__":
    main(Path(sys.argv[1]))
