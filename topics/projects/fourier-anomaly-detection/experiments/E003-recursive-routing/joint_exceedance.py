"""R53. Boolean coincidence between distinct layers at one or two cells."""
from __future__ import annotations
from collections import Counter,defaultdict
from itertools import combinations
import os
from pathlib import Path
import sys

import numpy as np

import binary_inputs as bi
from control import R,E,sha,get,digest
import gate_replay as g
import map_store as maps
from paired import label,write
from runio import product,rows,grouped
import simple_gate as sg
from study import info,path_for,check_stop
from switches import blocks
from tables import output

CHANNELS=("merger","eight","sixteen","twentyfour")
PAIRS=tuple(combinations(range(4),2))
SPECS={f"r53_{align}_{n}":(align,n) for align in ("local","any") for n in (1,2)}
ARMS=list(SPECS)
PARENTS=[*sg.PARENTS,"G17"]
FILES=["predictions.jsonl","summary.json","audit.json","fits.json","signals.csv","pairs.csv"]


def config():
    c=get(E/"configs/G17.json")
    return dict(c,name="G53",program="joint_exceedance.py",parents=PARENTS,decision="records/R53.md",
                arms=ARMS,outputs=FILES,code=list(dict.fromkeys([*c["code"],"simple_gate.py","tables.py",
                     "test_joint_exceedance.py","stage_joint_exceedance.py"])))


def fit(support):
    n=len(support)
    if n not in (12,32) or support.shape!=(n,4,576) or support.dtype!=np.float32:
        raise ValueError("normal maps must be real, full-image LOO rows")
    assert 0<=support.min()<=support.max()<=2
    peaks=np.max(support,axis=-1).astype(float)
    ordered=np.sort(peaks,axis=0)
    med=(ordered[n//2-1]+ordered[n//2])/2
    assert np.array_equal(med,np.median(peaks,0))
    return med


def events(full,med):
    if full.shape!=(4,576) or med.shape!=(4,) or med.dtype!=np.float64:
        raise ValueError("expected four distance fields in the original order")
    assert 0<=full.min()<=full.max()<=2 and 0<=med.min()<=med.max()<=2
    above=full.astype(float)>med[:,None]
    counts=above.sum(1)
    # A pair is a fixed pair of channels for both witnesses in the two-cell test.
    aligned=np.array([int(np.count_nonzero(above[i]&above[j])) for i,j in PAIRS])
    separate=np.array([min(counts[i],counts[j]) for i,j in PAIRS])
    assert np.all(aligned<=separate)
    assert np.sort(counts)[-2]==separate.max() and (aligned.max()>0)==(above.sum(0).max()>=2)
    assert np.array_equal((above.astype(np.int16)@above.astype(np.int16).T)[np.triu_indices(4,1)],aligned)
    return {"local":aligned,"any":separate},counts


def support(evidence):
    model,report=sg.prepare()
    assert report==get(path_for("G17","out/fits.json"))
    d09=get(path_for("D09","out/summary.json"))["products"]
    certified=get(R/"bank/certified.json")["products"]
    stats,archive={},{}
    for name,records in grouped(rows(["support"])).items():
        check_stop()
        folder=R/"bank"/name
        assert sha(folder/"normal.npy")==d09[name]["normal"]==certified[name]
        assert d09[name]["n"]==len(records)
        refs=get(folder/"verified.json")["refs"]
        assert len(refs)==len(records)
        for j,item in enumerate(records):
            sr=evidence.index[item["id"]]
            assert sr["key"]==name and sr["role"]=="support" and sr["support_index"]==j
            assert sr["image"]==item["sha256"] and sr["visual"]==refs[j]["visual_hash"]
        normal=np.load(folder/"normal.npy",allow_pickle=False)
        med=fit(normal)
        stats[name]=(med,model[name])
        archive[name]=dict(n=len(normal),source=certified[name],med=med.tolist(),order=CHANNELS,
                           ids=digest([r["id"] for r in records]))
    assert len(stats)==27 and sum(v["n"] for v in archive.values())==844
    return stats,archive


def derive(full,med,group,parent,bucket,counts,pairs):
    result,channels=events(full,med)
    parent_high=parent["branch"]=="H"
    for a,(mode,need) in SPECS.items():
        passes=result[mode]>=need
        high=bool(passes.any())
        witnesses=int(passes.sum())
        value=int(result[mode].max())
        assert high==(value>=need)
        other=bool((result["any"]>=need).any())
        action=bi.HIGH if high else bi.LOW
        r=bi.copy_action(group[action],a,high,action,dict(peak_count=value))
        r.update(maps_sha=parent["maps_sha"],required=need,aligned=mode=="local",pairs=witnesses)
        if high==parent_high:
            assert all(r[k]==parent[k] for k in bi.SOURCE)
        key=(*bucket,a)
        counts[key].update(images=1,high=int(high),prior=int(parent_high),
                    changed=int(high!=parent_high),up=int(high and not parent_high),down=int(parent_high and not high),
                    separate_only=int(not high and other),unique=int(witnesses==1),pairs=witnesses,
                    exceedances=int(channels.sum()),merger_exceeds=int(channels[0]),max_count=value)
        for i,(j,k) in enumerate(PAIRS):
            pairs[(*key,CHANNELS[j],CHANNELS[k])].update(images=1,active=int(passes[i]),
                exclusive=int(passes[i] and witnesses==1),local=int(result["local"][i]),any=int(result["any"][i]))
        yield r


def main(path):
    state=get(path)
    assert state["config"]==config() and os.environ["CUDA_VISIBLE_DEVICES"]==""
    runs={k:info(k) for k in PARENTS}
    assert state["receipts"]=={k:v[2]["receipt"] for k,v in runs.items()}
    assert state["parents"]==[r[0].name for r in runs.values()]
    prev=runs["G17"][1]
    assert prev["receipts"]=={k:state["receipts"][k] for k in sg.PARENTS}
    assert prev["samples"]==state["samples"] and prev["config"]["arms"]==sg.ARMS
    old=blocks(runs["G17"][3],sg.ARMS)
    counts=defaultdict(Counter);pairs=defaultdict(Counter);audit=Counter()
    out=path.parent/"out"
    with maps.Evidence("Q09") as source,bi.Replay(out,ARMS) as replay:
        material,archive=support(source)
        write(out/"fits.json",archive)
        for i,((r,group,gates),(sid,witness)) in enumerate(zip(bi.sources(state),old,strict=True)):
            if i%500==0:
                check_stop()
                print(i,flush=True)
            assert sid==r["id"] and source.index[sid]["visual"]==group[bi.LOW]["visual_hash"]
            full=maps.expand(source.read(r,full=True)["maxima"])
            med,model=material[product(r)]
            assert g.sha_array(full)==source.index[sid]["maps"]
            assert {x["arm"]:x for x in sg.derive(full,model,group,gates,audit)}==witness
            bucket=(r["dataset"],r["product"],r["role"],label(r) if r["role"]=="A" else "calibration")
            replay.emit(r,derive(full,med,group,gates["p"],bucket,counts,pairs))
    assert sum(c["images"] for c in counts.values())==len(ARMS)*12221
    for key,row in counts.items():
        assert row["high"]==row["prior"]+row["up"]-row["down"] and row["changed"]==row["up"]+row["down"]
        assert sum(pairs[(*key,CHANNELS[j],CHANNELS[k])]["exclusive"] for j,k in PAIRS)==row["unique"]
    keys=("dataset","product","role","size","arm")
    output(out,"signals",(dict(zip(keys,k,strict=True),**v) for k,v in sorted(counts.items())))
    output(out,"pairs",(dict(zip((*keys,"first","second"),k,strict=True),**v) for k,v in sorted(pairs.items())))
    replay.finish(state,original_checks=4*12221,simple_checks=12221*len(sg.ARMS),
                  active_pairs=6,support_queries=844,new_forwards=0)


if __name__=="__main__":main(Path(sys.argv[1]))
