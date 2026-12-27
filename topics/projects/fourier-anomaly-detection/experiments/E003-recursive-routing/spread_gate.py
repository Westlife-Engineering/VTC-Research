"""G66. Hold both actions fixed, cross retrieval support with the fitted cutoff."""
from __future__ import annotations
from collections import Counter,defaultdict
from itertools import product as cartesian
import os
from pathlib import Path
import sys

import numpy as np

import affine_gate as ag
import binary_inputs as bi
from control import E,R,get,digest,sha
import gate_replay as gate
import map_store as maps
from paired import write,label
import row_gate as rg
import row_verify as rv
from runio import product,grouped,rows
import spread_stability as spread
from study import info,manifest,path_for,check_stop
from switches import blocks
from tables import output

BANKS=("full","typical","whole")
BACKGROUNDS=("rpb","uen")
SCALES=("mad","pair")
WITNESS={("full",b,"mad"):"r60_"+b for b in BACKGROUNDS}
WITNESS.update({(bank,"rpb","mad"):rg.named("G22",bank,"pkb") for bank in BANKS[1:]})
DESIGN={k:WITNESS.get(k,"r66_"+"_".join(k)) for k in cartesian(BANKS,BACKGROUNDS,SCALES)}
ARMS=[v for k,v in DESIGN.items() if k not in WITNESS]
OUTPUTS=["predictions.jsonl","fits.json","dispatch.csv","summary.json","audit.json"]
PARENTS=["R01","G06","G17","Q09","D09","D22","Q22","G22","G60"]


def config():
    c=get(E/"configs/G22.json")
    more=["stage_spread.py","affine_gate.py","spread_stability.py","drop_reference.py","pair_removal.py",
          "test_spread_gate.py","test_spread_stability.py","SPREAD_STABILITY.md","configs/G22.json","row_gate.py",
          "simple_gate.py","tables.py"]
    return dict(c,name="G66",program="spread_gate.py",decision="records/R66.md",
                parents=PARENTS,arms=ARMS,outputs=OUTPUTS,reserve_bytes=1_500_000_000,
                code=list(dict.fromkeys(c["code"]+more)))


def fit(normal):
    old=ag.fit(normal)
    assert not any(old["layer_floor"])
    pools=ag.pools(normal,old["ratio"])
    rules={}
    for bg in BACKGROUNDS:
        y=pools["r60_"+bg]
        rules[bg]={}
        for m in SCALES:
            cut=float(spread.cut(y,m=="pair"))
            scale=float(spread.spread(y,m=="pair"))
            if m=="mad":
                assert old["arms"]["r60_"+bg]["cut"]==cut and scale>0
            assert np.isfinite(cut) and scale>0
            rules[bg][m]=dict(cut=cut,spread=scale,median=float(np.median(y)),high=int((y>=cut).sum()))
    return dict(n=len(normal),normal=rv.sha_array(normal),ratio=old["ratio"],rules=rules)


def fields(item,q22,q09,full,omit=None):
    sid=item["id"]
    a,b=q22.index[sid],q09.index[sid]
    for k in ("id","key","role","image","n","support_index","signature","visual"):
        assert a[k]==b[k],k
    assert a["image"]==item["sha256"] and a["key"]==product(item)
    assert a["support_index"]==omit and (omit is not None)==(item["role"]=="support")
    d=q22.read(item)
    assert np.array_equal(full[0],d[0]) and rv.sha_array(d[0])==a["merger"]
    x={"full":full,**{name:rv.four(d,name) for name in BANKS[1:]}}
    assert all(t.shape==(4,576) and t.dtype==np.float32 for t in x.values())
    return x


def prepare(q22,q09):
    old=get(path_for("G22","out/fits.json"))
    affine=get(path_for("G60","out/fits.json"))
    checked=get(path_for("D09","out/summary.json"))["products"]
    banks=get(path_for("D22","out/summary.json"))["products"]
    result={}
    for key,items in grouped(rows(["support"])).items():
        check_stop()
        p=R/"bank"/key/"normal.npy"
        n=len(items)
        assert n==banks[key]["n"]==old[key]["n"]==affine[key]["n"]==checked[key]["n"]
        assert old[key]["whole"]==banks[key]["whole"]
        assert digest([x["id"] for x in items])==old[key]["ids"]==affine[key]["ids"]==banks[key]["ids"]
        assert sha(p)==checked[key]["normal"]==affine[key]["source"]==banks[key]["normal"]
        x=np.load(p,allow_pickle=False)
        assert x.shape==(n,4,576)
        inputs=[fields(r,q22,q09,x[j],j) for j,r in enumerate(items)]
        result[key]={}
        for bank in BANKS:
            normal=np.stack([t[bank] for t in inputs])
            assert rg.fit(normal)[1]==old[key]["models"][bank]
            f=fit(normal)
            if bank=="full":
                assert f["ratio"]==affine[key]["ratio"]
                for b in BACKGROUNDS:
                    assert f["rules"][b]["mad"]["cut"]==affine[key]["arms"]["r60_"+b]["cut"]
            result[key][bank]=f
    assert len(result)==27 and sum(v["full"]["n"] for v in result.values())==844
    return result


def scores(x,stats):
    assert tuple(x)==BANKS
    vals={name:ag.pools(v[None],stats[name]["ratio"]) for name,v in x.items()}
    result={}
    for k in DESIGN:
        name,b,m=k
        value=float(vals[name]["r60_"+b][0])
        cut=stats[name]["rules"][b][m]["cut"]
        result[k]=(value>=cut,value,cut)
    return result


def predict(item,group,x,stats,prior,tally):
    pred=scores(x,stats)
    bucket=item["dataset"],item["product"],item["role"],label(item) if item["role"]=="A" else "calibration"
    for k,a in DESIGN.items():
        bank,b,m=k
        high,y,t=pred[k]
        action=bi.HIGH if high else bi.LOW
        r=bi.copy_action(group[action],a,high,action,dict(pool=y,cut=t))
        r["maps_sha"]=rv.sha_array(x[bank])
        mad=pred[bank,b,"mad"]
        uncompressed=pred["full",b,m][0]
        assert mad[1]==y and (high==mad[0] or (t<mad[2])==high)
        tally[(*bucket,a)].update(images=1,high=int(high),mad_high=int(mad[0]),equal=int(y==t),
            spread_up=int(high and not mad[0]),spread_down=int(mad[0] and not high),
            bank_up=int(high and not uncompressed),bank_down=int(uncompressed and not high))
        if k in WITNESS:
            old=prior[a]
            assert all(r[j]==old[j] for j in (*bi.SOURCE,"arm","branch","action","maps_sha","x"))
            if bank=="full":assert old["signals"]==r["signals"]
        else:
            yield r


def registry(state):
    assert state["config"]==config() and os.environ["CUDA_VISIBLE_DEVICES"]==""
    runs={k:info(k) for k in PARENTS}
    assert state["parents"]==[v[0].name for v in runs.values()]
    assert state["receipts"]=={k:v[2]["receipt"] for k,v in runs.items()}
    assert state["samples"]=={k:sha(manifest(k)) for k in config()["samples"]}
    for tag,arms in (("G22",rg.names("G22")),("G60",ag.ARMS)):
        old=runs[tag][1]
        assert old["samples"]==state["samples"] and old["config"]["arms"]==arms
        assert old["receipts"]=={k:state["receipts"][k] for k in old["config"]["parents"]}
    assert runs["G60"][1]["code"]["affine_gate.py"]==state["code"]["affine_gate.py"]
    assert runs["G22"][1]["code"]["row_gate.py"]==state["code"]["row_gate.py"]
    return runs


def main(path):
    state=get(path)
    runs=registry(state)
    folder=path.parent/"out"
    tally=defaultdict(Counter)
    previous=blocks(runs["G22"][3],rg.names("G22"))
    affine=blocks(runs["G60"][3],ag.ARMS)
    with rv.RowEvidence("Q22") as q22,maps.Evidence("Q09") as q09,bi.Replay(folder,ARMS) as repl:
        fits=prepare(q22,q09)
        write(folder/"fits.json",fits)
        for i,((item,group,gates),(sid,old),(sid2,base)) in enumerate(zip(bi.sources(state),previous,affine,strict=True),1):
            if i%500==0:
                print(i,flush=True)
                check_stop()
            assert sid==sid2==item["id"] and q09.index[sid]["visual"]==group[bi.LOW]["visual_hash"]
            assert q09.index[sid]["signature"]==digest({k:group[bi.LOW][k] for k in gate.SIGNATURE})
            raw=maps.expand(q09.read(item,full=True)["maxima"])
            assert gate.sha_array(raw)==q09.index[sid]["maps"]==gates["p"]["maps_sha"]
            x=fields(item,q22,q09,raw)
            repl.emit(item,predict(item,group,x,fits[product(item)],{**old,**base},tally))
    names=("dataset","product","role","size","arm")
    assert sum(v["images"] for v in tally.values())==len(DESIGN)*12221
    for v in tally.values():
        assert v["high"]-v["mad_high"]==v["spread_up"]-v["spread_down"]
    output(folder,"dispatch",(dict(zip(names,k,strict=True),**c) for k,c in sorted(tally.items())))
    repl.finish(state,maps=["Q09","Q22"],witnesses=list(WITNESS.values()),witness_checks=12221*4,new_forwards=0)


if __name__=="__main__":main(Path(sys.argv[1]))
