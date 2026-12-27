"""R17: isolate maximum mixing, background, and a support-only empirical cutoff."""
from pathlib import Path
import sys
from collections import Counter
import numpy as np
from study import R,check_stop,get,path_for,sha
from paired import write
from runio import product,rows,grouped
import binary_inputs as inp
import binary_gate as bg
import reference_gate as ref
import map_store as maps

BGS=("p","s")
MODES=("pkb","no_max","no_mean","second")
VARIANTS=(*MODES[1:],"pkb_tail","second_tail")
ARMS=[f"e17_{b}_{k}" for b in BGS for k in VARIANTS]
PARENTS=["R01","G06","D09","Q09"]


def raw(z):
    """One row per support/query. Preserve exact PKB operand order."""
    assert z.ndim==2 and z.shape[1]==576 and np.isfinite(z).all()
    ordered=np.sort(z,axis=1)
    mean=z.mean(1)
    maxmix=1.375*ordered[:,-2:].mean(1)+(-0.375)*ordered[:,-1:].mean(1)
    current=maxmix-(-0.0625)*mean
    second=ordered[:,-2]
    return dict(pkb=current,no_max=second-(-0.0625)*mean,no_mean=maxmix,second=second)


def classify(stat,values):
    if "tail" in stat:
        x=values
        high=x>stat["tail"]
    else:
        x=bg.old.standardize(values,stat["mad"])/bg.old.MAD_TO_SD
        high=x>=bg.old.RISK_THRESHOLD
    assert np.isfinite(x).all()
    return high,x


def learn(normal):
    assert normal.ndim==3 and normal.shape[1:]==(4,576) and len(normal)>=2
    model={};report={}
    for b in bg.KEEP:
        layer=ref.estimate(normal[:,bg.KEEP[b]])
        signal=bg.old.standardize(np.take(normal,bg.KEEP[b],axis=1).astype(float),layer["layers"]).mean(1)
        values=raw(signal)
        assert np.array_equal(values["pkb"],bg.old.pooled_risk(signal)[0])
        stats={};info={}
        for v in ("pkb",*VARIANTS):
            y=values[v.removesuffix("_tail")]
            n=len(y);i=n-n//20-1
            if v.endswith("_tail"):
                fit=dict(tail=float(np.sort(y)[i]))
                meta=dict(cut=fit["tail"],order=i+1,rule="strict_tail")
            else:
                fit=dict(mad=bg.old.location_scale(y))
                loc,spread=fit["mad"]
                meta=dict(location=float(loc[0]),spread=float(spread[0]),rule="mad")
            if v=="pkb":
                assert all(np.array_equal(a,c) for a,c in zip(fit["mad"],layer["PKB0131"],strict=True))
            high,_=classify(fit,y)
            if v.endswith("_tail"):assert high.sum()<=n//20
            stats[v]=fit
            info[v]=dict(**meta,high=int(high.sum()),n=n)
        model[b]=(layer,stats)
        report[b]=info
    return model,report


def prepare():
    meta=get(path_for("D09","out/summary.json"))["products"]
    material={};audit={}
    for name,group in grouped(rows(["support"])).items():
        d=R/"bank"/name
        assert sha(d/"normal.npy")==meta[name]["normal"] and sha(d/"verified.json")==meta[name]["source"]
        assert [r["id"] for r in get(d/"verified.json")["refs"]]==[r["id"] for r in group]
        normal=np.load(d/"normal.npy",allow_pickle=False)
        assert normal.shape==(len(group),4,576)
        material[name],audit[name]=learn(normal)
    assert len(audit)==27
    return material,audit


def derive(full,model,group,gates,counts):
    ref.check_anchors(full,{k:v[0] for k,v in model.items()},gates)
    for b in BGS:
        (norm,stats)=model[b]
        layer=np.take(full,bg.KEEP[b],axis=0).astype(float)
        signal=bg.old.standardize(layer[None],norm["layers"]).mean(1)
        y=raw(signal)
        high,x=classify(stats["pkb"],y["pkb"])
        assert float(x[0])==gates[b]["signals"]["PKB0131"] and high[0]==(gates[b]["branch"]=="H")
        for v in VARIANTS:
            a=f"e17_{b}_{v}"
            high,x=classify(stats[v],y[v.removesuffix("_tail")])
            flag=bool(high[0]);action=inp.HIGH if flag else inp.LOW
            r=inp.copy_action(group[action],a,flag,action,dict(gate_value=float(x[0])))
            r["maps_sha"]=gates[b]["maps_sha"]
            counts[a]+=int(flag!=(gates[b]["branch"]=="H"))
            yield r


def main(file):
    state=get(file);cfg=state["config"];out=file.parent/"out"
    assert cfg["arms"]==ARMS and cfg["pred"]==["R01","G06"] and cfg["parents"]==PARENTS
    assert cfg["samples"]==["support","A","calibration"] and cfg["kind"]=="replay"
    fitted,audit=prepare()
    counts=Counter()
    with maps.Evidence("Q09") as e,inp.Replay(out,ARMS) as replay:
        write(out/"fits.json",audit)
        for i,(row,group,gates) in enumerate(inp.sources(state)):
            if i%500==0:check_stop()
            assert e.index[row["id"]]["visual"]==group[inp.LOW]["visual_hash"]
            full=maps.expand(e.read(row,full=True)["maxima"])
            replay.emit(row,derive(full,fitted[product(row)],group,gates,counts))
    replay.finish(state,changed=counts,anchor_checks=12221*4)


if __name__=="__main__":
    main(Path(sys.argv[1]))
