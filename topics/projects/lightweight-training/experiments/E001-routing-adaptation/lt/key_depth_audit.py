"""K4. Fixed-span image-key access, suffix gain and layer schedule. CPU audit only."""
import argparse
from collections import defaultdict
import gzip
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from . import key_access_audit as k1, key_gain_audit as k2
from .control_score import digest, read, stable
from .locks import ROOT
from .score_io import check, FIELDS
from .swap_brief import receipt

HISTORY = ROOT/"scores/key-gain-audit-20261228T031627Z-gpu41-ec09b7d0-bb03-4d5b-ae04-74a359e12fdf"
HISTORY_SHA = "50ef69a4ff5942019c85ff5122835c67b32159bfcdf2ad0430d728724de3e314"
PLAN = k1.EXP/"configs/k4.json"
MODES = ("core1","open1","core4","open4","early4","late4")
ARMS = (*MODES,"zero_16","tail4_16")
REPLAY = {"core1":"both","open1":"tail","open4":"compensate"}
PAIRS = dict(inner1=("core1","open1"),inner4=("core4","open4"),
             suffix_core=("core1","core4"),suffix_open=("open1","open4"),
             early_alone=("core4","early4"),late_alone=("core4","late4"),
             early_given_late=("late4","open4"),late_given_early=("early4","open4"),
             early_minus_late=("late4","early4"),core4_minus_short=("tail4_16","core4"),
             core1_minus_short=("zero_16","core1"))


def history():
    check(digest(HISTORY/"summary.json")==HISTORY_SHA,"K2 receipt")
    old = read(HISTORY/"summary.json")
    check(old["configuration"]==dict(K1=k1.CONFIG_SHA,K2=k2.CONFIG_SHA) and
          old["operator"]==k1.MODULES and old["groups"]==384 and
          all(digest(HISTORY/f)==h for f,h in old["outputs"].items()),"K2 outputs or configurations")
    for m in ("key_access_audit","key_gain_audit"):
        check(digest(k1.EXP/"lt"/(m+".py"))==old["source"][m],"K1/K2 scorer drift")
    dirs = [ROOT/"runs"/r["run_id"] for r in old["runs"] if r["label"].startswith("K2-")]
    panels,arms,locks,meta = k2.collect(ROOT,dirs)
    check(meta["runs"]==old["runs"] and meta["files"]==old["files"],"K1/K2 chain changed")
    return panels,arms,locks,meta


def policy(mode,core):
    check(mode in MODES and len(core)==16 and core==sorted(set(core)),"invalid core or arm")
    lo,hi = dict(early4=(0,14),late4=(14,28)).get(mode,(0,28) if mode.startswith("open") else (0,0))
    return dict(arm=mode,core=core,active=core,gain=int(mode[-1]),inner_gain=1,open_layers=list(range(lo,hi)))


def layout(r,t,base,mode,locks):
    ref,q = t["slots"]
    vid = r["view_id"]
    meta = dict(q["meta"])
    check(t["route"]==base+"__"+mode and vid==t["view_id"] and (vid,base,64) in locks["feature"] and r["support_view_ids"][0] in locks["ref"]
          and meta.pop("key_depth",None)==policy(mode,locks["idx"][vid,base,16]),"K4 schedule or core")
    k1.layout(r,dict(t,slots=[ref,dict(q,meta=meta)]),base,64,"native64",locks)


def exact(old,new):
    check(old.keys()==new.keys() and len(old)==1536,"incomplete endpoint")
    for qid,p in old.items():
        check(all(p[k]==new[qid][k] for k in ("first_id","pred","logits","field","question_id","target",
                  "option_order","prompt_sha256","kq","kr","kextra","support_view_ids","length","group_id",
                  "view_id","object_id")),f"K1 replay failed {qid}")
    return len(old)


def contrasts(z):
    x = dict(zip(ARMS,np.moveaxis(z,-1,0),strict=True))
    out = {name:(x[l],x[r]) for name,(l,r) in PAIRS.items()}
    a,b,c,d,e,f,g,h = (x[k] for k in ARMS)
    out.update(interaction=(b-a,d-c),inner_mean=((a+c)/2,(b+d)/2),
               suffix_mean=((a+b)/2,(c+d)/2),half_interaction=(e-c,d-f),
               early_mean=((c+f)/2,(e+d)/2),late_mean=((c+e)/2,(f+d)/2),
               suffix_core_minus_short=(h-g,c-a))
    return out


def estimates(x,reps,metrics,info,items=None):
    samples = contrasts(reps)
    changes = contrasts(items) if items is not None else {}
    for name,(before,after) in contrasts(x).items():
        lo,hi = np.percentile(samples[name][1]-samples[name][0],[2.5,97.5],axis=0)
        z = changes[name][1]-changes[name][0] if changes else None
        for j,m in enumerate(metrics):
            yield dict(**info,effect=name,metric=m,before=before[j],after=after[j],delta=after[j]-before[j],
                       lo=lo[j],hi=hi[j],reps=len(reps),up=None if z is None else int((z[:,j]>0).sum()),
                       down=None if z is None else int((z[:,j]<0).sum()))


def effects(rows,by,draws,seed,info):
    data = [[k1.metrics(r,by[m]) for m in ARMS] for r in rows]
    def stats(x,keys,subset,ii,pairs=0,unique=None):
        labels = [rows[i]["category"] for i in ii]
        meta = dict(**info,subset=subset,n=unique or len(ii),pairs=pairs,products=len(set(labels)))
        b = k1.bootstrap(x.reshape(len(x),-1),labels,draws,seed)
        check(b is not None,"not enough products")
        yield from estimates(x.mean(0),b.reshape(draws,len(keys),-1),keys,meta,None if pairs else x)

    for subset in ("visible","normal","invisible"):
        ii = [i for i,r in enumerate(rows) if r["visibility"]==subset]
        keys = ["vis_alarm","vis_score","loc_hit","type_hit","singles"]
        if subset=="visible":
            keys += ["loc_concrete","loc_strict","loc_fractional","loc_margin","loc_truth_vs_none",
                     "type_strict","type_margin","joint_concrete"]
        else:
            keys += ["loc_alarm","type_alarm"]
        x = np.array([[[m[k] for m in data[i]] for k in keys] for i in ii],float)
        yield from stats(x,keys,subset,ii)
    scores = np.array([[v["vis_score"] for v in obs] for obs in data])
    for negative in ("normal","invisible","both"):
        ii = [i for i,r in enumerate(rows) if negative=="both" or r["visibility"] in ("visible",negative)]
        labels = [rows[i]["category"] for i in ii]
        pos = [rows[i]["visibility"]=="visible" for i in ii]
        mean,b = k1.auc_replicates(scores[ii],pos,labels,draws,seed)
        meta = dict(**info,subset="visible_vs_"+negative,n=len(ii),pairs=sum(pos)*(len(ii)-sum(pos)),
                    products=len(set(labels)))
        yield from estimates(mean[None,:],b[:,None,:],["AUROC"],meta)
        pairs = k2.matched(rows,negative)
        if len({rows[i]["category"] for i,j in pairs})>=2:
            i,j = np.asarray(pairs).T
            d = scores[i]-scores[j]
            x = np.stack([(d>0)+.5*(d==0),d],axis=1)
            yield from stats(x,["pair_auc","score_gap"],"matched_"+negative,i,len(pairs),len(set(i)|set(j)))


def endpoints(rows,by,info):
    mapped = dict(native64=by["tail4_16"],dense=by["core4"],native16=by["zero_16"],both=by["core1"])
    for r in k1.endpoints(rows,mapped,info):
        suffix = r.pop("mode")=="dense"
        r.pop("native")
        r["first_changed_on_short_tie"] = r.pop("first_changed_on_native_tie")
        yield dict(**r,short="tail4_16" if suffix else "zero_16",padded="core4" if suffix else "core1")


def summarize(panels,arms,draws,seed):
    tables = dict(effects=[],endpoints=[],paths=[])
    for w in k1.WEIGHTS:
        for route in k1.ROUTES:
            by = {m:arms[w,route,m] for m in ARMS}
            for panel,rows in {**panels,"pooled":sum(panels.values(),[])}.items():
                info = dict(train=w,route=route,panel=panel)
                tables["effects"].extend(effects(rows,by,draws,seed,info))
                tables["endpoints"].extend(endpoints(rows,by,info))
                if panel!="pooled":
                    continue
                for r in rows:
                    if r["visibility"]!="visible":
                        continue
                    obs = {m:k1.metrics(r,by[m]) for m in MODES}
                    for key in ("loc_hit","loc_strict","singles","loc_margin","vis_alarm"):
                        tables["paths"].append(dict(**info,view=r["view_id"],product=r["category"],metric=key,
                                               **{m:obs[m][key] for m in MODES}))
    return tables


def jobs(dirs):
    from . import key_depth as kd
    spec = read(PLAN)
    planned = {j["label"]:dict(spec["common"],**j) for j in spec["jobs"]}
    expected = {f"K4-{w}-{r}":(w,r) for w in k1.WEIGHTS for r in k1.ROUTES}
    check(len(dirs)==4 and set(planned)==set(expected) and kd.VERSION=="depth-v1"
          and tuple(kd.ARMS)==MODES,"K4 plan")
    check(digest(HISTORY/"summary.json")==HISTORY_SHA,"K2 receipt")
    history_ids = {r["label"]:r["run_id"] for r in read(HISTORY/"summary.json")["runs"]}
    todo,sources = [],{}
    for d in dirs:
        label = k2.passed(ROOT,d)
        check(label in expected,"only unique formal K4 jobs")
        w,base = expected.pop(label)
        c = k1.protocol(ROOT,d,w,64,base)
        kd.validate(c)
        _,ledger,ev = receipt(d,"eval")
        j = planned[label]
        anchors = {history_ids[f"K1-{w}-{base}-{i}"] for i in (0,1)}
        anchors.add(history_ids[f"K2-{w}-{base}-16"])
        check(anchors<=set(c["parents"]) and c["adapter"]=="k4_"+w,"parent lineage")
        check(all(c[k]==v for k,v in j.items() if k!="parents")
              and set(c["parents"])==set(j["parents"])|{Path(c["init"]).parent.name}
              and c["key_depth"]==base and set(c["routes"])=={base+"__"+m for m in MODES}
              and len(c["routes"])==6 and not any(c.get(k) for k in ("key_access","key_share","mass_base",
              "prefix_distance","spatial","swap","pool","tile_factor","scan_order","coordinate_edit",
              "reference_factor","map_factor","vision_position","context_transfer","binding_signal")),
              "K4 configuration")
        source = Path(c["source_dir"])
        index = read(source/"sha256.json")
        for key in ("lt/host.py","lt/learn.py","lt/worker.py","lt/key_depth.py","configs/k4.json"):
            check(index[key]==digest(source/key),"operator hash")
            stable(sources,key,index[key],"mixed implementation")
        check(sources["lt/key_depth.py"]==digest(Path(kd.__file__)) and sources["configs/k4.json"]==digest(PLAN),
              "K4 source drift")
        check(ledger["depth.jsonl"]["sha256"]==digest(d/"depth.jsonl"),"depth log hash")
        todo.append((d,c,w,base,ev))
    return todo,sources


def collect(dirs):
    from .depth_trace import verify
    todo,sources = jobs(dirs)
    panels,arms,locks,meta = history()
    rows = sum(panels.values(),[])
    tok = Tokenizer.from_file(str(k1.fo.TOKENIZER))
    records,replay = [],[]
    for d,c,w,base,ev in todo:
        trace = verify(d)
        check(trace["run"]==d.name and trace["label"]==c["label"] and trace["groups"]==384
              and trace["calls"]==384*6*28 and trace["replay"]==384*4*3
              and trace["source"]==sources["lt/key_depth.py"]
              and trace["depth_sha256"]==digest(d/"depth.jsonl"),"trace identity")
        block = defaultdict(dict)
        run = k1.fo.collect(d,panels,1,tok,defaultdict(dict),block,meta["files"])
        stable(locks["model"],w,{k:v for k,v in run["protocol"].items() if k!="k"},"K1 checkpoint or protocol")
        records.append(dict(**ev,trace=trace,record=run))
        with gzip.open(d/"layouts.jsonl.gz") as stream:
            for r in rows:
                for route in c["routes"]:
                    t = k1.rs.parse(next(stream))
                    mode = route.split("__")[1]
                    check(t["route"]==route,"layout order")
                    layout(r,t,base,mode,locks)
            check(not stream.read(),"extra layout")
        for mode in MODES:
            preds = block[c["adapter"]+"/"+base+"__"+mode]
            arms[w,base,mode] = preds
            if mode in REPLAY:
                parent = REPLAY[mode]
                n = exact(arms[w,base,parent],preds)
                replay.append(dict(train=w,route=base,k4=mode,k1=parent,questions=n))
    check(len(replay)==12,"missing K1 endpoints")
    meta.update(history=HISTORY_SHA,operators=sources,k4=records,replay=replay,protocols=PAIRS)
    return panels,arms,meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,nargs=4,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--seed",type=int,default=20261228)
    a = p.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<=set(range(24,28))
          and a.bootstrap>0 and a.seed>=0 and a.out.resolve().parent==ROOT/"scores"
          and not a.out.exists() and a.out.name.startswith("key-depth-audit-"),"CPU or output scope")
    panels,arms,meta = collect(a.runs)
    tables = summarize(panels,arms,a.bootstrap,a.seed)
    source = {name:digest(k1.EXP/"lt"/(name+".py")) for name in
              ("key_depth_audit","depth_trace","key_access_audit","key_gain_audit","field_order","score_compare")}
    k1.save(a.out,tables,dict(**meta,command=sys.argv,seed=a.seed,bootstrap=a.bootstrap,
            cluster="category",source=source,groups=384,arms=list(ARMS),k=64,ref_k=16))
    print(a.out,digest(a.out/"summary.json"),flush=True)


if __name__=="__main__":
    main()
