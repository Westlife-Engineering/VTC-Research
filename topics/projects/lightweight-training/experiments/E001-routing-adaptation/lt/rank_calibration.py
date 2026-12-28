"""Q1/Q3/Q3b. Visibility ranking and operating points on paired workpieces and products."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import control_score as cs, field_order as fo
from .alarm_decision import cuts
from .score_compare import auc_replicates
from .score_io import check, unique_keys
from .swap_brief import EXP, receipt

DEVS = ("dev1","dev2")
PANELS = tuple(d+s for d in DEVS for s in ("","_rev","_pair","_pair_rev"))+("cal","cal_rev")
PLANS = {"q1":"77aeac30bd067d65f478c08b06dfb1155bb4983b95ed0c8660b8cc888c2c7e6d",
         "q3":"7a48a2a7cd2eb9f2855980e34847e662ea601bdd003583514f9d5b87a91da444",
         "q3-cross":"3578429230aa0c8e470610da0df1c54a61e8ace87666cdd1b1adaedf9bd773d4",
         "q3-low":"f5555b0f36ddabc42e321fe4e5c53c3ea747507b261d0adb5dd7c6c3c0065649"}
SPECS = {"Q1":["q1"],"Q3":["q3","q3-cross"],"Q3b":["q3","q3-low"]}
MODES = ("original","reverse","mean","yes_A","yes_B")


def jobs(phase):
    out = {}
    for stem in SPECS[phase]:
        p = EXP/"configs"/(stem+".json")
        check(cs.digest(p)==PLANS[stem],"plan")
        plan = cs.read(p)
        for j in plan["jobs"]:
            if phase=="Q3b" and stem=="q3" and j["label"] not in {f"Q3-{m}-wide" for m in ("wide","div","full")}:
                continue
            out[j["label"]] = dict(plan["common"],**j)
    return out


def cells(job):
    train = job["label"].split("-")[2 if job["label"].startswith("Q1-") else 1]
    return {f"{train}.{256 if route=='full' else job['k']}.{route}":job["adapter"]+"/"+route
            for route in job["routes"]}


def comparisons(phase):
    # Expressions are a-b or (a-b)-(c-d).
    out = {}
    if phase in ("Q1","Q3b"):
        for m in (("map","c1w") if phase=="Q1" else ("wide","div")):
            a,b,c,d = [f"{m}.{k}.{r}" for r in ("wide","div") for k in (16,64)]
            out[m+"_wide16-64"] = a,b
            out[m+"_div16-64"] = c,d
            out[m+"_interaction"] = a,b,c,d
            out[m+"_wide-div16"] = a,c
            out[m+"_wide-div64"] = b,d
        if phase=="Q3b":
            out["full_wide16-64"] = "full.16.wide","full.64.wide"
            out["wide16_wide16-64"] = "wide16.16.wide","wide16.64.wide"
            out["training_budget"] = (*out["wide16_wide16-64"],*out["wide_wide16-64"])
    else:
        for m in ("full","global","div","stratified"):
            for r in (("wide",) if m=="stratified" else ("wide","global","full")):
                suffix = (".256." if r=="full" else ".64.")+r
                out[f"wide-{m}_at_{r}"] = "wide"+suffix,m+suffix
            if m in ("global","full"):
                out[f"wide-{m}_diagonal"] = "wide.64.wide",out[f"wide-{m}_at_{m}"][1]
                out[f"wide-{m}_interaction"] = (*out[f"wide-{m}_at_wide"],*out[f"wide-{m}_at_{m}"])
    return out


def registrations(root,phase):
    wanted = {f"S{i}-{phase}":p for i,p in enumerate(DEVS,1)}
    out,proof = {},{}
    for f in (EXP/"results/runs").glob("*.json"):
        card = cs.read(f)
        if card.get("label") in wanted and card["status"]=="passed":
            panel = wanted[card["label"]]
            check(panel not in out,"duplicate successful score")
            d = root/"runs"/f.stem
            c,ledger,ev = receipt(d,"score")
            check(c["args"][3]=="lt.control_score" and c["panels"]==[panel]
                  and c["manifests"]=={str(root/"manifests"/(n+".jsonl")):cs.LOCK[n] for n in PANELS}
                  and cs.digest(d/"score/summary.json")==ledger["score/summary.json"]["sha256"],"control receipt")
            s = cs.read(d/"score/summary.json")
            check(s["panel"]==dict(name=panel,groups=192,shot=1) and s["batches"]==[1]
                  and c["parents"]==[r["run_id"] for r in s["runs"]],"scoring scope")
            for n,h in s["outputs"].items():
                check(cs.digest(d/"score"/n)==h==ledger["score/"+n]["sha256"],"control output")
            out[panel] = d,s
            proof[panel] = dict(**ev,summary=cs.digest(d/"score/summary.json"),outputs=s["outputs"])
    check(out.keys()==set(DEVS),"need both passed control scores")
    return out,proof


def replay(d,dev,panels,preds):
    """Check the two registered control summaries against the same raw B1 outputs."""
    for table in ("errors","thresholds","auroc"):
        with (d/"score"/(table+".csv")).open() as stream:
            saved = csv.DictReader(stream)
            for arm in sorted(preds):
                for r in cs.score_arm(arm,dev,panels,preds[arm],0,0,False)[table]:
                    row = next(saved)
                    check(all(row[k]==("" if v is None else str(v)) for k,v in r.items()
                              if not k.endswith(("_lo","_hi")) and k not in ("lo","hi")),"control table mismatch")
            check(next(saved,None) is None,"extra control entries")


def collect(root,phase):
    from tokenizers import Tokenizer
    scores,proof = registrations(root,phase)
    files,meta,aliases = [],[],{}
    panels = cs.load_panels(root/"manifests",PANELS,1,files)
    check(cs.digest(fo.TOKENIZER)==cs.read(root/"provenance/model.json")["files"][str(fo.TOKENIZER)][0],
          "tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    pending,locks,preds = jobs(phase),defaultdict(dict),defaultdict(lambda:defaultdict(dict))
    by = {p:{r["run_id"]:r for r in s["runs"]} for p,(_,s) in scores.items()}
    check(all(len(by[p])==len(s["runs"])==len(pending) for p,(_,s) in scores.items()) and
          by["dev1"]==by["dev2"],"parent set differs")
    for runid,expected in by["dev1"].items():
        path = root/"runs"/runid
        c,_,ev = receipt(path,"eval")
        check(ev["label"] in pending,"unexpected evaluation")
        job = pending.pop(ev["label"])
        check(c["parents"]==job["parents"]+[Path(c["init"]).parent.name]
              and all(c[k]==v for k,v in job.items() if k!="parents")
              and list(c["manifests"])==sorted(str(root/"manifests"/(n+".jsonl")) for n in PANELS)
              and (c["side"],c["slots"],c["ref_k"],c["taps"],c["start"],c["stop"],c["stride"])==
                  (448,[0],[16],[16],0,None,1) and c.get("feature")==job.get("feature")
              and not any(c.get(k) for k in ("key_share","mass_base","key_access","key_depth","pool",
                  "bridge","spatial","control","route_k","pixel_mirror","resolution","reference_factor")),
              "protocol")
        names = cells(job)
        check(not aliases.keys()&names.keys() and set(aliases.values()).isdisjoint(names.values()),"duplicate cell")
        aliases.update(names)
        rec = cs.run_predictions(path,panels,1,set(names.values()),locks,preds,files)
        check(rec==expected,"control parent drift")
        for field,value in rec["protocol"].items():
            if field not in ("k","init_sha256","weights","feature"):
                cs.stable(locks["shared"],field,value,"protocol")
        cs.stable(locks["checkpoint"],next(iter(names)).split(".")[0],
                  (c["init"],c["init_sha256"],rec["protocol"]["weights"]),"training identity")
        with gzip.open(path/"layouts.jsonl.gz") as src:
            for n in sorted(PANELS):
                for r in panels[n]:
                    vid,q = r["view_id"],r["questions"]["vis"]
                    for route in c["routes"]:
                        key = c["adapter"]+"/"+route
                        t = json.loads(next(src),object_pairs_hook=unique_keys)
                        ref,query = t["slots"]
                        p = preds[key][n][q["question_id"]]
                        idx = query["idx"]
                        check(query["meta"]["name"]==route and len(idx)==(256 if route=="full" else c["k"])
                              and idx==sorted(set(idx)) and query["sources"]==[[i] for i in idx]
                              and len(bytes.fromhex(query["feature_sha256"]))==32 and t["route"]==route
                              and t["view_id"]==vid and t["id"]==p["layout_id"] and len(t["positions"])==1
                              and fo.positions(fo.tokens(tok,q["prompt"],1),t["slots"],16)==(t["positions"][0],p["length"])
                              and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"],"B1 request")
                        cs.stable(locks["support"],r["support_view_ids"][0],ref,"reference")
                        cs.stable(locks["raw"],(route,len(idx),vid),(idx,query["feature_sha256"]),"routing")
                        cs.stable(locks["repeat"],(key,vid,q["prompt"]),(p["first_id"],p["logits"]),"B1 repeat")
            check(not src.read(),"extra layout")
        meta.append(dict(receipt=ev,record=rec,cells=names))
    for dev,(d,s) in scores.items():
        check(sorted(preds)==[a["arm"] for a in s["arms"]] and all(a["lengths"]==locks["budget"][a["arm"]]
              and a["weights"]==locks["model"][a["arm"]]["weights"] for a in s["arms"]),"arm coverage")
        replay(d,dev,panels,preds)
    labels = sorted(aliases)
    return panels,labels,[preds[aliases[k]] for k in labels],dict(scores=proof,files=files,runs=meta,aliases=aliases)


def align(panels,preds):
    """One equal-weight record per physical workpiece; recover the same literal prompts on both images."""
    rows,values,chosen,menus = [],[],[],{}
    for n in (*DEVS,"cal"):
        a,b = panels[n],panels[n+"_rev"]
        check([r["view_id"] for r in a]==[r["view_id"] for r in b],"row order")
        for r in a+b:
            q = r["questions"]["vis"]
            cs.stable(menus,q["option_ids"]["A"],q["prompt"],"same literal order")
        aligned = [cs.aligned(a,b,p[n],p[n+"_rev"]) for p in preds]
        z = np.array([[[r[k+"_margin"] for r in seq] for seq in aligned] for k in cs.ORDERS[:2]]).transpose(2,1,0)
        y = np.array([[[r[k] for r in seq] for seq in aligned] for k in cs.ORDERS[:2]]).transpose(2,1,0)
        forward = np.array([r["questions"]["vis"]["option_ids"]["A"]=="Yes" for r in a])
        z_ab = np.where(forward[:,None,None],z,z[:,:,::-1])
        y_ab = np.where(forward[:,None,None],y,y[:,:,::-1])
        values.append(np.concatenate((z,z.mean(2,keepdims=True),z_ab),axis=2))
        chosen.append(np.concatenate((y,np.full_like(y[:,:,:1],""),y_ab),axis=2))
        rows.extend(dict(r,panel=n) for r in a)
    check(len(rows)==864 and all(len({r[f] for r in rows})==864 for f in ("group_id","view_id","image_sha256"))
          and all(r["visibility"]=="normal" for r in rows[384:]),"calibration overlap")
    return rows,np.concatenate(values),np.concatenate(chosen)


def pairs(rows):
    grouped = defaultdict(lambda:[[],[]])
    for i,r in enumerate(rows):
        grouped[r["category"],r["camera"],r["support_view_ids"][0]][r["visibility"]!="visible"].append(i)
    return np.asarray([(i,j) for pos,neg in grouped.values() for i in pos for j in neg],int)


def sample(rows,draws,seed):
    products,idx,counts = np.unique([r["category"] for r in rows],return_inverse=True,return_counts=True)
    n = len(products)
    check(n==24 and len(rows)==864 and np.all(np.bincount(idx[384:])==20),"24 products x 20 normal")
    w = np.random.default_rng(seed).multinomial(n,np.full(n,1/n),draws)
    return np.vstack((np.ones((1,n),int),w))[:,idx]


def transform(labels,contrasts):
    coeff = np.zeros((len(contrasts),len(labels)))
    for i,terms in enumerate(contrasts.values()):
        check(len(terms)==len(set(terms)) in (2,4),"contrast terms")
        coeff[i,[labels.index(k) for k in terms]] = [1,-1] if len(terms)==2 else [1,-1,-1,1]
    return coeff


def thresholds(base,cw,pct):
    check(len(base)==480 and np.all(cw.sum(1)==480),"resampled calibration size")
    bound = np.stack([cuts(z,cw,pct)[0] for z in base.T],axis=1)
    check(np.array_equal(bound[0],np.sort(base,axis=0)[479-480*pct//100]),"threshold rule")
    return bound


def weighted(x,w):
    """The first row is the point estimate. Preserve each product multiplicity in every arm."""
    num = w@x if x.ndim==2 else np.einsum("di,dij->dj",w,x,dtype=float)
    with np.errstate(divide="ignore",invalid="ignore"):
        return num/w.sum(1,keepdims=True)


def analyze(rows,z,y,labels,contrasts,draws,seed):
    coeff = transform(labels,contrasts)
    w = sample(rows,draws,seed)
    state = np.array([r["visibility"] for r in rows])
    category = np.array([r["category"] for r in rows])
    levels,delta,bounds = [],[],[]

    def emit(subset,metric,idx,vals,raw=None,*,pairs=None,target="",uncertainty="product"):
        unique = Counter(pairs.ravel()) if pairs is not None else None
        valid = np.isfinite(vals).all(1)
        check(valid[0] and valid.sum()>1,"invalid replicate population")
        head = dict(panel=panel,mode=mode,subset=subset,metric=metric,target=target,uncertainty=uncertainty,
                    n=len(idx),products=len(set(category[idx])),groups=len(unique) if unique else len(idx),
                    reuse=max(unique.values()) if unique else 1,reps=int(valid.sum()-1))
        combined = np.column_stack((vals[valid],vals[valid]@coeff.T))
        low,high = np.percentile(combined[1:],[2.5,97.5],axis=0)
        changes = raw.astype(float)@coeff.T if raw is not None else None
        for j,label in enumerate([*labels,*contrasts]):
            record = dict(**head,name=label,value=combined[0,j],lo=low[j],hi=high[j])
            if j<len(labels):
                levels.append(record)
            else:
                d = changes[:,j-len(labels)] if changes is not None else None
                delta.append(dict(**record,up=None if d is None else int(sum(d>0)),
                                  down=None if d is None else int(sum(d<0))))

    for h,mode in enumerate(MODES):
        values,decisions = z[:,:,h],y[:,:,h]
        base = values[384:]
        thresholds_by = {}
        for pct in (5,10):
            t = thresholds_by[pct] = thresholds(base,w[:,384:],pct)
            for j,label in enumerate(labels):
                v,b = base[:,j],t[0,j]
                lo,hi = np.percentile(t[1:,j],[2.5,97.5])
                bounds.append(dict(name=label,mode=mode,pct=pct,k=480*(100-pct)//100,threshold=b,lo=lo,hi=hi,
                                   above=int(sum(v>b)),ties=int(sum(v==b)),n=480))
        for panel in (*DEVS,"pooled"):
            sel = np.array([i for i,r in enumerate(rows[:384]) if panel in (r["panel"],"pooled")])
            pp = sel[pairs([rows[i] for i in sel])]
            check(len(pp)==dict(dev1=69,dev2=73,pooled=296)[panel],"camera-matched pair count")
            for subset in ("visible","normal","invisible"):
                i = sel[state[sel]==subset]
                x = values[i]
                measures = dict(margin=x,strict_positive=x>0)
                if mode!="mean":
                    measures["actual_yes"] = decisions[i]=="Yes"
                else:
                    a,b = y[i,:,0],y[i,:,1]
                    measures.update(both_yes=(a=="Yes")&(b=="Yes"),flip=a!=b)
                for name,obs in measures.items():
                    emit(subset,name,i,weighted(obs,w[:,i]),obs)
                for pct,t in thresholds_by.items():
                    hit = x>t[0]
                    emit(subset,"alarm",i,weighted(hit,w[:,i]),hit,target=pct,uncertainty="fixed")
                    refit = weighted(x[None,:,:]>t[:,None,:],w[:,i])
                    emit(subset,"alarm",i,refit,hit,target=pct,uncertainty="refit")
            for neg in ("normal","invisible","both"):
                i = sel if neg=="both" else sel[np.isin(state[sel],["visible",neg])]
                point,bs = auc_replicates(values[i],state[i]=="visible",category[i],draws,seed)
                emit(neg,"auc",i,np.vstack((point,bs)))
                pair = pp if neg=="both" else pp[state[pp[:,1]]==neg]
                a,b = pair.T
                diff = values[a]-values[b]
                measures = dict(pair_auc=(diff>0)+.5*(diff==0),gap=diff,tie=diff==0)
                if mode=="mean":
                    measures["four_ok"] = ((y[a,:,:2]=="Yes")&(y[b,:,:2]=="No")).all(2)
                    measures["win_both"] = (z[a,:,3:]>z[b,:,3:]).all(2)
                else:
                    measures["both_ok"] = (decisions[a]=="Yes")&(decisions[b]=="No")
                for metric,obs in measures.items():
                    emit(neg,metric,a,weighted(obs,w[:,a]),obs,pairs=pair)
                if mode=="mean":
                    for pct,t in thresholds_by.items():
                        ok = (values[a,None,:]>t)&(values[b,None,:]<=t)
                        hit = ok[:,0]
                        emit(neg,"pair_calibrated",a,weighted(hit,w[:,a]),hit,pairs=pair,
                             target=pct,uncertainty="fixed")
                        emit(neg,"pair_calibrated",a,weighted(ok.transpose(1,0,2),w[:,a]),hit,pairs=pair,
                             target=pct,uncertainty="refit")
    return dict(levels=levels,effects=delta,thresholds=bounds)


def main():
    from .pixel_audit import save
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase",choices=SPECS,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(os.sched_getaffinity(0))<=4,"CPU only")
    check(not a.out.exists() and a.out.resolve().parent==root/"scores" and a.bootstrap>0 and a.seed>=0,"output")
    panels,labels,pred,meta = collect(root,a.phase)
    contrasts = comparisons(a.phase)
    tables = analyze(*align(panels,pred),labels,contrasts,a.bootstrap,a.seed)
    meta.update(phase=a.phase,plans={n:PLANS[n] for n in SPECS[a.phase]},comparisons=contrasts,
                code=cs.digest(Path(__file__)),args=sys.argv,seed=a.seed,bootstrap=a.bootstrap,
                dependencies={n:cs.digest(EXP/"lt"/(n+".py")) for n in
                    ("control_score","score","score_compare","score_io","field_order","alarm_decision",
                     "pixel_audit","swap_brief")})
    save(a.out,tables,meta)
    print(a.out,cs.digest(a.out/"summary.json"))


if __name__=="__main__":
    main()
