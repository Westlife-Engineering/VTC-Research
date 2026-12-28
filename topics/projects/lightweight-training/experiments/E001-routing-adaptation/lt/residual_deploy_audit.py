"""Z11 registered response audit. Replay training folds and old GPU endpoints first."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import gzip
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from tokenizers import Tokenizer

from . import context_template_audit as z7, context_residual as fit
from .control_score import digest,read,stable
from .score_io import check,FIELDS,NONE
from .swap_brief import EXP,receipt

z6=z7.z6
ROOT=fit.ROOT
SOURCE="70cc472e92fb00bc9cde84e0bf2b1594931fb5dc412c93c29301fcbaa04cd961"
STATE="f55bf7cd09af477080bcddb0c8b86f819aecac0753793c836486532925b5dfeb"
OPERATOR="f9c19167b70ca58e8474ae0c4f8fde2e5c77873f35047a3d7da90edda70ea646"
PLAN="fd219165d6feb800f791d0b8c6c40ea379a48471cf6aae6359ead6a1e53f720b"
VERSION="residual-deploy-v1"
HISTORY=ROOT/"scores/context-template-audit-20261228T052455Z-gpu41-5d55eb05-600e-4c39-b523-b6c03b274c22"
ANCHOR="3893761a761d07feb942bc34fe2dea5eb8ebdba210970cf921088bda82635fec"
GROUPS=(("tile","legacy","spatial"),("template","scalar","ridge"),
        ("pure","pure_angle","pure_misplace"),("fixed","center","scalar_angle"))
MODES=sum(GROUPS,())
END={"tile":"identity","legacy":"aligned","spatial":"spatial"}
ADS=("m512","e1_map")
SPEC=EXP/"configs/z11.json"


def split(f,p,i):
    test=list(range(i*5,i*5+5))
    tr=[k for k in range(120) if k not in test]
    check(f["index"]==i and f["kind"]=="product" and f["product"]==p and f["test"]==test
          and f["train"]==tr and f["file"]==f"product-{i:02}.pt","product exclusion")
    return tr


def compare(a,b):
    """Check every coefficient, input center, projection and fitted direction."""
    if isinstance(a,dict):
        check(isinstance(b,dict) and set(a)==set(b),"state keys")
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        check(isinstance(b,list) and len(a)==len(b),"layer count")
        for u,v in zip(a,b):
            compare(u,v)
    elif isinstance(a,torch.Tensor):
        check(a.dtype==b.dtype==torch.float32 and torch.equal(a,b) and torch.isfinite(b).all(),
              "changed fitted state")
    else:
        check(a==b,"model version")


def training(c):
    folder=Path(c["residual_dir"])
    check(digest(folder/"summary.json")==c["residual_summary"]==STATE
          and digest(Path(fit.__file__))==SOURCE and digest(SPEC)==PLAN and
          digest(EXP/"lt/residual_deploy.py")==OPERATOR and c["context_residual"]==VERSION,"Z11 sources")
    info=read(folder/"summary.json")
    check(info["run"]==fit.RUN and info["source_summary"]==c["template_summary_sha256"]==fit.SOURCE
          and info["plan"]==fit.PLAN==digest(folder/"plan.md") and info["seed"]==20261228
          and info["source"]["context_residual"]==SOURCE and info["version"]==fit.VERSION
          and len(info["split"])==49 and all(digest(folder/name)==h for name,h in info["outputs"].items()),
          "training evidence")
    tags,tile,d,templates=fit.replay()
    s=read(fit.Z7/"summary.json")
    check([list(t) for t in tags]==info["tags"] and Path(c["template_file"])==fit.Z7/"x.pt" and
          c["template_sha256"]==s["outputs"]["x.pt"],"training image identities")
    xs,ds=fit.parts(fit.normalized(tile)),fit.parts(d)
    project=fit.projection(3584)
    bank,report={},[]
    for i,p in enumerate(sorted(templates)):
        f=info["split"][i]
        tr=split(f,p,i)
        check([tags[j][0] for j in f["test"]]==[p]*5 and all(tags[j][0]!=p for j in tr),"held-out product")
        path=folder/f["file"]
        check(path.is_file() and not path.is_symlink() and digest(path)==f["sha256"],"state digest")
        state=torch.load(path,map_location="cpu",weights_only=True)
        refit=fit.fit(xs,ds,tr,project)
        compare(refit,state)
        err=(state["base"][0]-templates[p]).abs().max().item()
        check(err==f["max_error"] and err<1e-6 and fit.field.signature(templates[p])==s["tensors"][p],
              "old versus new template")
        bank[p]=state,f["sha256"]
        report.append(dict(product=p,n=len(tr),file=path.name,sha256=f["sha256"],exact=True,max_error=err))
    return bank,templates,s,report


def history(s):
    check(digest(HISTORY/"summary.json")==ANCHOR,"Z7 score receipt")
    h=read(HISTORY/"summary.json")
    check(not h["preflight"] and h["script"]==digest(Path(z7.__file__)) and h["z6_code"]==digest(Path(z6.__file__))
          and h["operator"]==z7.OPERATOR==digest(EXP/"lt/context_template.py")
          and h["plan"]==z7.PLAN==digest(z7.SPEC) and h["template_summary"]==fit.SOURCE
          and h["template"]==s["outputs"]["x.pt"] and h["training"]==s["run"]
          and all(digest(HISTORY/k)==v for k,v in h["outputs"].items()),"Z7 lineage")
    rows,pred,data,prior=z6.collect([],history_only=True)
    check(prior==h["history"],"Z2 or Z3 changed")
    paths=[ROOT/"runs"/v["run"] for v in h["runs"]]
    meta=dict(runs=[],files=prior["files"].copy(),exact_questions={})
    z7.collect(paths,rows,pred,data,meta,s,read(z7.SPEC))
    check(all(meta[k]==h[k] for k in meta),"Z7 replay")
    # The Z7 helper strips the adapted tensor digest. Retain it for endpoint comparisons here.
    for path in paths:
        c=read(path/"config.json")
        ad=c["adapter"][3:]
        with gzip.open(path/"layouts.jsonl.gz") as f:
            for line in f:
                z=z6.z3.rs.parse(line)
                mode=z["route"].removeprefix("template_")
                if mode in END.values():
                    q=z["slots"][-1]
                    q["meta"].pop("context_template")
                    data["edited"][ad,z["view_id"],mode]=q
    check(len(data["edited"])==384*2*3,"Z7 endpoint coverage")
    meta.update(history=prior,sha256=ANCHOR,directory=str(HISTORY))
    return rows,pred,data,meta


def jobs(plan,h):
    old={r["label"]:r["run"] for r in h["runs"]}
    table={j["label"]:{**plan["common"],**j} for j in plan["jobs"]}
    check(len(plan["jobs"])==len(table)==8,"Z11 plan coverage")
    for ad in ADS:
        for i,group in enumerate(GROUPS):
            c=table[f"Z11-{ad}-{i}"]
            check(c["routes"]==["z11_"+m for m in group] and c["adapter"]=="z11_"+ad
                  and c.get("feature")==("map" if ad=="e1_map" else None) and c["arch"]=="m512"
                  and c["k"]==64 and c["panels"]==["dev1","dev2"] and c["micro_eval"]==4
                  and c["action"]=="eval" and c["deterministic"] and c["require_cache"]
                  and fit.RUN in c["parents"] and old[f"Z7-{ad}-{i}"] in c["parents"],"wrong Z11 job")
    return table


def verify_run(path,c,proposal,ev,ledger,traces,base):
    src=Path(c["source_dir"])
    check(c["label"]==ev["label"]==proposal["label"] and all(c[k]==v for k,v in proposal.items()
          if k!="parents") and c["parents"]==proposal["parents"]+[Path(c["init"]).parent.name]
          and digest(src/"sha256.json")==c["source_hash"],"Z11 config")
    ignore={"label","adapter","routes","parents","context_template","context_residual","residual_dir",
            "residual_summary","commit","source_dir","source_hash","timeout_seconds","soft_limit"}
    clean=lambda v:{k:x for k,x in v.items() if k not in ignore}
    check(clean(c)==clean(base) and c["fields"]==list(FIELDS) and c["slots"]==[0] and c["ref_k"]==[16]
          and c["taps"]==[16] and c["side"]==448 and c["start"]==0 and c["stop"] is None and c["stride"]==1
          and c["seed"]==42 and "context_template" not in c,"changed deployment")
    snap=read(src/"sha256.json")
    for f,h in {"configs/z11.json":PLAN,"lt/residual_deploy.py":OPERATOR,"lt/context_residual.py":SOURCE,
                "lt/context_template.py":z7.OPERATOR,"lt/tile_views.py":z6.z2.OPERATOR}.items():
        check(digest(src/f)==snap[f]==h,"Z11 source "+f)
    for name in ("host","worker","learn","routes","routes_map","evidence"):
        key="lt/"+name+".py"
        check(digest(src/key)==snap[key],"source drift "+name)
    result=read(path/"result.json")
    check(result["complete"] and result["processed"]==384 and result["cache_hits"]==768
          and result["tile_calls"]==result["cache_writes"]==0 and read(path/"preprocess.json")==traces
          and digest(path/"preprocess.json")==ledger["preprocess.json"]["sha256"],"cache trace")


def verify_layout(data,row,ad,mode,z,sha,template):
    vid=row["view_id"]
    ref,q=z["slots"]
    z6.z2.geometry(q,ad,"wide")
    e=q["meta"].pop("context_residual")
    obs=np.asarray([e["cos"],e["norm_ratio"]])
    check(set(e)=={"mode","state_sha256","cos","norm_ratio","raw_sha256","template_sha256"}
          and e["mode"]==mode and sha==e["state_sha256"] and template==e["template_sha256"]
          and e["raw_sha256"]==data["raw"][vid,"TW"] and obs.shape==(2,64) and np.isfinite(obs).all()
          and abs(obs[0]).max()<=1.00001 and abs(obs[1]-1).max()<.005,"branch, model, or dose")
    check(ref==data["ref"][vid] and (q["idx"],z["positions"])==data["layout"][vid,False]
          and {k:v for k,v in q.items() if k not in ("feature_sha256","adapted_sha256")}==data["base"][vid,ad],
          "TW layout or map changed")
    h=q["feature_sha256"]
    check(len(bytes.fromhex(h))==32 and (mode=="tile" or h!=e["raw_sha256"]),"no active edit")
    stable(data["new"],(vid,mode),h,"feature differs across adapters")
    stable(data["logged"],(vid,mode),e,"logged operation differs across adapters")
    if mode in END:
        check(q==data["edited"][ad,vid,END[mode]],"Z7 feature endpoint")
    if ad=="e1_map":
        stable(data["adapted"],(vid,h),q["adapted_sha256"],"adapted feature mismatch")


def replay_questions(a,b):
    check(set(a)==set(b),"missing Z7 questions")
    for q in a:
        for f in ("first_id","pred","logits","option_order","target","prompt_sha256","length"):
            check(a[q][f]==b[q][f],"historical answer changed: "+f)
    return len(a)


def collect(paths,table,rows,bank,s,pred,data,h):
    tok=Tokenizer.from_file(str(z6.fo.TOKENIZER))
    fake=SimpleNamespace(side=448,n=256,taps=(16,))
    base=z6.z2.tv.TileHost(fake,"TW")
    traces=[dict(version=z7.op.VERSION,excluded=r["category"],digest=s["tensors"][r["category"]],
                 base=base.trace(r),residual=VERSION,state=bank[r["category"]][1]) for r in rows]
    panels=dict(dev1=rows[:192],dev2=rows[192:])
    old={v["label"]:v["run"] for v in h["runs"]}
    meta=dict(runs=[],files=[],exact_questions={})
    output=defaultdict(dict)
    for path in paths:
        check(path==ROOT/"runs"/path.name and not path.is_symlink(),"unexpected path")
        card=read(EXP/"results/runs"/(path.name+".json"))
        check(card["status"]=="passed" and card["label"] in table and card["artifact_uri"]==str(path)
              and card["acceptance"]["complete"] and card["acceptance"]["rc"]==0,"unregistered run")
        c,ledger,ev=receipt(path,"eval")
        j=table.pop(card["label"])
        parent=ROOT/"runs"/old[j["label"].replace("Z11-","Z7-")]
        verify_run(path,c,j,ev,ledger,traces,read(parent/"config.json"))
        ad=c["adapter"][4:]
        dest=defaultdict(dict)
        record=z6.fo.collect(path,panels,1,tok,defaultdict(dict),dest,meta["files"])
        check(record["protocol"]==data["protocol"][ad] and record["batches"]==[4]
              and all(ledger[k]["sha256"]==v for k,v in record["hashes"].items()),"weights, batch or outputs")
        with gzip.open(path/"layouts.jsonl.gz") as f:
            for row in rows:
                p=row["category"]
                for name in c["routes"]:
                    z=z6.z3.rs.parse(next(f))
                    check((z["view_id"],z["route"])==(row["view_id"],name),"layout order")
                    verify_layout(data,row,ad,name[4:],z,bank[p][1],s["tensors"][p])
            check(not f.read(),"unexpected layout tail")
        for name in c["routes"]:
            mode=name[4:]
            check(mode in MODES and mode not in output[ad],"duplicate intervention")
            a=output[ad][mode]=dest[c["adapter"]+"/"+name]
            if mode in END:
                n=replay_questions(a,pred[ad][END[mode]])
                check(n==1536,"Z7 question count")
                meta["exact_questions"][ad+"/"+mode]=n
        meta["runs"].append(dict(receipt=ev,record=record,preprocess=ledger["preprocess.json"]["sha256"]))
    check(not table and all(set(output[ad])==set(MODES) for ad in ADS),"incomplete Z11")
    return output,meta


def angular(x,n,goal,field):
    cos=(goal*x).sum(1,keepdim=True)
    sin=z6.length(goal-cos*x)
    tangent=field-(field*x).sum(1,keepdim=True)*x
    return (n*(x*cos+z6.unit(tangent)*sin)).float().bfloat16()


def independent(tile,old,state,idx):
    """Reconstruct in canonical spatial order. Do not call any deployment operator."""
    yield "tile",tile[idx]
    q=tile[idx].double()
    u,n=z6.unit(q),z6.length(q)
    legacy=old.double()
    goal=z6.unit(u+legacy[idx])
    yield "legacy",(n*goal).float().bfloat16()
    yield "spatial",angular(u,n,goal,(legacy-legacy.mean(0))[idx])
    x=z6.unit(tile.float())
    base=state["base"][0]
    g=x.mean(0,keepdim=True)
    blocks=x.reshape(2,8,2,8,-1).mean((1,3)).reshape(4,-1)
    expand=lambda b:b.reshape(2,2,-1).repeat_interleave(8,0).repeat_interleave(8,1).reshape(256,-1)
    scalar,ridge=[],[]
    for val,w in zip((g,blocks-g,x-expand(blocks)),state["layers"],strict=True):
        r=val-w["x0"][0]
        scalar.append(w["alpha"]*r)
        ridge.append((r@w["left"])@w["right"])
    join=lambda a:a[0]+expand(a[1])+a[2]
    pure=join(ridge)
    scale=join(scalar)
    q=x[idx]
    mag=z6.length(tile[idx].float())
    signals=dict(template=base[idx],scalar=base[idx]+scale[idx],
                 ridge=base[idx]+join([a+b for a,b in zip(scalar,ridge)])[idx],
                 pure=base[idx]+pure[idx],pure_misplace=base[idx]+pure.reshape(
                     2,8,2,8,-1).roll((4,4),(1,3)).reshape_as(pure)[idx])
    for mode,v in signals.items():
        y=z6.unit(q+v)
        yield mode,(mag*y).bfloat16()
        if mode in ("scalar","pure"):
            # Match the angle of the corresponding edit using the template direction.
            yield mode+"_angle",angular(q,mag,z6.unit(q+base[idx]+(scale if mode=="scalar" else pure)[idx]),base[idx])
    direction=legacy+pure.double()
    yield "fixed",angular(u,n,goal,direction[idx])
    yield "center",angular(u,n,goal,(direction-direction.mean(0))[idx])


def diagnostic(rows,data,bank,templates,s,real):
    index={(r["role"],r["view_id"]):r for r in z6.certified_csv(
        z6.cache.AUDIT,z6.cache.SUMMARY,"cache.csv")}
    blocked={e["group"] for e in s["inputs"]}
    images={e["sha256"] for e in s["inputs"]}
    matched=dict(spatial="legacy",fixed="legacy",center="legacy",scalar_angle="scalar",pure_angle="pure")
    for r in rows:
        vid,p=r["view_id"],r["category"]
        check(blocked.isdisjoint([r["group_id"],r["support_group_ids"][0]]) and
              images.isdisjoint([r["image_sha256"],r["support_sha256s"][0]]),"training-dev overlap")
        tile=z6.cache.features(r,"tile",index["query",vid])["z"]
        idx=torch.tensor(data["layout"][vid,False][0])
        u=z6.unit(tile[idx].double())
        mag=z6.length(tile[idx].double())
        entries={}
        angles={}
        for mode,z in independent(tile,templates[p],bank[p][0],idx):
            h=z6.z3.rs.signature(z)
            check(z.dtype==torch.bfloat16 and z.shape==tile[idx].shape and torch.isfinite(z).all()
                  and mode not in entries,"CPU replay")
            y=z.double()
            cos=(u*z6.unit(y)).sum(1).numpy()
            ratio=(z6.length(y)/mag).flatten().numpy()
            obs=np.array([cos,ratio])
            other=data["logged"][vid,mode] if real else None
            gpu=np.array([other["cos"],other["norm_ratio"]]) if real else None
            angles[mode]=(cos,None if gpu is None else gpu[0])
            cpu_vs_z7=h==data["raw"][vid,END[mode]] if mode in END else None
            entries[mode]=dict(view=vid,product=p,mode=mode,cpu_sha=h,cpu_vs_z7=cpu_vs_z7,
                cpu_norm_error=abs(ratio-1).max(),cpu_cos=cos.mean(),
                cpu_degrees=np.rad2deg(np.arccos(cos.clip(-1,1))).mean(),
                gpu_sha=data["new"][vid,mode] if real else None,
                cpu_equals_gpu=h==data["new"][vid,mode] if real else None,
                max_log_error=abs(obs-gpu).max() if real else None,
                gpu_norm_error=abs(gpu[1]-1).max() if real else None,
                gpu_degrees=np.rad2deg(np.arccos(gpu[0].clip(-1,1))).mean() if real else None)
        check(set(entries)==set(MODES),"incomplete CPU dose grid")
        for mode,row in entries.items():
            ref=matched.get(mode)
            row["angle_reference"]=ref
            for j,name in enumerate(("cpu","gpu")):
                row[name+"_angle_error"]=(abs(angles[mode][j]-angles[ref][j]).max()
                                           if ref and angles[mode][j] is not None else None)
            yield row


def diagnostics_table(doses,real):
    for mode in MODES:
        rows=[v for v in doses if v["mode"]==mode]
        check(len(rows)==384,"mode coverage")
        def maximum(k):
            return max(r[k] for r in rows) if rows[0][k] is not None else None
        yield dict(mode=mode,n=len(rows),cpu_degrees=np.mean([r["cpu_degrees"] for r in rows]),
                   cpu_max_norm_error=maximum("cpu_norm_error"),
                   cpu_vs_z7_exact=sum(r["cpu_vs_z7"] for r in rows) if mode in END else None,
                   gpu_degrees=np.mean([r["gpu_degrees"] for r in rows]) if real else None,
                   cpu_vs_gpu_exact=sum(r["cpu_equals_gpu"] for r in rows) if real else None,
                   gpu_max_norm_error=maximum("gpu_norm_error"),max_log_error=maximum("max_log_error"),
                   angle_reference=rows[0]["angle_reference"],max_cpu_cos_gap=maximum("cpu_angle_error"),
                   max_gpu_cos_gap=maximum("gpu_angle_error"))


COLUMNS=(*MODES,"whole_content","WW")
TERMS=(
    ("pure","template"),("pure","pure_angle"),("pure","pure_misplace"),
    ("scalar","template"),("ridge","scalar"),("fixed","legacy"),("center","spatial"),
    ("scalar","scalar_angle"),("template","legacy"),("legacy","tile"),("spatial","legacy"),
    ("center","fixed"),("pure","tile"),("pure","whole_content"),("whole_content","tile"))
MAIN=tuple(a+"_minus_"+b for a,b in TERMS[:7])+("center_interaction",)
CORE=("loc_hit","loc_strict","type_strict","joint_strict","singles")
POSITIVE=(*CORE,"type_hit","binding_hit","vis_alarm","type_alarm","loc_alarm","loc_blank",
          "loc_concrete","loc_fractional","type_fractional","loc_margin","type_margin",
          "loc_score","type_score","vis_score","loc_truth_vs_none","type_truth_vs_none")
NEGATIVE=("vis_alarm","loc_alarm","type_alarm","singles","vis_score","loc_score","type_score")


def contrasts(x):
    scores=dict(zip(COLUMNS,np.moveaxis(x,-1,0),strict=True))
    ans={a+"_minus_"+b:(scores[b],scores[a]) for a,b in TERMS}
    ans["center_interaction"]=(scores["fixed"]-scores["legacy"],scores["center"]-scores["spatial"])
    return ans


def measurements(row,answers):
    y=z6.metrics(row,answers)
    q=row["questions"]["loc"]
    raw=q["option_ids"].get(answers[q["question_id"]]["pred"])
    y.update(loc_blank=raw==NONE,loc_state="invalid" if raw is None else
             ("blank" if raw==NONE else ("true" if y["loc_hit"] else "other")))
    if row["visibility"]=="visible":
        y["joint_strict"]=y["type_strict"] and y["loc_strict"]
    return y


def estimates(x,products,keys,head,draws,seed):
    """Resample product clusters jointly for both checkpoints and all conditions."""
    point=x.mean(0)
    reps=z6.bootstrap(x.reshape(len(x),-1),products,draws,seed)
    check(reps is not None,"too few products")
    reps=reps.reshape(draws,*x.shape[1:])
    sample=contrasts(x)
    boot=contrasts(reps)
    for term,(a,b) in contrasts(point).items():
        d=boot[term][1]-boot[term][0]
        delta=sample[term][1]-sample[term][0]
        lo,hi=np.quantile(d,[.025,.975],axis=0)
        for i,m in enumerate(keys):
            for j,ad in enumerate(ADS):
                change=delta[:,i,j]
                yield dict(**head,adapter=ad,metric=m,term=term,before=a[i,j],after=b[i,j],
                           delta=b[i,j]-a[i,j],lo=lo[i,j],hi=hi[i,j],
                           up=int((change>0).sum()),down=int((change<0).sum()))
            lower,upper=np.quantile(d[:,i,1]-d[:,i,0],[.025,.975])
            change=delta[:,i,1]-delta[:,i,0]
            pair=b[i]-a[i]
            yield dict(**head,adapter="e1_map_minus_m512",metric=m,term=term,before=pair[0],after=pair[1],
                       delta=pair[1]-pair[0],lo=lower,hi=upper,
                       up=int((change>0).sum()),down=int((change<0).sum()))


def summarize(rows,answers,draws,seed):
    observations=[]
    for row in rows:
        observations.append({ad:{m:measurements(row,answers[ad][m]) for m in COLUMNS} for ad in ADS})
    tables=dict(primary=[],effects=[],levels=[],transitions=[],changes=[])
    for panel in ("pooled","dev1","dev2"):
        indices=[i for i in range(len(rows)) if panel=="pooled" or panel==("dev1" if i<len(rows)//2 else "dev2")]
        for subset in ("visible","normal","invisible","all"):
            ii=[i for i in indices if subset=="all" or rows[i]["visibility"]==subset]
            products=[rows[i]["category"] for i in ii]
            head=dict(panel=panel,group=subset,n=len(ii),products=len(set(products)))
            keys=POSITIVE if subset=="visible" else NEGATIVE
            x=np.array([[[[observations[i][ad][m][k] for m in COLUMNS] for ad in ADS] for k in keys]
                        for i in ii],dtype=np.float64)
            for j,key in enumerate(keys):
                for a,ad in enumerate(ADS):
                    tables["levels"].append(dict(**head,metric=key,adapter=ad,**dict(zip(COLUMNS,x[:,j,a].mean(0)))))
            for e in estimates(x,products,keys,head,draws,seed):
                tables["effects"].append(e)
                if panel=="pooled" and e["adapter"] in ADS and e["term"] in MAIN and (
                    (subset=="visible" and e["metric"] in CORE) or
                    (subset in ("normal","invisible") and e["metric"] in ("vis_alarm","loc_alarm","type_alarm"))):
                    tables["primary"].append(e)
            if subset!="visible" or panel!="pooled":
                continue
            for a,b in TERMS:
                for ad in ADS:
                    count=Counter()
                    for i in ii:
                        row=rows[i]
                        old,new=observations[i][ad][b],observations[i][ad][a]
                        count[old["loc_state"],new["loc_state"]]+=1
                        if (a,b) in TERMS[:7]:
                            qids=[row["questions"][field]["question_id"] for field in FIELDS[:3]]
                            tables["changes"].append(dict(adapter=ad,term=a+"_minus_"+b,view=row["view_id"],
                                product=row["category"],location_id=qids[-1],before=old["loc_state"],
                                after=new["loc_state"],**{k:int(new[k])-int(old[k]) for k in CORE}))
                    for (before,after),v in sorted(count.items()):
                        tables["transitions"].append(dict(adapter=ad,term=a+"_minus_"+b,before=before,after=after,n=v))
    return tables


def old_levels(table):
    """Same raw menus and endpoint answers must reproduce the registered Z7 means."""
    csv=z6.certified_csv(HISTORY,ANCHOR,"effects.csv")
    old={(r["adapter"],r["group"],r["metric"],r["term"]):r for r in csv}
    n=0
    for e in table:
        if e["panel"]!="pooled" or e["group"]=="all":
            continue
        for name,val in (*END.items(),("whole_content","whole_content"),("WW","WW")):
            k=e["adapter"],e["group"],e["metric"],val
            if k not in old:
                continue
            check(abs(float(old[k]["estimate"])-e[name])<1e-12 and int(old[k]["n"])==e["n"],
                  "Z7 endpoint score drift")
            n+=1
    check(n>=200,"insufficient Z7 overlap")
    return n


@torch.inference_mode()
def run(paths,out,draws,seed):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<=set(range(16,20))
          and torch.get_num_threads()<=2 and draws>0 and seed>=0 and out.parent.resolve()==ROOT/"scores"
          and out.name.startswith("residual-deploy-audit-") and not out.exists() and not out.is_symlink(),
          "CPU or output boundary")
    spec=read(SPEC)
    bank,templates,s,report=training(spec["common"])
    print("verified training states",len(report),flush=True)
    rows,old,data,h=history(s)
    table=jobs(spec,h)
    print("registered Z7 endpoints replayed",flush=True)
    if paths:
        answers,meta=collect(paths,table,rows,bank,s,old,data,h)
        print("verified Z11",len(meta["runs"]),flush=True)
    else:
        # Exercise the scorer without writing estimates for any unobserved response.
        answers={ad:{m:old[ad][END.get(m,"identity")] for m in MODES} for ad in ADS}
        meta=dict(files=[],runs=[],exact_questions={})
    for ad in ADS:
        for m in ("whole_content","WW"):
            answers[ad][m]=old[ad][m]
    stats=summarize(rows,answers,draws if paths else 32,seed)
    overlap=old_levels(stats["levels"])
    if not paths:
        check(all(e["delta"]==0 for e in stats["effects"] if e["term"]=="pure_minus_template"),
              "identical-response test")
    tables=stats if paths else {}
    dose=list(diagnostic(rows,data,bank,templates,s,bool(paths)))
    tables.update(dose=dose,diagnostics=list(diagnostics_table(dose,bool(paths))),states=report)
    sources=("residual_deploy_audit","residual_deploy","context_residual","context_template_audit","context_field",
             "context_template","context_audit","tile_factor_audit","tile_audit","coordinate_probe_replay",
             "key_access_audit","field_order","control_score","score","score_compare","score_io","reference_score",
             "swap_brief","pixel_audit")
    meta.update(preflight=not paths,plan=PLAN,operator=OPERATOR,package=STATE,history=h,seed=seed,
                bootstrap=draws if paths else 32,groups=384,panel=dict(groups=384,k=64,ref_k=16,shot=1),
                overlap=overlap,command=[sys.executable,"-B","-m","lt.residual_deploy_audit",*sys.argv[1:]],
                source={m:digest(EXP/"lt"/(m+".py")) for m in sources},
                arms=([dict(arm=ad+"/"+m,kq=64,kr=[16],greedy_conflicts=0) for ad in ADS for m in MODES]
                      if paths else []))
    z6.save(out,tables,meta)
    print(out,digest(out/"summary.json"),overlap,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight",action="store_true")
    group.add_argument("--runs",nargs=8,type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--seed",type=int,default=20261228)
    a=p.parse_args()
    run(a.runs,a.out,a.bootstrap,a.seed)


if __name__=="__main__":
    main()

