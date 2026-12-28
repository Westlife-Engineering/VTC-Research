"""Z2 CPU-only audit: B4 replay, aligned caches, representation and selection contrasts."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from . import field_order as fo, pixel_audit as px, reference_score as rs, tile_views as tv
from .control_score import digest, load_panels, read, stable
from .data import load_image
from .resolution import LOW, pool_groups
from .score import bootstrap, slices
from .score_io import check, FIELDS, NONE

EXP = Path(__file__).resolve().parents[1]
DEVS = ("dev1","dev2")
ROUTES = ("wide","pool")
PLANS = ("WW","WT","TW","TT")
WEIGHTS = ("m512","e1_map")
OPERATOR = "07484efb28bf9b846904e89c5bfbb291f9679b5f2248e5773286fa30dcf1c682"
OLD = {**{v:(k,"V0-"+k,DEVS,"wide") for k,v in px.V0.items()},
       "20261227T212737Z-gpu41-7d8bcd2e5e174828acdb0ca14c208d80":("m512","B1-m512",("dev1",),"pool"),
       "20261227T213154Z-gpu41-5943ca42cc6e445fa6a4bf53ca8383bc":("m512","D2-m512",("dev2",),"pool")}
TOL = 5e-6


def job(root,d,old):
    c=read(d/"config.json")
    reg=read(EXP/"results"/"runs"/(d.name+".json"))
    result=read(d/"result.json")
    check(d.resolve()==(root/"runs"/d.name).resolve() and reg["status"]=="passed" and
          reg["label"]==c["label"] and reg["config_hash"]==digest(d/"config.json") and
          reg["working_tree_hash"]==c["source_hash"] and
          reg["evidence"][0]["sha256"]==digest(d/"evidence.json"),"unregistered or changed run")
    if old:
        ad,label,names,route=OLD[d.name]
        plan="baseline"
        check(c["adapter"]==ad and route in c["routes"] and not c.get("tile_views"),"wrong reference arm")
        routes=(route,)
    else:
        ad="e1_map" if c.get("feature") else "m512"
        plan=c["tile_views"]
        label=f"Z2-{plan}-{ad}"
        names,routes=DEVS,ROUTES
        check(plan in PLANS and c["adapter"]==f"z2_{plan.lower()}_{ad}" and
              c["routes"]==list(routes) and result["tile_calls"]==0,"Z2 plan mismatch")
        src=Path(c["source_dir"])
        hashes=read(src/"sha256.json")
        for module in ("worker","learn","host","routes","routes_map","evidence","pixel_mirror",
                       "resolution","tile_views"):
            path=f"lt/{module}.py"
            check(digest(src/path)==hashes[path] and (module!="tile_views" or hashes[path]==OPERATOR),
                  "snapshot drift "+module)
    check(c["label"]==label and c["action"]=="eval" and c["fields"]==list(FIELDS)
          and c.get("micro_eval",4)==4 and c["deterministic"] and c["require_cache"]
          and c["slots"]==[0] and c["side"]==448 and c["taps"]==[16] and c["k"]==64
          and c["ref_k"]==[16] and c["arch"]=="m512" and not c.get("control")
          and c.get("feature")==("map" if ad=="e1_map" else None)
          and (c["start"],c["stop"],c["stride"])==(0,None,1) and c["panels"]==list(names)
          and c["manifests"]=={str(root/"manifests"/(p+".jsonl")):rs.LOCKS[p] for p in names}
          and c["model_revision"]==rs.MODEL and c["dataset_revision"]==rs.DATA and
          result["cache_hits"]==384*len(names) and result["cache_writes"]==0,"B4 protocol")
    return c,ad,plan,routes


def geometry(q,ad,route):
    meta=q["meta"]
    idx=q["idx"]
    check(len(idx)==64 and idx==sorted(set(idx)) and 0<=idx[0]<=idx[-1]<256 and
          (meta["name"],meta["k"],meta["hw"])==(route,64,[16,16]),"invalid query indices")
    if route=="pool":
        groups=pool_groups(448,64)
        check(meta["grid"]==[8,8] and q["sources"]==groups and idx==[x[0] for x in groups],
              "noncanonical pooling")
    else:
        check(q["sources"]==[[i] for i in idx],"noncanonical selection")
    if ad=="e1_map":
        vals=meta["selected_wide"]
        check(len(vals)==64 and np.isfinite(vals).all() and
              len(bytes.fromhex(q["adapted_sha256"]))==len(bytes.fromhex(q["extra_sha256"]))==32 and
              meta.get("aggregation")==("wide_mean" if route=="pool" else None),"map geometry")
    else:
        check("selected_wide" not in meta and "adapted_sha256" not in q and "extra_sha256" not in q,
              "unexpected auxiliary signal")


def collect(root,paths):
    check(digest(Path(tv.__file__))==OPERATOR and digest(fo.TOKENIZER)==rs.TOKENIZER,"source drift")
    files,runs=[],[]
    panels=load_panels(root/"manifests",DEVS,1,files)
    tok=Tokenizer.from_file(str(fo.TOKENIZER))
    values,locks={},defaultdict(dict)
    replay=defaultdict(dict)
    work=[(root/"runs"/k,True) for k in OLD]+[(d,False) for d in paths]
    for d,old in work:
        c,ad,plan,routes=job(root,d,old)
        dest=defaultdict(dict)
        run=fo.collect(d,panels,1,tok,defaultdict(dict),dest,files)
        stable(locks["weights"],ad,run["protocol"],"weights or protocol")
        rows=[r for p in c["panels"] for r in panels[p]]
        mode="WW" if old else plan
        qa,ra=tv.PLANS[mode]
        if not old:
            wrapper=tv.TileHost(SimpleNamespace(side=448,n=256,taps=(16,)),plan)
            path=d/"preprocess.json"
            check(digest(path)==read(d/"evidence.json")[path.name]["sha256"] and
                  read(path)==[wrapper.trace(r) for r in rows],"wrong preprocess trace")
            run["hashes"][path.name]=digest(path)
        run["hashes"]["evidence.json"]=digest(d/"evidence.json")
        runs.append(dict(label=c["label"],**run))
        with gzip.open(d/"layouts.jsonl.gz") as stream:
            for row in rows:
                vid=row["view_id"]
                for name in c["routes"]:
                    t=rs.parse(next(stream))
                    if name not in routes:
                        continue
                    ref,q=t["slots"]
                    geometry(q,ad,name)
                    stable(locks["ref"],(row["support_view_ids"][0],ra),ref,"fixed reference")
                    stable(locks["raw"],(vid,mode,name),(q["idx"],q["feature_sha256"]),"adapter inputs")
                    stable(locks["pack"],(vid,ad,mode,name),(q,t["positions"]),"WW historical replay")
                    if name=="pool":
                        stable(locks["pool"],(vid,qa),(q["feature_sha256"],t["positions"]),"pool alignment")
                    if ad=="e1_map":
                        locks["map"][vid,mode,name]=q["meta"]["selected_wide"]
        for route in routes:
            block=dest[c["adapter"]+"/"+route]
            key=ad,plan,route
            if old or plan=="WW":
                check(not set(replay[key]).intersection(block),"duplicate baseline question")
                replay[key].update({qid:(p["first_id"],p["logits"]) for qid,p in block.items()})
            if not old:
                check(key not in values,"duplicate job")
                values[key]={r["view_id"]:px.decode(r,{f:block[r["questions"][f]["question_id"]]
                             for f in FIELDS},"identity") for r in rows}
    check(set(values)=={(a,p,r) for a in WEIGHTS for p in PLANS for r in ROUTES},"missing arms")
    checks=[dict(adapter=a,route=r,**px.compare(x,replay[a,"WW",r]))
            for (a,p,r),x in replay.items() if p=="baseline"]
    check(len(checks)==3,"wrong replay grid")
    return panels,values,locks,checks,dict(files=files,runs=runs,tokenizer=rs.TOKENIZER)


def normalized(x):
    return F.normalize(x.float(),dim=-1)


def alignment(whole,tile):
    """Compare native coordinates to three wrong quadrant permutations at fixed local offset."""
    wa,ta=normalized(whole),normalized(tile)
    ids=torch.arange(256)
    return [(wa*ta[ids^offset]).sum(-1).mean().item() for offset in (0,8,128,136)]


def cache_pair(root,proc,uri,vid,sha,role):
    check(uri.endswith("#"+sha),"image URI")
    rgb=LOW.rgb(load_image(uri))
    tiles=tv.split_rgb(rgb)
    check(tv.join_rgb(tiles).tobytes()==rgb.tobytes(),"RGB reassembly")
    raw=sha256(rgb.tobytes()).hexdigest()
    flat=proc(images=[rgb],return_tensors="pt").pixel_values
    tiled=[proc(images=[t],return_tensors="pt",do_resize=False).pixel_values for t in tiles]
    check(torch.equal(flat,tv.join_flat(tiled)),"flattened input reassembly")
    info=dict(role=role,view_id=vid,image_sha256=sha,rgb_sha256=raw,flat_sha256=rs.signature(flat))
    data={}
    for mode in ("whole","tile"):
        key=tv.cache_key(vid,sha,mode)
        ident=tv._ident(key)
        base=root/"cache/vision-448"
        path=(base if mode=="whole" else base/tv.VERSION)/(ident+".pt")
        item=tv._read(path,key,ident)
        if mode=="tile":
            check(item["native_rgb_sha256"]==item["rgb_sha256"]==raw,"tile source mismatch")
        data[mode]=item["data"]
        info[mode+"_key"]=ident
        for attr in ("z","h16"):
            info[mode+"_"+attr]=rs.signature(data[mode][attr])
    for attr in ("z","h16"):
        sims=alignment(data["whole"][attr],data["tile"][attr])
        info[attr+"_same"]=sims[0]
        info[attr+"_best_shift"]=max(sims[1:])
        info[attr+"_gap"]=sims[0]-max(sims[1:])
    return data,info


def pooled(z,k):
    groups=pool_groups(448,k)
    return z[torch.tensor(groups)].float().mean(1).bfloat16()


def match(q,ref,idx,vals,means):
    """Reconstruct the all-reference cosine field once for both routes."""
    x,y=(normalized(data["h16"].flatten(0,1)) for data in (q,ref))
    sim=x@y.T
    best,match_idx=sim.max(1)
    scores=(1-best).reshape(256,4).amax(1)
    groups=torch.tensor(pool_groups(448,64))
    wide_error=(scores[idx]-torch.tensor(vals)).abs().max().item()
    pool_error=(scores[groups].mean(1)-torch.tensor(means)).abs().max().item()
    complement=sorted(set(range(256))-set(idx))
    gap=(scores[idx].min()-scores[complement].max()).item()
    top=scores.argsort(descending=True,stable=True)[:64].tolist()
    check(max(wide_error,pool_error)<=TOL and gap>=-2*TOL,"h16 replay mismatch")
    # Compare local quadrants of the strongest patch match, independent of model predictions.
    ids=torch.arange(1024)//4
    def quad(i):
        return (i//128)*2+(i%16)//8
    return dict(wide_error=wide_error,pool_error=pool_error,cutoff_gap=gap,
                top64_overlap=len(set(top)&set(idx)),mean_deviation=scores.mean().item(),
                peak=scores.topk(2).values.mean().item(),
                same_quadrant=(quad(ids)==quad(match_idx//4)).float().mean().item())


def verify_cache(root,panels,locks):
    from .host import AutoProcessor, MODEL
    processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True,use_fast=False).image_processor
    grouped=defaultdict(list)
    for name,rows in panels.items():
        for r in rows:
            grouped[r["support_view_ids"][0]].append((name,r))
    cache,checks=[],[]
    groups=pool_groups(448,16)
    for sid,members in grouped.items():
        r=members[0][1]
        refs,entry=cache_pair(root,processor,r["supports"][0],sid,r["support_sha256s"][0],"reference")
        cache.append(entry)
        for mode,data in refs.items():
            check(locks["ref"][sid,mode]==dict(idx=[g[0] for g in groups],sources=groups,
                  meta=dict(name="pool",hw=[16,16],k=16,grid=[4,4]),feature_sha256=rs.signature(pooled(data["z"],16))),
                  "reference pool mismatch")
        for panel,row in members:
            vid=row["view_id"]
            queries,entry=cache_pair(root,processor,row["image"],vid,row["image_sha256"],"query")
            cache.append(entry)
            for plan,(qa,ra) in tv.PLANS.items():
                q=queries[qa]
                idx,sig=locks["raw"][vid,plan,"wide"]
                check(sig==rs.signature(q["z"][idx]) and
                      locks["raw"][vid,plan,"pool"][1]==rs.signature(pooled(q["z"],64)),"query feature mismatch")
                report=match(q,refs[ra],idx,locks["map"][vid,plan,"wide"],locks["map"][vid,plan,"pool"])
                checks.append(dict(panel=panel,view_id=vid,plan=plan,**report))
                locks["match"][vid,plan]=report
    check(len({entry[m+"_key"] for entry in cache for m in ("whole","tile")})==2*len(cache),
          "cache key collision")
    return cache,checks


def performance(r,fields):
    correct={f:p["raw"]==p["truth"] for f,p in fields.items()}
    v=fields["vis"]
    data=dict(singles=all(correct[f] for f in FIELDS[:3]),all_four=all(correct.values()),
              alarm=v["raw"]=="Yes",vis_margin=v["scores"]["Yes"]-v["scores"]["No"],
              invalid=any(p["raw"]=="invalid" for p in fields.values()),**correct)
    if r["visibility"]=="visible":
        for f in ("type","loc"):
            p=fields[f]
            data[f+"_concrete"]=p["forced"]==p["truth"]
            data[f+"_strict"]=data[f+"_concrete"] and not p["tied"]
            data[f+"_margin"]=px.lead(p,True)
        data["joint_concrete"]=data["type_concrete"] and data["loc_concrete"]
    return data


def localization(r,plan,locks):
    vid=r["view_id"]
    idx=locks["raw"][vid,plan,"wide"][0]
    source=locks["match"][vid,plan]
    result={k:source[k] for k in ("peak","mean_deviation","same_quadrant")}
    if r["visibility"]=="visible":
        cells=[i for i in range(256) if px.quadrant(i)==r["loc"]]
        check(len(cells)==64,"unknown quadrant")
        result["selected_truth_fraction"]=len(set(idx)&set(cells))/64
    return result


def effects(matrix,groups,draws,seed,info):
    """Matrix ordered WW, WT, TW, TT. Bootstrap a paired contrast, never individual questions."""
    keys=list(matrix[0][0])
    check(all(list(d)==keys for unit in matrix for d in unit),"endpoint mismatch")
    values=np.asarray([[list(d.values()) for d in unit] for unit in matrix],float).transpose(1,0,2)
    ww,wt,tw,tt=values
    pairs={"query_given_W":(ww,tw),"query_given_T":(wt,tt),"ref_given_W":(ww,wt),
           "ref_given_T":(tw,tt),"both":(ww,tt),"matched_minus_mixed":((wt+tw)/2,(ww+tt)/2)}
    delta=np.column_stack([after-before for before,after in pairs.values()])
    reps=bootstrap(delta,groups,draws,seed)
    ci=np.percentile(reps,[2.5,97.5],axis=0) if reps is not None else None
    for j,(name,(before,after)) in enumerate(pairs.items()):
        for i,k in enumerate(keys):
            col=j*len(keys)+i
            diff=delta[:,col]
            yield dict(**info,effect=name,metric=k,n=len(groups),before=before[:,i].mean(),
                       after=after[:,i].mean(),delta=diff.mean(),up=int((diff>0).sum()),
                       down=int((diff<0).sum()),lo=None if ci is None else ci[0,col],
                       hi=None if ci is None else ci[1,col])


def summarize(panels,values,locks,draws,seed):
    tables=defaultdict(list)
    for panel,part in panels.items():
        for subset in ("all","visible","normal","invisible","tiny"):
            rows=[r for r in part if subset in slices(r)]
            if not rows:
                continue
            base=dict(panel=panel,subset=subset)
            groups=[r["group_id"] for r in rows]
            check(len(groups)==len(set(groups)),"resample once per object")
            geo=[[localization(r,p,locks) for p in PLANS] for r in rows]
            # 'all' mixes eligibility for positive-only localization.
            if subset=="all":
                for unit in geo:
                    for obs in unit:
                        obs.pop("selected_truth_fraction",None)
            tables["geometry"].extend(effects(geo,groups,draws,seed,base))
            for route in ROUTES:
                for p1,p2 in (("WW","WT"),("WW","TW"),("WT","TT"),("TW","TT"),("WW","TT")):
                    both=[len(set(locks["raw"][r["view_id"],p1,route][0]) &
                              set(locks["raw"][r["view_id"],p2,route][0])) for r in rows]
                    tables["selection"].append(dict(**base,route=route,before=p1,after=p2,n=len(rows),
                        mean_retained=np.mean(both),min_retained=min(both),same=both.count(64)))
            for ad in WEIGHTS:
                matrices={}
                for route in ROUTES:
                    cells=[[performance(r,values[ad,p,route][r["view_id"]]) for p in PLANS] for r in rows]
                    if subset=="all":
                        for unit in cells:
                            for obs in unit:
                                for k in tuple(obs):
                                    if k.endswith(("_concrete","_strict")) or k in ("loc_margin","type_margin"):
                                        del obs[k]
                    matrices[route]=cells
                matrices["wide_minus_pool"]=[
                    [{k:float(x[k])-float(y[k]) for k in x} for x,y in zip(a,b,strict=True)]
                    for a,b in zip(matrices["wide"],matrices["pool"],strict=True)]
                for route,matrix in matrices.items():
                    label=dict(**base,adapter=ad,route=route)
                    tables["effects"].extend(effects(matrix,groups,draws,seed,label))
    return tables


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",nargs=8,type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    args=parser.parse_args()
    root=Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and args.bootstrap>0 and args.seed>=0 and
          args.out.resolve().parent==(root/"scores").resolve() and
          (not args.out.exists() or (args.out.is_dir() and not any(args.out.iterdir()))),
          "CPU and new scores directory required")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    panels,values,locks,replay,meta=collect(root,args.runs)
    exact=all(x["first_changed"]==x["logits_changed"]==0 for x in replay)
    files=("tile_audit","tile_views","pixel_audit","pixel_mirror","reference_score","field_order",
           "axis_audit","score","score_io","control_score","host","resolution","data")
    meta.update(groups=384,command=sys.argv,bootstrap=args.bootstrap,seed=args.seed,tolerance=TOL,
                replay_exact=exact,no_historical_replay=["e1_map/pool"],
                source={m:digest(EXP/"lt"/(m+".py")) for m in files})
    print(replay,flush=True)
    if not exact:
        px.save(args.out,dict(replay=replay),meta)
        raise ValueError("WW replay changed, see replay.csv")
    cache,checks=verify_cache(root,panels,locks)
    meta.update(cache_views=len(cache),cache_entries=2*len(cache),wide_checks=len(checks),
                min_cpu_overlap=min(r["top64_overlap"] for r in checks),
                max_error=max(max(r["wide_error"],r["pool_error"]) for r in checks),
                nonpositive_alignment={a:sum(r[a+"_gap"]<=0 for r in cache) for a in ("z","h16")})
    print(meta["cache_views"],meta["min_cpu_overlap"],meta["max_error"],flush=True)
    tables=summarize(panels,values,locks,args.bootstrap,args.seed)
    tables.update(replay=replay,cache=cache,match=checks)
    px.save(args.out,tables,meta)


if __name__=="__main__":
    main()
