"""IP1. Audit fixed product exposure, then evaluate a paired train/test budget grid."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys

import numpy as np
from tokenizers import Tokenizer

from . import adaptation_factor as af, continuation, selector_audit as vs
from .control_score import digest, load_panels, read, stable
from .locks import ROOT
from .score_io import FIELDS, check, load_manifest

DRAFT = ROOT/"scores/product-exposure-cab93518-421d-4ec4-bb67-dddf2d6a099d"
SUMMARY = "cb6c3e22f192d4fb40e08532946a0d13b73901bec4a9525a73641bf3cc69b11c"
ARMS = "abmn"
SIZES = (16,64)
STATES = ("normal","visible","invisible")
TAGS = ("concentrated","excluded","m","n")
TRAIN = "a2_stratified_3072"


def order(rows):
    """Independent round-robin via per-status occurrence rank and hashed product rank."""
    products = sorted({r["category"] for r in rows},
                      key=lambda p:sha256(f"E001/transfer/42/{p}".encode()).hexdigest())
    check(len(products)==24,"products")
    side = {p:"ab"[j%2] for j,p in enumerate(products)}
    schedule = [r["visibility"] for r in rows[:1440]]
    check(len(schedule)==1440 and all(Counter(schedule[j:j+8])==dict(normal=2,visible=4,invisible=2)
                                      for j in range(0,len(schedule),8)),"A2 steps")
    parts = {}
    for arm in "ab":
        rng = Random(20261228)
        parts[arm] = [None]*len(schedule)
        for state in STATES:
            count = Counter()
            eligible = []
            for r in rows:
                p = r["category"]
                if side[p]==arm and state==r["visibility"]:
                    count[p] += 1
                    eligible.append((count[p],products.index(p),r["group_id"]))
            indices = [i for i,v in enumerate(schedule) if v==state]
            selected = [v[2] for v in sorted(eligible)[:len(indices)]]
            rng.shuffle(selected)
            for i,gid in zip(indices,selected,strict=True):
                parts[arm][i] = gid
    rng = Random(42)
    parts["m"],parts["n"] = [],[]
    for j in range(0,len(schedule),8):
        choose = set()
        for state in STATES:
            cells = [i for i in range(j,j+8) if schedule[i]==state]
            choose.update(rng.sample(cells,len(cells)//2))
        for i in range(j,j+8):
            for arm,group in zip("mn","ab" if i in choose else "ba"):
                parts[arm].append(parts[group][i])
    return parts,side


def rotation(parts,side):
    ids = {a:{r["group_id"] for r in parts[a]} for a in ARMS}
    check(all(len(ids[a])==len(parts[a])==1440 for a in ARMS) and
          ids["a"].isdisjoint(ids["b"]) and ids["m"].isdisjoint(ids["n"])
          and ids["a"]|ids["b"]==ids["m"]|ids["n"],"overlap")
    for a,b,m,n in zip(*(parts[k] for k in ARMS),strict=True):
        check({r["visibility"] for r in (a,b,m,n)}=={a["visibility"]} and
              side[a["category"]]=="a" and side[b["category"]]=="b" and
              {m["group_id"],n["group_id"]}=={a["group_id"],b["group_id"]},"position")
    for arm in "mn":
        for j in range(0,1440,8):
            for key in "ab":
                check(Counter(r["visibility"] for r in parts[arm][j:j+8] if side[r["category"]]==key)
                      ==dict(normal=1,visible=2,invisible=1),"mixed balance")


def design():
    check(digest(DRAFT/"summary.json")==SUMMARY,"IP1 draft drift")
    info = read(DRAFT/"summary.json")
    file = ROOT/"manifests"/(TRAIN+".jsonl")
    check(digest(file)==info["parent"]==af.exposure.LOCKS[TRAIN],"A2 source")
    lines = file.read_bytes().splitlines(keepends=True)
    rows = list(map(json.loads,lines))
    raw = {r["group_id"]:line for r,line in zip(rows,lines)}
    check(len(raw)==len(rows)==3072 and all(r["role"]==r["support_role"]=="train" for r in rows),
          "source role")
    expected,side = order(rows)
    check(all([p for p in side if side[p]==a]==info["products"][a] for a in "ab"),"partition")
    files,parts = [],{}
    for arm in ARMS:
        path = DRAFT/f"ip1_{arm}.jsonl"
        check(digest(path)==info[arm]["manifest"]["sha256"] and
              path.read_bytes()==b"".join(raw[i] for i in expected[arm]),"not a byte-exact draw")
        parts[arm],qs,stats = load_manifest(path,FIELDS,files,1)
        check(stats["role"]=="train" and stats["distinct_support_views"]==(60 if arm in "ab" else 120)
              and len(qs)==5760,"train support coverage")
    rotation(parts,side)
    panels = load_panels(ROOT/"manifests",vs.DEVS,1,files)
    dev = sum(panels.values(),[])
    check(len(dev)==len({r["group_id"] for r in dev})==384 and
          all(r["role"]=="design" and r["support_role"]=="bank" for r in dev),"development")
    pools = af.independent(rows,dev)
    # Check even unused second supports at source, separate from the first-only training contract.
    full_dev = [json.loads(v) for key in vs.DEVS for v in (ROOT/"manifests"/(key+".jsonl")).read_bytes().splitlines()]
    for identity,source in (("group_id","support_group_ids"),("view_id","support_view_ids"),
                            ("image_sha256","support_sha256s"),("image","supports")):
        groups = []
        for cohort in (rows,full_dev):
            groups.extend(({r[identity] for r in cohort},{v for r in cohort for v in r[source]}))
        check(len(set.union(*groups))==sum(map(len,groups)),"support or query overlap "+identity)
    schedule = [r["visibility"] for r in rows[:1440]]
    check(all([r["visibility"] for r in part]==schedule for part in parts.values()),"state order")
    common = set.intersection(*({(r["code"],r["loc"]) for r in group if visible(r)}
                                for group in parts.values()))
    return parts,side,panels,common,dict(files=files,source=info["parent"],draft=SUMMARY,product=side,
        counts=pools,visibility=sha256(json.dumps(schedule).encode()).hexdigest(),common=sorted(common),
        common_visible=sum(visible(r) and pair(r) in common for r in dev))


def visible(r):
    return r["visibility"]=="visible"


def pair(r):
    return r["code"],r["loc"]


def levels(r):
    return "all",r["category"],(r["category"],r["camera"])


def modal(counter,key):
    high = max(counter.values())
    return float(counter[key]==high)/sum(v==high for v in counter.values())


def priors(parts,panels,side):
    """Train-only modal classifiers. Resolve ties fractionally, back off without tuning."""
    tasks = dict(vis=lambda r:visible(r),type=lambda r:r["code"],loc=lambda r:r["loc"],joint=pair)
    tasks.update({"letter_"+f:lambda r,f=f:r["questions"][f]["answer"] for f in FIELDS[:3]})
    models = {}
    for task,target in tasks.items():
        eligible = (lambda r: True) if task in ("vis","letter_vis") else visible
        for arm,rows in parts.items():
            counts = models[arm] = defaultdict(Counter)
            for r in rows:
                if eligible(r):
                    for key in levels(r):
                        counts[key][target(r)] += 1
        for panel,dev in {**panels,"pooled":sum(panels.values(),[])}.items():
            for region in ("a","b","both"):
                part = [r for r in dev if eligible(r) and region in ("both",side[r["category"]])]
                for i,level in enumerate(("global","product","camera")):
                    scores = []
                    for r in part:
                        values = {}
                        for arm,c in models.items():
                            table = next(c[k] for k in reversed(levels(r)[:i+1]) if k in c)
                            values[arm] = modal(table,target(r))
                        scores.append(exposure(values,side[r["category"]]))
                    a,b,m,n = np.mean(scores,axis=0)
                    yield dict(panel=panel,region=region,n=len(part),task=task,level=level,
                               concentrated=a,excluded=b,m=m,n_arm=n,mixed=(m+n)/2)


def distribution(parts,side):
    for arm,rows in parts.items():
        for p in ["all",*sorted({r["category"] for r in rows})]:
            subset = [r for r in rows if p in ("all",r["category"])]
            for state in ("all",*STATES):
                chosen = [r for r in subset if state in ("all",r["visibility"])]
                def counts(values):
                    return json.dumps(Counter(values),sort_keys=True)
                yield dict(arm=arm,product=p,side=side.get(p),state=state,n=len(chosen),
                           cameras=counts(r["camera"] for r in chosen),
                           types=counts(r["code"] for r in chosen),locs=counts(r["loc"] for r in chosen),
                           joint=counts("@".join(pair(r)) for r in chosen),
                           **{f:counts(r["questions"][f]["answer"] for r in chosen) for f in FIELDS[:3]})


def exposure(values,side):
    check(side in ("a","b"),"product arm")
    return [values[side],values["b" if side=="a" else "a"],values["m"],values["n"]]


def strata(rows,parts,side,common):
    counts = defaultdict(Counter)
    for arm in "ab":
        for r in parts[arm]:
            if visible(r):
                for key in levels(r):
                    for field in ("code","loc","pair"):
                        counts[arm,key,field][pair(r) if field=="pair" else r[field]] += 1
    for r in rows:
        if not visible(r):
            continue
        p = r["category"]
        d = dict(product=p,side=side[p],view=r["view_id"],code=r["code"],loc=r["loc"],
                 common=pair(r) in common)
        for field in ("code","loc","pair"):
            c = next(counts[side[p],key,field] for key in reversed(levels(r)) if counts[side[p],key,field])
            d[field+"_off"] = modal(c,pair(r) if field=="pair" else r[field])==0.
        yield d


def protocol(d,tag,fit,k,locks):
    c,res,proof = vs.registered(d,ROOT,af.EXP,"train" if k is None else "eval")
    af.source(c,locks)
    label = f"IP1-{fit}-{tag}" if k is None else f"IP1-dev{k}-{fit}-{tag}"
    check(c["label"]==label and c["arch"]=="m512" and c["routes"]==["wide"] and
          c["taps"]==[16] and c["require_cache"] and c["k"]==(k or fit)
          and (c["start"],c["stop"],c["stride"])==(0,None,1)
          and res["cache_writes"]==0 and res["cache_hits"]==(768 if k else 2880)
          and not any(c.get(x) for x in ("auxiliary","contrast","budgets","menu","resume",
              "tile_views","spatial","key_access","train_mass","w2","distractors")),"IP1 protocol")
    return c,res,proof


def training(link,tag,fit,rows,lengths,locks):
    d,sha,model = link
    c,res,proof = protocol(d,tag,fit,None,locks)
    manifest = "ip1_"+tag
    path = ROOT/"manifests"/(manifest+".jsonl")
    check(c["panels"]==[manifest] and c["manifests"]=={str(path):digest(DRAFT/path.name)}
          and digest(path)==c["manifests"][str(path)] and c["fields"]==list(FIELDS[:3]) and
          c["objects_per_step"]==8 and c["lr"]==.0001 and c.get("epochs",1)==1 and not c.get("init")
          and res["step"]==res["total_steps"]==180 and res["initial_step"]==res["teacher_calls"]==0
          and res["trainable"]==3674112 and res["training_routes"]=={"wide":1440}
          and res["model_hash"]==model,"training contract")
    ledger = read(d/"evidence.json")
    for f in ("step-00000.pt","step-00180.pt","inputs.jsonl.gz","updates.jsonl","stream.json","stdout.log"):
        check(digest(d/f)==ledger[f]["sha256"],"training hash "+f)
    saves = [json.loads(s) for s in (d/"stdout.log").read_text().splitlines() if s.startswith('{"saved":')]
    for s in (saves[0],saves[-1]):
        check(s["sha256"]==ledger[s["saved"]]["sha256"],"logged checkpoint")
    check(saves[0]["saved"]=="step-00000.pt" and saves[-1]["saved"]=="step-00180.pt" and
          saves[-1]["model"]==model and saves[-1]["sha256"]==sha and
          res["stream"]==ledger["stream.json"]["sha256"],"training endpoint")
    stable(locks["initial"],"model",saves[0]["model"],"initialization")
    stream = read(d/"stream.json")
    actual = continuation.inputs(d,c,stream,0,180)
    steps = [json.loads(s) for s in (d/"updates.jsonl").read_text().splitlines()]
    check(all(v["lr"]==.0001 and v["up"]>0 and np.isfinite(v["grad"]) for v in steps),"optimizer")
    with gzip.open(d/"inputs.jsonl.gz") as file:
        for i,(r,s,line) in enumerate(zip(rows,stream,file,strict=True)):
            vid = r["view_id"]
            check(s==dict(i=i,epoch=0,view_id=vid,route="wide",k=fit,supports=r["support_view_ids"][:1],
                          qids=[r["questions"][f]["question_id"] for f in FIELDS[:3]]),"schedule")
            item = json.loads(line)
            check(set(item)==set(s)|{"step","ce","lengths","slots"}
                  and item["lengths"]==[n+fit for n in lengths[vid]],"input length")
            ref,q = item["slots"]
            vs.validate_slot(ref,"pool",16,vid,None,None)
            vs.validate_slot(q,"wide",fit,vid,None,None)
            stable(locks["train_ref"],r["support_view_ids"][0],ref,"reference")
            stable(locks["train_query"],(fit,vid),q,"same image features")
    return dict(run=d.name,arm=tag,k=fit,weights=model,checkpoint=sha,stream=res["stream"],
                source=c["source_hash"],**proof,**actual)


def collect(paths,parts,panels,meta):
    check(len(paths)==len(set(paths))==16 and digest(vs.fo.TOKENIZER)==vs.rs.TOKENIZER,"run grid")
    tok = Tokenizer.from_file(str(vs.fo.TOKENIZER))
    needed = {f"IP1-dev{k}-{fit}-{tag}":(fit,k,tag) for fit in SIZES for k in SIZES for tag in ARMS}
    locks,links,answers,proofs = defaultdict(dict),{},{},[]
    for d in paths:
        card = read(af.EXP/"results/runs"/(d.name+".json"))
        check(card["label"] in needed and card["status"]=="passed","registration")
        fit,k,tag = needed.pop(card["label"])
        c,res,proof = protocol(d,tag,fit,k,locks)
        path = Path(c["init"])
        check(c["panels"]==list(vs.DEVS) and c["micro_eval"]==4 and c["fields"]==list(FIELDS)
              and c["adapter"]==f"ip1_d{k}_{fit}_{tag}" and path.name=="step-00180.pt"
              and path.parent.name in c["parents"] and path.parent.parent==ROOT/"runs","budget/weights")
        stable(links,(fit,tag),(path.parent,c["init_sha256"],res["weights"]),"weight transfer")
        pred,run = vs.ingest((d,c,proof,c["adapter"],["wide"]),ROOT,panels,meta["files"],tok,locks,None)
        proofs.append(run)
        answers[fit,k,tag] = pred["wide"]
    check(not needed and len({v[0] for v in links.values()})==8,"distinct training jobs")
    lengths = {r["view_id"]:[vs.fo.tokens(tok,r["questions"][f]["prompt"],1)[-1]+14 for f in FIELDS[:3]]
               for tag in "ab" for r in parts[tag]}
    trained = [training(links[fit,tag],tag,fit,parts[tag],lengths,locks)
               for fit in SIZES for tag in ARMS]
    for key,rows in (("train_query",parts["a"]+parts["b"]),("query",sum(panels.values(),[]))):
        for r in rows:
            lookup = (r["view_id"],) if key=="train_query" else ("wide",r["view_id"])
            small,large = [locks[key][(k,*lookup)]["idx"] for k in SIZES]
            check(set(small)<=set(large),"non-nested selection")
    meta.update(evaluations=proofs,training=trained,initial=locks["initial"],functions=locks["functions"],
                tokenizer=vs.rs.TOKENIZER,arms=[dict(adapter=f"ip1_d{k}_{fit}_{a}",greedy_conflicts=0)
                                               for fit,k,a in answers])
    return answers


def weights(products,side,draws,seed):
    """Fixed A/B split. Draw whole products within each side at their original counts."""
    ids = sorted(set(products))
    rng = np.random.default_rng(seed)
    out = np.ones((draws+1,len(ids)))
    for arm in "ab":
        cols = [i for i,p in enumerate(ids) if side[p]==arm]
        if cols:
            out[1:,cols] = rng.multinomial(len(cols),np.full(len(cols),1/len(cols)),size=draws)
    return ids,out


def rank_grid(scores,pos,products,ids,w):
    """Cross-product AUROC and same-product macro AUROC. Last axis is not averaged here."""
    pos = np.asarray(pos,dtype=bool)
    check(pos.any() and (~pos).any() and np.isfinite(scores).all(),"AUROC denominators")
    idx = np.array([ids.index(p) for p in products])
    onehot = np.eye(len(ids))[idx]
    v,n = onehot[pos],onehot[~pos]
    denominator = np.outer(v.sum(0),n.sum(0))
    x = scores.reshape(len(scores),-1)
    diff = x[pos,None,:]-x[None,~pos,:]
    wins = (diff>0)+.5*(diff==0)
    table = np.einsum("ip,ijh,jq->pqh",v,wins,n,optimize=True)
    pair_counts = (w@denominator*w).sum(1)
    keep = pair_counts>0
    total = np.einsum("bp,bq,pqh->bh",w[keep],w[keep],table,optimize=True)/pair_counts[keep,None]
    yield "AUROC_pool",total.reshape(-1,*scores.shape[1:]),ids,int(denominator.sum()),None
    numerator = np.diagonal(table,axis1=0,axis2=1).T
    same = denominator.diagonal()
    mask = same>0
    if mask.any():
        values = numerator[mask]/same[mask,None]
        counts = w[:,mask].sum(1)
        valid = counts>0
        macro = (w[valid][:,mask]@values)/counts[valid,None]
        yield ("AUROC_product",macro.reshape(-1,*scores.shape[1:]),np.array(ids)[mask].tolist(),
               int(same.sum()),values.reshape(-1,*scores.shape[1:]))


def budget(x):
    """Last 3 dimensions are training K, deployment K and exposure, in ascending K order."""
    check(x.shape[-3:]==(2,2,4),"budget grid")
    a,b,c,d = (x[...,i,j,:] for i,j in ((0,0),(0,1),(1,0),(1,1)))
    return dict(t16_d16=a,t16_d64=b,t64_d16=c,t64_d64=d,matched16_minus64=a-d,
                deploy16_minus64_t16=a-b,deploy16_minus64_t64=c-d,
                train16_minus64_d16=a-c,train16_minus64_d64=b-d,interaction=(a-b)-(c-d))


def contrasts(x):
    a,b,m,n = np.moveaxis(x,-1,0)
    mixed = (m+n)*.5
    return dict(concentrated=a,excluded=b,m=m,n_arm=n,mixed=mixed,
                concentrated_minus_excluded=a-b,mixed_minus_excluded=mixed-b,
                concentrated_minus_mixed=a-mixed,m_minus_n=m-n)


def estimates(values,metrics,info):
    for name,x in budget(values).items():
        effect = contrasts(x)
        limits = {k:np.percentile(v[1:],[2.5,97.5],axis=0) for k,v in effect.items()
                  if len(v)>1 and info["products"]>1}
        for j,metric in enumerate(metrics):
            record = dict(**info,metric=metric,budget=name,reps=len(values)-1)
            for key,v in effect.items():
                record[key] = v[0,j]
                record[key+"_lo"],record[key+"_hi"] = limits[key][:,j] if key in limits else (None,None)
            yield record


def by_product(means,metrics,ids,counts,side,subset):
    for name,x in budget(means).items():
        if name not in ("t16_d16","t16_d64","t64_d16","t64_d64","matched16_minus64"):
            continue
        values = contrasts(x)
        for i,p in enumerate(ids):
            for j,metric in enumerate(metrics):
                yield dict(product=p,side=side[p],n=counts[p],subset=subset,metric=metric,budget=name,
                           **{k:v[i,j] for k,v in values.items()})


def metrics(r,answers,side):
    result = []
    for fit in SIZES:
        blocks = []
        for k in SIZES:
            actual = {a:af.outcome(r,answers[fit,k,a]) for a in ARMS}
            blocks.append(exposure(actual,side[r["category"]]))
        result.append(blocks)
    return result


def paired_changes(x,names,info):
    """Raw decisions only. Never threshold the mean of two mixed experiments."""
    views = {(tag,fit,k):x[:,:,i,j,l] for i,fit in enumerate(SIZES)
             for j,k in enumerate(SIZES) for l,tag in enumerate(TAGS)}
    pairs = [((a,f,k),(b,f,k)) for f in SIZES for k in SIZES
             for a,b in (("excluded","concentrated"),("excluded","m"),("excluded","n"),
                         ("m","concentrated"),("n","concentrated"))]
    pairs += [((t,64,64),(t,16,16)) for t in TAGS]
    for before,after in pairs:
        for i,key in enumerate(names):
            if key not in ("vis_alarm","singles","type_hit","loc_hit","loc_strict","joint_strict"):
                continue
            a,b = views[before][:,i],views[after][:,i]
            yield dict(**info,metric=key,source=before[0],fit=before[1],test=before[2],
                       target=after[0],new_fit=after[1],new_test=after[2],start=int(a.sum()),end=int(b.sum()),
                       entered=int((b>a).sum()),left=int((b<a).sum()))


def summarize(panels,answers,side,stratum,draws,seed):
    all_rows = sum(panels.values(),[])
    data = {r["view_id"]:metrics(r,answers,side) for r in all_rows}
    strata_map = {s["view"]:s for s in stratum}
    tables = dict(effects=[],products=[],changes=[])
    binary = ["singles","vis_alarm","loc_hit","type_hit","binding_hit","three_mean","vis_score"]
    positive = ["loc_strict","type_strict","joint_strict","joint_actual","joint_fractional","loc_margin"]
    for panel,rows in {**panels,"pooled":all_rows}.items():
        for region in ("both","a","b"):
            part = [r for r in rows if region in ("both",side[r["category"]])]
            subsets = defaultdict(list)
            for r in part:
                for label in af.k1.slices(r):
                    subsets[label].append(r)
                if visible(r):
                    for key in ("common","pair_off","code_off","loc_off"):
                        if strata_map[r["view_id"]][key]:
                            subsets[key].append(r)
            for subset,group in subsets.items():
                names = binary if subset in ("all","normal","invisible") else binary+positive
                if subset.endswith("_off"):
                    names = ["singles","joint_strict","type_strict","loc_strict"]
                labels = [r["category"] for r in group]
                ids,w = weights(labels,side,draws,seed)
                sizes = Counter(labels)
                x = np.array([[[[[a[key] for a in deploy] for deploy in fit] for fit in data[r["view_id"]]]
                                for key in names] for r in group],dtype=float)
                check(np.isfinite(x).all(),"nonfinite score")
                sums = np.zeros((len(ids),*x.shape[1:]))
                np.add.at(sums,[ids.index(p) for p in labels],x)
                exposure_counts = np.array([sizes[p] for p in ids])
                y = (w@sums.reshape(len(ids),-1))/(w@exposure_counts)[:,None]
                info = dict(panel=panel,region=region,subset=subset,n=len(group),products=len(ids),pairs=None)
                tables["effects"].extend(estimates(y.reshape(-1,*x.shape[1:]),names,info))
                if region=="both" and subset in (*STATES,"all","common"):
                    tables["changes"].extend(paired_changes(x,names,info))
                if panel=="pooled" and region=="both" and subset in (*STATES,"all"):
                    means = sums/exposure_counts[:,None,None,None,None]
                    tables["products"].extend(by_product(means,names,ids,sizes,side,subset))
            for negative in ("both","normal","invisible"):
                subset = "visible_vs_"+negative
                group = [r for r in part if negative=="both" or visible(r) or r["visibility"]==negative]
                products = [r["category"] for r in group]
                ids,w = weights(products,side,draws,seed)
                scores = np.array([[[[a["vis_score"] for a in deploy] for deploy in fit]
                                   for fit in data[r["view_id"]]] for r in group])
                for name,y,active,pairs,obs in rank_grid(scores,[visible(r) for r in group],products,ids,w):
                    sizes = Counter(products)
                    info = dict(panel=panel,region=region,subset=subset,n=sum(sizes[k] for k in active),
                                products=len(active),pairs=pairs)
                    tables["effects"].extend(estimates(y[:,None],[name],info))
                    if panel=="pooled" and region=="both" and obs is not None:
                        tables["products"].extend(by_product(obs[:,None],[name],active,sizes,side,subset))
    return tables


def run(paths,out,draws,seed):
    check(not out.exists() and out.resolve().parent==ROOT/"scores" and draws>0,"new score folder required")
    parts,side,panels,common,meta = design()
    grouping = list(strata(sum(panels.values(),[]),parts,side,common))
    tables = dict(distribution=list(distribution(parts,side)),priors=list(priors(parts,panels,side)),strata=grouping)
    if paths:
        answers = collect(paths,parts,panels,meta)
        tables.update(summarize(panels,answers,side,grouping,draws,seed))
    meta.update(panel=dict(names=list(panels),groups=384,shot=1),bootstrap=draws if paths else 0,
                preflight=not paths,seed=seed,script=digest(Path(__file__)),command=sys.argv,
                cluster="resample products within A/B",support="first per camera")
    af.k1.save(out,tables,meta)
    print("passed",out,digest(out/"summary.json"),flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight",action="store_true")
    group.add_argument("--runs",nargs=16,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a = cli.parse_args()
    run(a.runs,a.out,a.bootstrap,a.seed)


if __name__=="__main__":
    main()
