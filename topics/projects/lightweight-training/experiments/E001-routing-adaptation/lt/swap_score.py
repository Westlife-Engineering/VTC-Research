"""O5. Image swaps under identical prompts and normal support, with paired cluster uncertainty."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import control_score as cs
from . import field_order as fo
from .score_io import check, NONE, unique_keys

DEVS = ("dev1", "dev2", "dev3a")
PANELS = tuple("o5_"+n+s for n in DEVS for s in ("", "_rev"))
MENUS = dict(vis=("Yes","No"), type=("AK","BX","CH","HS",NONE,"PS","QS","YW","ZW"),
             loc=("upper-left","upper-right",NONE,"lower-left","lower-right"))
FIELDS = tuple(MENUS)
MASS = "809c201a22558d144345b28f1e1712577c81dba42700b98a65c2bd1078c749a9"
LOCK = {
    "o5_dev1": "eb2502d6cb4feb2c603526890befb142b196b326d8caa464e566fbc560cc5026",
    "o5_dev1_rev": "eac081030d24af9de8b149c0efcae81c8808234d6c2cc7fa505f16c747296ed9",
    "o5_dev2": "bfcddf1b88300a2cac55073274f8c611ad8a35b98c29108f1e11f21b68b6213d",
    "o5_dev2_rev": "5fb0c122fff62ddc1ea3422399dcfb30e87490c539011cd933b5b81bb1757965",
    "o5_dev3a": "2d9c6e9e6efd70a0b68570d84fc639d0f4e5985425add375d1f6e5bfd2c46fc3",
    "o5_dev3a_rev": "a8a1fb27f14fad292114e413cb7fea0eed0a8d5c636db3df92964536939e5d9d",
}


def validate_panel(row, parent, name):
    reverse = name.endswith("_rev")
    panel = name.removeprefix("o5_").removesuffix("_rev")
    check(row["version"]=="lt-swap-v1" and row["source_panel"]==panel
          and row["option_order"]==("reverse" if reverse else "forward")
          and all(row[k]==v for k,v in parent.items() if k not in ("questions","version"))
          and row["questions"].keys()==MENUS.keys(), "source view, support or order")
    for field,menu in MENUS.items():
        q,base = (r["questions"][field] for r in (row,parent))
        key = f"42/lt-swap-v1/{name}/{row['view_id']}/{field}".encode()
        order = tuple(q["option_ids"][a] for a in q["letters"])
        lines = q["prompt"].splitlines()
        native = base["prompt"].splitlines()
        check(sha256(key).hexdigest()==q["question_id"] and q["parent_question_id"]==base["question_id"]
              and q["semantic_answer"]==base["semantic_answer"] and order==(menu[::-1] if reverse else menu)
              and len(lines)==len(menu)+2 and (lines[0],lines[-1])==(native[0],native[-1]),
              f"parent, answer, id or menu {field}")


def panels(root, files):
    originals = cs.load_panels(root, DEVS, 1, files)
    with patch.dict(cs.LOCK, LOCK):
        parts = cs.load_panels(root, PANELS, 1, files)
    prompts = {}
    for name in PANELS:
        source = name.removeprefix("o5_").removesuffix("_rev")
        for r,p in zip(parts[name],originals[source],strict=True):
            validate_panel(r,p,name)
            for f in FIELDS:
                cs.stable(prompts,(r["option_order"],f),r["questions"][f]["prompt"],"literal prompt")
    rows = [r for n in DEVS for r in parts["o5_"+n]]
    check(len(rows)==581 and all(len({r[k] for r in rows})==581 for k in
          ("view_id","group_id","image_sha256")), "duplicate image or workpiece")
    return parts,rows


def validate_job(root,d,c):
    check(c["fields"]==list(FIELDS) and c["micro_eval"]==1 and c["side"]==448
          and c["slots"]==[0] and c["ref_k"]==[16] and c["k"] in (16,64)
          and c["taps"]==[16] and (c["start"],c["stop"],c["stride"])==(0,None,1)
          and tuple(c["panels"])==PANELS and c["manifests"]=={str(root/(p+".jsonl")):LOCK[p] for p in PANELS}
          and len(set(c["routes"]))==len(c["routes"])>0 and c.get("deterministic")
          and not any(c.get(k) for k in ("pool","bridge","spatial","resolution","pair_mode")),
          f"unexpected O5 protocol {d}")
    mass = c.get("mass_base")
    check((mass=="wide" and set(c["routes"]) <= {"wide__"+m for m in ("zero","focus1","roll1","reverse1")})
          or (not mass and c["routes"]==["wide"])
          or (not mass and c["routes"]==["div"] and not c.get("feature")
              and c["adapter"].startswith("o5e_")), "unsupported route")
    src = Path(c["source_dir"])
    hashes = cs.read(src/"sha256.json")
    for f in ("lt/host.py","lt/learn.py","lt/worker.py","lt/routes.py","lt/evidence.py","lt/mass.py"):
        check(cs.digest(src/f)==hashes[f], "worker drift")
    check(not mass or hashes["lt/mass.py"]==MASS, "bias operator changed")
    check((d/"evidence.json").is_file(), "missing run receipt")


def audit_layout(t,c,locks):
    ref,q = t["slots"]
    vid,k,ad = t["view_id"],c["k"],c["adapter"]
    idx,meta = q["idx"],q["meta"]
    route="wide" if c.get("mass_base") else t["route"]
    check(route in ("div","wide") and (route=="wide" or
          (not c.get("feature") and "selected_wide" not in meta)), "unexpected O5 selection")
    check(idx==sorted(set(idx)) and len(idx)==k and idx[0]>=0 and idx[-1]<256, "invalid selection")
    check(meta["name"]==route and meta["k"]==k and meta["hw"]==[16,16]
          and q["sources"]==[[i] for i in idx] and len(bytes.fromhex(q["feature_sha256"]))==32
          and ref["meta"]["name"]=="pool" and ref["meta"]["grid"]==[4,4], "query selection and reference pool")
    cs.stable(locks["raw"],(route,k,vid),(idx,q["feature_sha256"],t["positions"],ref),"ordered raw input")
    if c.get("feature"):
        check(meta["evidence"]==c["feature"] and meta["control"]==c.get("control","aligned")
              and all(len(bytes.fromhex(q[f]))==32 for f in ("adapted_sha256","extra_sha256")), "adapter")
        cs.stable(locks["extra"],(ad,k,vid),(q["adapted_sha256"],q["extra_sha256"]),"projected input")
    else:
        check("extra_sha256" not in q and "adapted_sha256" not in q,"unexpected evidence")
    if "selected_wide" in meta:
        cs.stable(locks["selected"],(k,vid),meta["selected_wide"],"wide scores")
    if not c.get("mass_base"):
        check("multiplicity" not in meta,"unexpected prior")
        return
    policy = t["route"].removeprefix("wide__")
    m = meta["multiplicity"]
    v = np.asarray(m["query"])
    check(m["policy"]==policy and m["reference"]==1 and m["scope"]==("all" if policy=="zero" else "tail")
          and v.shape==(k,) and v.min()>=.5 and abs(v.mean()-1)<1e-5
          and (policy!="zero" or (v==1).all()),"bias metadata")
    cs.stable(locks["bias"],(k,vid,policy),m["query"],"actual prior")


def permutations(locks):
    for (k,vid,policy),mass in locks["bias"].items():
        f = locks["bias"].get((k,vid,"focus1"))
        if f is None or policy=="zero":
            continue
        check(sorted(mass)==sorted(f),"coefficient multiset")
        if policy=="roll1":
            check(np.array_equal(mass,np.roll(f,k//2)), "roll")
        if policy=="reverse1" and (k,vid) in locks["selected"]:
            idx = np.argsort(locks["selected"][k,vid],kind="stable")
            check(np.array_equal(np.asarray(mass)[idx],sorted(f,reverse=True)), "reverse")


def collect(root, dirs):
    from tokenizers import Tokenizer
    files,runs,metadata = [],[],[]
    parts,rows = panels(root,files)
    token_hash = cs.digest(fo.TOKENIZER)
    check(token_hash==cs.read(root.parent/"provenance/model.json")["files"][str(fo.TOKENIZER)][0],"tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    vocab = tok.get_vocab_size()
    locks,answers = defaultdict(dict),{}
    for d in dirs:
        check(cs.read(d/"exit.json")["status"]=="passed","incomplete evaluation")
        c = cs.read(d/"config.json")
        validate_job(root,d,c)
        ad = c["adapter"]
        names = [ad+"/"+r for r in c["routes"]]
        check(not set(names).intersection(answers),"duplicate arm")
        with patch.dict(cs.LOCK, LOCK):
            run = cs.run_predictions(d,parts,1,set(names),locks,defaultdict(lambda:defaultdict(dict)),files)
        for f in ("model_revision","dataset_revision","env_hash","precision","attention","seed","template_sha256"):
            cs.stable(locks["common"],f,run["protocol"][f],"protocol")
        check(run["batches"]==[1],"request size")
        runs.append(run)
        for name in names:
            metadata.append(dict(arm=name,adapter=ad,route=name.split("/")[1],run=d.name,
                                 weights=run["protocol"]["weights"],kq=c["k"],kr=16,greedy_conflicts=0))
            answers[name] = {}
        with gzip.open(d/"layouts.jsonl.gz") as layouts,(d/"pred.jsonl").open("rb") as stream:
            for path in c["manifests"]:
                for row in parts[Path(path).stem]:
                    for name in names:
                        t = json.loads(next(layouts),object_pairs_hook=unique_keys)
                        audit_layout(t,c,locks)
                        cs.stable(locks["support"],row["support_view_ids"][0],t["slots"][0],"support")
                        for field,sig in zip(FIELDS,t["positions"],strict=True):
                            p = json.loads(next(stream))
                            q = row["questions"][field]
                            expected = fo.positions(fo.tokens(tok,q["prompt"],1),t["slots"],16)
                            check(p["question_id"]==q["question_id"] and p["layout_id"]==t["id"]
                                  and p["route"]==t["route"] and (sig,p["length"])==expected
                                  and type(p["first_id"]) is int and 0<=p["first_id"]<vocab
                                  and tok.decode([p["first_id"]],skip_special_tokens=False)==p["pred"],
                                  "order, positions or first token")
                            raw = q["option_ids"].get(p["pred"],"invalid")
                            z = p["logits"]
                            values = z if row["option_order"]=="forward" else z[::-1]
                            answers[name][row["view_id"],field,row["option_order"]] = (raw,values)
            check(not stream.read() and not layouts.read(),"trailing data")
    permutations(locks)
    return rows,answers,dict(files=files,runs=runs,arms=metadata,tokenizer=token_hash)


def truth(r,field):
    return r["questions"][field]["semantic_answer"]


def edges(rows,field):
    cells = defaultdict(list)
    for i,r in enumerate(rows):
        if field=="vis" or r["visibility"]=="visible":
            cells[r["category"],r["camera"],r["support_view_ids"][0]].append(i)
    pairs,subsets = [],defaultdict(list)
    for group in cells.values():
        for i,j in combinations(group,2):
            a,b = rows[i],rows[j]
            if truth(a,field)==truth(b,field):
                continue
            tags = ["all"]
            if a["source_panel"]==b["source_panel"]:
                tags.extend(("within",a["source_panel"]))
            else:
                tags.append("cross")
            if field=="vis":
                neg = b if a["visibility"]=="visible" else a
                tags.append(neg["visibility"])
            else:
                other = "loc" if field=="type" else "type"
                if truth(a,other)==truth(b,other):
                    tags.append("same_"+other)
                    x,y = a["mask_pixels"],b["mask_pixels"]
                    if max(x,y)<2*min(x,y):
                        tags.append("same_"+other+"_area2")
            for tag in tags:
                subsets[tag].append(len(pairs))
            pairs.append((i,j))
    check(pairs, "no eligible image pair")
    return np.asarray(pairs),subsets


def credit(scores,t):
    """Probability of a correct answer under uniform tie-breaking, independently per image."""
    winners = scores==scores.max(axis=-1,keepdims=True)
    return winners[np.arange(len(t)),t]/winners.sum(axis=-1)


def metrics(rows,pairs,field,arm):
    menu = MENUS[field]
    targets = np.array([menu.index(truth(r,field)) for r in rows])
    records = [[arm[r["view_id"],field,s] for s in ("forward","reverse")] for r in rows]
    raw = np.array([[a for a,_ in pair] for pair in records])
    ok = raw==np.array([truth(r,field) for r in rows])[:,None]
    z = np.asarray([[scores for _,scores in pair] for pair in records],float)
    i,j = pairs.T
    a,b = targets[i],targets[j]
    left = z[i,:,a]-z[i,:,b]
    right = z[j,:,b]-z[j,:,a]
    gaps = left+right
    mean = gaps.mean(axis=1)
    x,y = left.mean(axis=1),right.mean(axis=1)
    hits = ok[i]&ok[j]
    def direction(d):
        return (d>0)+.5*(d==0)
    averaged = z.mean(axis=1)
    share = credit(averaged,targets)
    m = dict(direction=direction(mean),gap=mean,win=mean>0,tie=mean==0,
             direction_forward=direction(gaps[:,0]),direction_reverse=direction(gaps[:,1]),
             win_both_orders=(gaps>0).all(axis=1),opposite_orders=gaps[:,0]*gaps[:,1]<0,
             both_over_foil=(x>0)&(y>0),both_over_foil_both_orders=((left>0)&(right>0)).all(axis=1),
             both_first_forward=hits[:,0],both_first_reverse=hits[:,1],both_first_both_orders=hits.all(axis=1),
             both_mean=share[i]*share[j])
    if field!="vis":
        averaged[:,menu.index(NONE)] = -np.inf
        share = credit(averaged,targets)
        m.update(both_specific=share[i]*share[j],both_specific_unique=(share[i]==1)&(share[j]==1))
    return m,dict(left_forward=left[:,0],left_reverse=left[:,1],right_forward=right[:,0],
                  right_reverse=right[:,1],first_left=raw[i,0],first_left_rev=raw[i,1],
                  first_right=raw[j,0],first_right_rev=raw[j,1])


def resample(rows,pairs,data,draws,seed):
    """Identical sampled units for all arms. Never bootstrap pairs as independent rows."""
    ids,index = np.unique(pairs,return_inverse=True)
    index = index.reshape(pairs.shape)
    product,cell = np.unique([rows[i]["category"] for i in pairs[:,0]],return_inverse=True)
    sizes = np.bincount(cell)
    totals = np.zeros((len(product),data.shape[1]))
    np.add.at(totals,cell,data)
    macro = (totals/sizes[:,None]).mean(axis=0)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(product),np.full(len(product),1/len(product)),draws)
    prod = (counts@totals)/(counts@sizes)[:,None] if len(product)>1 else None
    obj = []
    for start in range(0,draws,128):
        w = rng.exponential(size=(min(draws-start,128),len(ids)))
        edges = w[:,index[:,0]]*w[:,index[:,1]]
        obj.append((edges@data)/edges.sum(axis=1,keepdims=True))
    return macro,prod,np.concatenate(obj)


def validate_pairs(pairs,names):
    check(len({p[0] for p in pairs})==len(pairs),"duplicate contrast name")
    for key,left,right in pairs:
        check(key and left!=right and left in names and right in names,"invalid pair "+key)


def summarize(rows,pairs,values,arms,contrasts,draws,seed,info,report):
    n,m,k = values.shape
    macro,prod,obj = resample(rows,pairs,values.reshape(n,-1),draws,seed)
    def columns(x):
        a = x.reshape(-1,m,k)
        extra = [a[:,:,arms.index(r)]-a[:,:,arms.index(l)] for _,l,r in contrasts]
        return np.concatenate((a,np.stack(extra,axis=-1)),axis=-1) if extra else a
    data = columns(values)
    means,macros = data.mean(axis=0),columns(macro)[0]
    obj_lo,obj_hi = np.percentile(columns(obj),[2.5,97.5],axis=0)
    if prod is not None:
        lo,hi = np.percentile(columns(prod),[2.5,97.5],axis=0)
    for j,metric in enumerate(info["metrics"]):
        for h in range(data.shape[2]):
            item = dict(field=info["field"],subset=info["subset"],metric=metric,n=n,
                        products=info["products"],macro=macros[j,h],
                        lo=None if prod is None else lo[j,h],hi=None if prod is None else hi[j,h],
                        obj_lo=obj_lo[j,h],obj_hi=obj_hi[j,h])
            if h<k:
                report["arm"].append(dict(**item,arm=arms[h],value=means[j,h]))
            else:
                name,l,r = contrasts[h-k]
                report["paired"].append(dict(**item,pair=name,base_arm=l,arm=r,
                    base=means[j,arms.index(l)],value=means[j,arms.index(r)],delta=means[j,h],
                    up=int((data[:,j,h]>0).sum()),down=int((data[:,j,h]<0).sum())))


def views(rows,arm,name,field,pairs):
    counts = Counter(pairs.ravel())
    for i,r in enumerate(rows):
        original,reverse = [arm[r["view_id"],field,t] for t in ("forward","reverse")]
        menu = MENUS[field]
        target = truth(r,field)
        z = (np.array(original[1])+np.array(reverse[1]))/2
        pos,neg = menu.index(target),menu.index("No" if field=="vis" else NONE)
        yield dict(arm=name,field=field,group=r["group_id"],panel=r["source_panel"],
                   product=r["category"],camera=r["camera"],visibility=r["visibility"],
                   mask_pixels=r["mask_pixels"],pairs=counts[i],truth=target,
                   first_forward=original[0],first_reverse=reverse[0],
                   both_first_correct=original[0]==reverse[0]==target,
                   gap_vs_empty=max(np.delete(z,neg))-z[neg],
                   specific_margin=None if field=="vis" or pos==neg else z[pos]-max(np.delete(z,[pos,neg])))


def tables(rows,answers,contrasts,draws,seed):
    arms = list(answers)
    validate_pairs(contrasts,arms)
    report = defaultdict(list)
    for field in FIELDS:
        pairs,groups = edges(rows,field)
        values = []
        for arm in arms:
            m,details = metrics(rows,pairs,field,answers[arm])
            values.append(np.column_stack(list(m.values())))
            report["views"].extend(views(rows,answers[arm],arm,field,pairs))
            for h,(i,j) in enumerate(pairs):
                a,b = rows[i],rows[j]
                report["edges"].append(dict(arm=arm,field=field,left=a["group_id"],right=b["group_id"],
                    product=a["category"],camera=a["camera"],support=a["support_view_ids"][0],
                    panel_left=a["source_panel"],panel_right=b["source_panel"],
                    truth_left=truth(a,field),truth_right=truth(b,field),
                    **{k:v[h] for k,v in details.items()},gap=m["gap"][h],direction=m["direction"][h]))
        all_data = np.stack(values,axis=-1)
        for n,(tag,ix) in enumerate(groups.items()):
            part = pairs[ix]
            counts = Counter(part.ravel())
            products = {rows[i]["category"] for i in counts}
            info = dict(field=field,subset=tag,products=len(products))
            report["coverage"].append(dict(**info,n=len(ix),groups=len(counts),max_degree=max(counts.values()),
                cells=len({(rows[i]["category"],rows[i]["camera"]) for i in counts}),
                semantics=len({tuple(sorted((truth(rows[i],field),truth(rows[j],field)))) for i,j in part})))
            summarize(rows,part,all_data[ix],arms,contrasts,draws,seed+100*FIELDS.index(field)+n,
                      dict(**info,metrics=list(m)),report)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",type=Path,nargs="+",required=True)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--shot",type=int,choices=[1],default=1)
    cli.add_argument("--pair",nargs=3,action="append",default=[])
    cli.add_argument("--seed",type=int,default=20261228)
    cli.add_argument("--bootstrap",type=int,default=2000)
    a = cli.parse_args()
    check(a.bootstrap>0 and a.seed>=0,"bootstrap parameters")
    rows,answers,meta = collect(a.root,a.runs)
    report = tables(rows,answers,a.pair,a.bootstrap,a.seed)
    costs = {a["arm"]: (a["kq"],a["kr"]) for a in meta["arms"]}
    for record in report.get("paired",[]):
        l,r = (costs[record[k]] for k in ("base_arm","arm"))
        record.update(base_kq=l[0],kq=r[0],kr=r[1],same_budget=l==r)
    for record in report["arm"]:
        record.update(kq=costs[record["arm"]][0],kr=costs[record["arm"]][1])
    a.out.mkdir()
    outputs = {}
    for name,records in report.items():
        path = a.out/(name+".csv")
        with path.open("x",newline="",encoding="utf8") as f:
            writer = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        outputs[path.name] = cs.digest(path)
    summary = dict(**meta,panel=dict(groups=len(rows),names=PANELS,shot=1,orders=2),
                   pairs=a.pair,outputs=outputs,seed=a.seed,bootstrap=a.bootstrap,argv=sys.argv)
    with (a.out/"summary.json").open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
