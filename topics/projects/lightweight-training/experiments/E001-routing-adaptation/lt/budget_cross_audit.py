"""O4: separate training, deployment, matching and option-order effects on the same views."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import conditional_auc as ca
from .control_score import digest, read, stable
from .score_io import NONE, QUADS, check
from .swap_brief import EXP, index, load_score, receipt

PLAN = EXP/"configs/o4.json"
ARMS = list(ca.GRID)
ORDER = [ARMS.index(f"o4q{d}_{family}{t}") for family in "mp" for t in (16,64) for d in (16,64)]
NAMES = ("t16d16","t16d64","t64d16","t64d64","diagonal","train","deploy","match")
FAMILIES = ("mlp","map","map_minus_mlp")


def factorial(values):
    """Final axis in ca.GRID order. Positive shifts mean higher values at 16, including false alarms."""
    values = np.asarray(values, float)
    y = values[...,ORDER].reshape(*values.shape[:-1],2,4)
    y = np.concatenate((y, y[...,1:,:]-y[...,:1,:]), axis=-2)
    a,b,c,d = np.moveaxis(y,-1,0)
    effects = np.stack((a-d, (a+b-c-d)/2, (a+c-b-d)/2, (a+d-b-c)/2), axis=-1)
    return np.concatenate((y,effects), axis=-1)


def draws(values, products, count, seed, other=None):
    """Matched edges travel once per sampled product. A free cross multiplies endpoint counts."""
    labels = np.unique(products if other is None else np.concatenate((products,other)))
    n = len(labels)
    x = np.searchsorted(labels, products)
    cells = x if other is None else n*x+np.searchsorted(labels,other)
    ids, inverse, size = np.unique(cells, return_inverse=True, return_counts=True)
    data = np.stack(list(values.values()), axis=1).astype(float).reshape(len(x),-1)
    totals = np.zeros((len(ids),data.shape[1]))
    np.add.at(totals, inverse, data)
    w = ca.draws(labels, count if n>1 else 0, seed)
    w = w[:,ids] if other is None else w[:,ids//n]*w[:,ids%n]
    den = w @ size
    ok = den>0
    return ((w[ok] @ totals) / den[ok,None]).reshape(-1,len(values),len(ARMS))


def summarize(panel, state, scope, values, products, count, seed, other=None):
    points = factorial(draws(values,products,count,seed,other))
    valid = len(points)-1
    bounds = np.percentile(points[1:,...,4:], [2.5,97.5], axis=0) if valid else None
    groups = len(set(products) | (set(other) if other is not None else set()))
    for i,(metric,raw) in enumerate(values.items()):
        change = factorial(raw)[...,4]
        for j,name in enumerate(FAMILIES):
            row = dict(panel=panel,state=state,scope=scope,metric=metric,family=name,
                       n=len(products),products=groups,valid=valid,
                       **dict(zip(NAMES,points[0,i,j])),
                       up=int((change[:,j]>0).sum()),down=int((change[:,j]<0).sum()))
            for k,effect in enumerate(NAMES[4:]):
                row[effect+"_lo"],row[effect+"_hi"] = bounds[:,i,j,k] if valid else (None,None)
            yield row


def selected(short, long):
    """Map exposes the selected wide scores. Reconstruct the nested top 16, including ties."""
    def scores(s,k):
        idx, vals = s["idx"], s["meta"]["selected_wide"]
        check(len(idx)==len(vals)==k and idx==sorted(set(idx)) and min(idx)>=0 and max(idx)<256
              and np.isfinite(vals).all() and s["sources"]==[[i] for i in idx], "wide raster")
        return dict(zip(idx,vals))
    small,large = scores(short,16), scores(long,64)
    ranked = sorted(large, key=large.get, reverse=True)
    check(small=={i:large[i] for i in ranked[:16]}, "not the nested wide top 16")
    def quadrant(i):
        return 2*(i>=128)+(i%16>=8)
    def counts(s):
        return np.bincount([quadrant(i) for i in s],minlength=4).tolist()
    return quadrant(ranked[0]), counts(small), counts(large), large[ranked[15]]==large[ranked[16]]


def load(root, dirs):
    plan = read(PLAN)
    jobs = {j["adapter"]:{**plan["common"],**j} for j in plan["jobs"]}
    for job in jobs.values():
        job["parents"] = list(dict.fromkeys(job["parents"]+[Path(job["init"]).parent.name]))
    receipts = []
    for d in dirs:
        check(d.resolve()==root/"runs"/d.name, "evaluation path")
        c,_,info = receipt(d,"eval")
        ad = ca.validate(c)
        check(all(c[k]==v for k,v in jobs[ad].items()) and c["label"]==info["label"]
              and list(c["manifests"])==[str(root/"manifests"/(n+".jsonl")) for n in ca.PANELS],
              "not the O4 plan")
        receipts.append(info)
    panels,pred,meta = ca.inputs(root/"manifests",dirs)
    maps = {}
    for d,run in zip(dirs,meta["runs"],strict=True):
        k,code = ca.GRID[run["adapter"]]
        if code.startswith("p"):
            with gzip.open(d/"layouts.jsonl.gz") as stream:
                for line in stream:
                    obj = json.loads(line)
                    slot = obj["slots"][-1]
                    sig = {key:slot[key] for key in ("idx","sources","meta","extra_sha256")}
                    stable(maps,(obj["view_id"],k),sig,"map payload across training budgets")
    selection = {v["view_id"]:selected(maps[v["view_id"],16],maps[v["view_id"],64])
                 for dev in ca.DEVS for v in panels[dev]}
    return panels,pred,selection,dict(**meta, receipts=receipts, plan=digest(PLAN))


def location(q, a, b):
    """First symbol and tie-robust semantic contrasts. Columns in the reversed menu are re-indexed."""
    truth = q["semantic_answer"]
    scores = [dict(zip(p["option_order"],p["logits"],strict=True)) for p in (a,b)]
    got = [p["option_order"][q["letters"].index(p["pred"])] if p["pred"] in q["letters"] else None
           for p in (a,b)]
    out = dict(loc_named=sum(g in QUADS for g in got)/2)
    if truth != NONE:
        mean = {k:(scores[0][k]+scores[1][k])/2 for k in QUADS}
        gap = mean[truth]-max(v for k,v in mean.items() if k!=truth)
        specific = all(s[truth]>max(s[k] for k in QUADS if k!=truth) for s in scores)
        out.update(loc_first=got.count(truth)/2, loc_both=got.count(truth)==2,
                   loc_original=got[0]==truth, loc_reverse=got[1]==truth,
                   loc_unique=gap>0, loc_margin=gap, loc_both_unique=specific,
                   loc_minus_blank=mean[truth]-(scores[0][NONE]+scores[1][NONE])/2)
    return out


def images(panels, pred, selection):
    rows,m,yes,invalid = ca.aligned(panels,pred)
    check(list(pred)==ARMS and len(rows)==581, "O4 grid order or population")
    loc = []
    for name in ca.DEVS:
        reverse = {r["view_id"]: r for r in panels[name+"_rev"]}
        for v in panels[name]:
            vid = v["view_id"]
            q,b = (r["questions"]["loc"] for r in (v,reverse[vid]))
            peak,small,large,tie = selection[vid]
            target = q["semantic_answer"]
            row = rows[len(loc)]
            check(row["group"]==v["group_id"],"location join")
            row.update(peak=peak,cut_tie=tie,q16=small,q64=large,target=target)
            if target in QUADS:
                j = tuple(QUADS).index(target)
                row.update(peak_hit=peak==j,share_shift=small[j]/16-large[j]/64)
            loc.append([location(q,p[q["question_id"]],p[b["question_id"]]) for p in pred.values()])
    attrs = {k:np.array([[v.get(k,np.nan) for v in arm] for arm in loc])
             for k in sorted(set().union(*(lst[0].keys() for lst in loc)))}
    return rows,m,yes,invalid,attrs


def ranking(m, first, yes, invalid, i, j, matched):
    """Compare two actual menus and the as-presented menu. No fitted decision threshold."""
    mean,tilt = m.mean(-1), (m[...,0]-m[...,1])/2
    gap = mean[i]-mean[j]
    op = first[i,None]!=first[j,None]
    # Original gap = semantic gap + c. Same-menu pairs cancel a constant letter bias.
    c = first[i,None]*tilt[i]-first[j,None]*tilt[j]
    d = m[i]-m[j]
    def rank(z):
        return (z>0)+.5*(z==0)
    shift = rank(gap+c)-rank(gap)
    out = dict(auc=rank(gap), original_auc=rank(gap+c), reverse_auc=rank(gap-c),
               same_cost=shift*(~op), opposite_cost=shift*op,
               A_auc=rank(d[...,0]), B_auc=rank(d[...,1]))
    if matched:
        robust = gap-np.abs(tilt[i]-tilt[j])
        both = (yes[i]==1)&(yes[j]==0)&(invalid[j]==0)&(invalid[i]==0)
        out.update(gap=gap,robust_gap=robust,both_strict=robust>0,tied=gap==0,
                   both_zero=(mean[i]>0)&(mean[j]<0),both_first=both.all(-1),
                   positive_mean=mean[i],negative_mean=mean[j])
    return out


def transitions(panel, state, scores, products, i, j, yes, invalid):
    """Auditable matched diagonal transitions. Keep every reuse of each endpoint together."""
    for family,offset in (("mlp",0),("map",4)):
        new,old = ORDER[offset],ORDER[offset+3]
        both = scores["both_first"]
        lost = both[:,old] & ~both[:,new]
        pos_error = ~((yes[i,new]==1) & (invalid[i,new]==0)).all(1)
        neg_error = ~((yes[j,new]==0) & (invalid[j,new]==0)).all(1)
        check(np.array_equal(pos_error|neg_error,~both[:,new]),"pair decision")
        r = dict(panel=panel,state=state,family=family,pairs=len(i),old=int(both[:,old].sum()),
                 new=int(both[:,new].sum()),rescued=int((~both[:,old]&both[:,new]).sum()),
                 lost=int(lost.sum()),lost_pos=int((lost&~neg_error).sum()),
                 lost_neg=int((lost&~pos_error).sum()),lost_both=int((lost&pos_error&neg_error).sum()),
                 lost_products=len(set(products[i[lost]])),lost_left=len(set(i[lost])),lost_right=len(set(j[lost])))
        for name,x in (("left",i),("right",j)):
            _,ids,size = np.unique(x,return_inverse=True,return_counts=True)
            for metric in ("auc","gap","both_first"):
                diff = scores[metric][:,new].astype(float)-scores[metric][:,old]
                r[name+"_"+metric] = (np.bincount(ids,weights=diff)/size).mean()
        yield r


def transfer(products, data):
    """Panel-level differences on the intersection of eligible products, without cross-panel pairs."""
    return {p:{k:x[products==p].mean(0) for k,x in data.items()} for p in sorted(set(products))}


def analyze(data,count,seed):
    rows,m,yes,invalid,attrs = data
    products = np.array([r["product"] for r in rows])
    first = np.array([1 if r["first"]=="Yes" else -1 for r in rows])
    mu, beta = m.mean(-1),(m[...,0]-m[...,1])/2
    point = dict(margin=mu, tilt=beta, abs_tilt=abs(beta), first_alarm=yes.mean(-1),
                 both_alarm=yes.all(-1), yes_A_minus_B=yes[...,0]-yes[...,1],
                 answer_flip=(yes[...,0]!=yes[...,1]) & ~invalid.any(-1),
                 mean_alarm=mu>0, invalid=invalid.mean(-1), **attrs)
    tables = dict(estimates=[],transfer=[],coverage=[],transitions=[],geometry=rows)
    common = {}
    for panel in ca.DEVS:
        def pick(state):
            return np.array([i for i,r in enumerate(rows) if r["panel"]==panel and
                             (r["visibility"]==state or state=="negative" and r["visibility"]!="visible")])
        pos = pick("visible")
        for state in ("visible","normal","invisible"):
            idx = pick(state)
            values = {k:x[idx] for k,x in point.items() if state=="visible" or k not in attrs or k=="loc_named"}
            tables["estimates"].extend(summarize(panel,state,"image",values,products[idx],count,seed))
            common[panel,state,"image"] = transfer(products[idx],values)
        for subset,flag in (("peak_true",lambda r:r["peak_hit"]),("peak_wrong",lambda r:not r["peak_hit"]),
                            ("share_up",lambda r:r["share_shift"]>0),("share_not_up",lambda r:r["share_shift"]<=0)):
            idx = [i for i in pos if flag(rows[i])]
            if idx:
                values = {k:point[k][idx] for k in ("margin","first_alarm","loc_both","loc_margin",
                                                   "loc_unique","loc_both_unique","loc_minus_blank")}
                tables["estimates"].extend(summarize(panel,"visible",subset,values,products[idx],count,seed))
        for state in ("normal","invisible","negative"):
            neg = pick(state)
            _,mask,meta = ca.coverage(rows,pos,neg)
            tables["coverage"].append(dict(panel=panel,state=state,**meta))
            for scope in ("cell","all"):
                i,j = np.nonzero(mask if scope=="cell" else np.ones_like(mask))
                if not len(i):
                    continue
                i,j = pos[i],neg[j]
                scores = ranking(m,first,yes,invalid,i,j,scope=="cell")
                if scope=="cell":
                    common[panel,state,scope] = transfer(products[i],scores)
                    tables["transitions"].extend(transitions(panel,state,scores,products,i,j,yes,invalid))
                tables["estimates"].extend(summarize(panel,state,scope,scores,products[i],count,seed,
                                                     products[j] if scope=="all" else None))
    for (panel,state,scope),new in common.items():
        if panel!="dev3a":
            continue
        for old in ("dev1","dev2"):
            seen = common.get((old,state,scope),{})
            keep = sorted(set(new)&set(seen))
            if keep:
                metrics = ("auc","gap","both_first") if scope=="cell" else (
                    ("first_alarm","loc_both","loc_margin") if state=="visible" else ("first_alarm",))
                diffs = {k:np.stack([new[p][k]-seen[p][k] for p in keep]) for k in metrics}
                for entry in summarize(panel+"-"+old,state,scope,diffs,keep,count,seed):
                    tables["transfer"].append(dict(entry,common_products="|".join(keep)))
    return tables


def crosscheck(d,dirs,table):
    conditional,arms,source = load_score(d,{})
    check(conditional and {v["run"] for v in arms.values()}=={p.name for p in dirs}, "SC-O4 parents")
    previous = index(d/"score/arm.csv","panel","left","right","metric")
    names = dict(image=dict(first_alarm="first_alarm",both_alarm="first_both_alarm",mean_alarm="mean_alarm"),
                 all=dict(auc="all_auc"),cell=dict(auc="cell_auc",A_auc="cell_yes_A",B_auc="cell_yes_B",
                                                   both_strict="cell_both_strict"))
    verified = 0
    for r in table:
        scope,name = r["scope"],r["metric"]
        if name not in names.get(scope,{}) or r["family"]=="map_minus_mlp":
            continue
        left,right = (r["state"],"") if scope=="image" else ("visible",r["state"])
        key = (r["panel"],left,right,names[scope][name])
        start = 0 if r["family"]=="mlp" else 4
        for i,x in enumerate(NAMES[:4]):
            ref = previous[ARMS[ORDER[start+i]]][key]
            check(abs(r[x]-float(ref["value"]))<1e-12,"SC-O4 disagreement")
            verified += 1
    check(verified==576,"SC-O4 coverage")
    return dict(source,checked=verified)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",nargs=8,type=Path,required=True)
    cli.add_argument("--conditional",type=Path)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    a=cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(a.bootstrap>0 and a.seed>=0,"resampling")
    if a.out:
        check(a.out.resolve().parent==root/"scores" and not a.out.exists(),"fresh scores directory")
    panels,pred,selection,meta = load(root,a.runs)
    tables = analyze(images(panels,pred,selection),a.bootstrap,a.seed)
    if a.conditional:
        check(a.conditional.resolve()==root/"runs"/a.conditional.name,"SC-O4 path")
        meta["conditional"] = crosscheck(a.conditional,a.runs,tables["estimates"])
    result = dict(**meta, code=digest(Path(__file__)), argv=sys.argv[1:], bootstrap=a.bootstrap,
                  seed=a.seed, outputs={})
    if not a.out:
        print(json.dumps(dict(result,tables=tables), allow_nan=False,sort_keys=True))
        return
    a.out.mkdir()
    for name,table in tables.items():
        file = a.out/(name+".csv")
        with file.open("x",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in table for k in r)),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        result["outputs"][file.name] = digest(file)
    f = a.out/"summary.json"
    f.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    print(f,digest(f))


if __name__=="__main__":
    main()
