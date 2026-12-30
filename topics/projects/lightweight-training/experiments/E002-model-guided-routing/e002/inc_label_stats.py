"""J8. Which half of a two-image prompt supports discrimination between defect labels?

One natural menu per product/camera and its cyclic rotation. All queries
see only their own features. Pairs, alternatives, and the other workpiece
are used here for offline analysis only. All paired bootstrap draws move
whole products across all variants and both models, including shared images.
"""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .config import digest
from .inc_account import table
from .inc_qs import CODES, NONE
from .inc_stats import bootstrap
from .runlog import write_json


ARMS = ("DD", "SD", "DS", "SS")
MODELS = ("ad", "qwen")
MENU = ("base", "shift")
EPS = 1e-9
ROLE = ("V","N")
CELL = ("pair_id","product","camera","bin","code","batch")
READ = ("actual","invalid","correct","library_changed","bf16_tie","rank1","forced_tie")
TESTS = ("both", "sum_win", "sum_tie", "separate", "normal_both", "corrected_both",
         "specific_lift", "both_correct", "both_rank1", "both_concrete")
DIFF = {
    "DD-SS": (1,0,0,-1),
    "support": (.5,-.5,.5,-.5),
    "query": (.5,.5,-.5,-.5),
    "support_x_query": (1,-1,-1,1),
    "support_given_short_query": (0,0,1,-1),
    "query_given_short_support": (0,1,0,-1),
}


def signed_pair(s, a, b):
    """Four rows VA,VB,NA,NB, eight concrete scores. Positive favors correct labels."""
    i,j = CODES.index(a), CODES.index(b)
    assert i!=j and s.shape==(4,8) and np.isfinite(s).all()
    background = np.delete(s, (i,j), axis=1).mean(axis=1)
    first = s[:,i]-background
    second = s[:,j]-background
    gap = first-second
    u,v = first[0]-first[1], second[1]-second[0]
    un,vn = first[2]-first[3], second[3]-second[2]
    assert abs(u+v-(gap[0]-gap[1]))<EPS and abs(un+vn-gap[2]+gap[3])<EPS
    return dict(u=u,v=v,un=un,vn=vn,
                both=int(min(u,v)>EPS), sum_win=int(u+v>EPS), sum_tie=int(abs(u+v)<=EPS),
                separate=int(min(gap[0],-gap[1])>EPS),
                normal_both=int(min(un,vn)>EPS), corrected_both=int(min(u-un,v-vn)>EPS),
                specific_lift=int(min(first[0]-first[2],second[1]-second[3],
                                      gap[0]-gap[2],gap[3]-gap[1])>EPS))


def get_weights(edges):
    """Return product indices and per-edge fractional weight within product.

    Equalize valid cameras within product, valid images within camera, then
    incident edges per image. Images with no eligible partner do not contribute.
    """
    prod = sorted(set(e["product"] for e in edges))
    cams,images = defaultdict(set),defaultdict(set)
    degree = Counter()
    for e in edges:
        key = e["product"],e["camera"]
        cams[key[0]].add(key)
        for i in (e["left"],e["right"]):
            images[key].add(i)
            degree[i]+=1
    inv = np.array([prod.index(e["product"]) for e in edges])
    w = np.zeros(len(inv))
    for j,e in enumerate(edges):
        key = e["product"],e["camera"]
        w[j] = sum(1/degree[e[k]] for k in ("left","right"))/len(cams[key[0]])/len(images[key])
    assert np.allclose(np.bincount(inv, weights=w),1)
    return prod,inv,w


def load(root):
    a = root/"summary/label-grid/audit.json"
    f = a.with_name("cases.csv")
    b = json.loads(a.read_bytes())
    assert digest(f)==b["sha"][f.name]
    hashes = {str(a):digest(a), str(f):digest(f)}
    data,items,menu = {},{},{}
    with f.open() as stream:
        for row in csv.DictReader(stream):
            pid,role = row["pair_id"],row["role"]
            z = {k:row[k] for k in CELL}
            assert items.setdefault(pid,z)==z
            key = row["model"],row["arm"],row["menu"],pid,role
            assert key not in data
            assert row["truth"] == (z["code"] if role=="V" else NONE)
            assert int(row["correct"])==int(row["actual"]==row["truth"])
            mk = z["product"],z["camera"]
            assert menu.setdefault(mk,row["menu_pair_id"])==row["menu_pair_id"]
            raw = np.array([float(row["logp_"+k]) for k in CODES])
            assert np.isfinite(raw).all() and abs(np.exp(raw).sum()-1)<1e-5
            j = CODES.index(z["code"])
            assert int(row["rank1"])==int(raw[j]>max(np.delete(raw,j)))
            data[key] = dict(row, p=raw)
    assert len(items)==360 and len(menu)==90 and len(data)==11520
    by=defaultdict(list)
    for i,z in sorted(items.items()):
        by[z["product"],z["camera"]].append(i)
    assert all(len(v)==4 and v[0]==menu[k] for k,v in by.items())
    return data,items,by,hashes

def binary_filter(root, hashes):
    """A post hoc slice. Reuse original SS binary predictions with a fixed positive mask."""
    yes = {}
    for model,folder,arm in (("ad","ablate","ad-h24-nocmp"),("qwen","x1","late24.avg64")):
        audit = root/f"summary/{folder}/audit.json"
        f = audit.with_name("cases.csv")
        assert digest(f)==json.loads(audit.read_bytes())["sha"]["cases.csv"]
        hashes.update({str(audit):digest(audit),str(f):digest(f)})
        with f.open() as stream:
            rows = [z for z in csv.DictReader(stream) if z["arm"]==arm]
        assert len(rows)==360
        yes[model] = {z["pair_id"] for z in rows if z["V_binary_pred"]=="Yes"}
    return yes["qwen"]&yes["ad"]


def graph(items, by, yes):
    edges = []
    for (product,camera),ids in sorted(by.items()):
        for i,j in combinations(ids,2):
            x,y = items[i],items[j]
            a,b = x["code"],y["code"]
            if a==b:
                continue
            edges.append(dict(left=i,right=j,product=product,camera=camera,A=a,B=b,
                         equal_bin=int(x["bin"]==y["bin"]), cross_batch=int(x["batch"]!=y["batch"]),
                         no_QS_ZW=int({a,b}!={"QS","ZW"}), no_QS=int("QS" not in (a,b)),
                         both_yes=int(i in yes and j in yes)))
    assert len(edges)==355 and sum(e["equal_bin"] for e in edges)==156
    assert sum(e["cross_batch"] for e in edges)==238 and sum(e["both_yes"] for e in edges)==119
    return edges


def evaluate(data, edges, model, arm, menu):
    scores = []
    for e in edges:
        rows = [data[model,arm,menu,e[s],k] for k in ROLE for s in ("left","right")]
        z = signed_pair(np.stack([r["p"] for r in rows]),e["A"],e["B"])
        z.update(both_correct=int(all(int(r["correct"]) for r in rows[:2])),
                 both_rank1=int(all(int(r["rank1"]) for r in rows[:2])),
                 both_concrete=int(all(r["actual"] in CODES for r in rows[:2])))
        scores.append(dict(model=model,arm=arm,menu=menu,**e,**z))
    return scores


def by_image(data, model, arm, menu, role, ids):
    group = [data[model,arm,menu,i,role] for i in ids]
    def flags(test):
        return sum(test(r) for r in group)
    return dict(model=model,arm=arm,menu=menu,role=role,n=len(group),
                specific=flags(lambda r:r["actual"] in CODES),none=flags(lambda r:r["actual"]==NONE),
                mean_gate=float(np.mean([float(r["gate"]) for r in group])),
                **{f:flags(lambda r: int(r[f])) for f in READ[1:]})


def readouts(model, arm, data, ids, img):
    for m in MENU:
        for side in ROLE:
            img.append(by_image(data,model,arm,m,side,ids))
    correct = []
    for i in ids:
        group = [data[model,arm,m,i,"V"] for m in MENU]
        correct.append([min(int(z[k]) for z in group) for k in ("correct","rank1")])
    img.append(dict(model=model,arm=arm,menu="joint",role="V",n=len(ids),
                    **dict(zip(("correct","rank1"),np.sum(correct,axis=0)))))


def factors(by, draws):
    """Compute matched model contrasts and both main effects without pooling edges."""
    co = {a:np.eye(4)[i] for i,a in enumerate(ARMS)}
    co.update(DIFF)
    for name,w in co.items():
        mu = {model:np.tensordot(w,by[model],axes=1) for model in MODELS}
        mu["ad-qwen"] = mu["ad"]-mu["qwen"]
        for model,x in mu.items():
            y = draws@x / x.shape[0]
            lo,hi = np.quantile(y[1:],[.025,.975],axis=0)
            for j,k in enumerate(TESTS):
                yield dict(model=model,contrast=name,metric=k,value=y[0,j],lo=lo[j],hi=hi[j],
                           positive=int((x[:,j]>EPS).sum()),negative=int((x[:,j]<-EPS).sum()),
                           products=len(x),draws=len(y)-1)


def run(root, out):
    assert not out.exists()
    data,items,by,hashes = load(root)
    edges = graph(items,by,binary_filter(root,hashes))
    detail,images,flips,values = [],[],[],{}
    for model in MODELS:
        for arm in ARMS:
            readouts(model, arm, data, sorted(items), images)
            for m in MENU:
                rows = evaluate(data,edges,model,arm,m)
                detail.extend(rows)
                values[model,arm,m] = np.array([[r[k] for k in TESTS] for r in rows])
            values[model,arm,"joint"] = np.minimum(*(values[model,arm,m] for m in MENU))
        for m in MENU:
            for arm in ARMS[1:]:
                for k in ("rank1","correct"):
                    for side in ROLE:
                        counts = Counter((int(data[model,"DD",m,i,side][k]),
                                          int(data[model,arm,m,i,side][k])) for i in items)
                        flips.append(dict(model=model,arm=arm,reference="DD",menu=m,role=side,
                                     metric=k,n=len(items),added=counts[0,1],dropped=counts[1,0],
                                     retained=counts[1,1],neither=counts[0,0]))
    rates,per,ci = [],[],[]
    for name in ("all","equal_bin","no_QS_ZW","no_QS","both_yes"):
        idx = [j for j,e in enumerate(edges) if name=="all" or e[name]]
        subset = [edges[j] for j in idx]
        products,inv,w = get_weights(subset)
        count = len(products)
        n_img = len({e[k] for e in subset for k in ("left","right")})
        n_views = len({(e["product"],e["camera"]) for e in subset})
        if name=="all":
            assert (count,n_img,n_views)==(18,332,83)
        draws = bootstrap(count,4000,42)
        for menu in (*MENU,"joint"):
            sample = {}
            for model in MODELS:
                results = []
                for arm in ARMS:
                    t = values[model,arm,menu][idx]
                    byprod = np.stack([np.bincount(inv,w*col) for col in t.T],axis=1)
                    results.append(byprod)
                    key = dict(subset=name,menu=menu,model=model,arm=arm)
                    for j,k in enumerate(TESTS):
                        rates.append(dict(**key,metric=k,n=len(t),n_img=n_img,n_camera=n_views,products=count,
                                          count=t[:,j].sum(),raw=t[:,j].mean(),weighted=byprod[:,j].mean()))
                    if name=="all":
                        for c,category in enumerate(products):
                            per.append(dict(**key,product=category,n=int((inv==c).sum()),
                                            **dict(zip(TESTS,byprod[c]))))
                sample[model] = results
            ci.extend(dict(subset=name,menu=menu,**z) for z in factors(sample,draws))
    out.mkdir()
    for name, rows in (("score",detail),("images",images),("flips",flips),("product",per),
                       ("main",rates),("factor",ci)):
        table(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(source=str(root),code=digest(__file__),inputs=hashes,
        units=len(items),groups=len(edges),endpoint="both, joint: neither direction may fail on either menu",
        weighting="product > camera > image > incident edges. Bootstrap intact products, 4000, 42.",
        note="No defect or paired item information at inference. All alternative labels and pairings "
             "are used only here. Negatives take the paired visible label. both_yes and restricted "
             "subgroups are descriptive. sum_tie joint denotes tied in both menus. No cross-model logit subtraction.",
        sha={p.name:digest(p) for p in out.glob("*.csv")}))
    print(len(edges), "groups",len(ci),"estimates")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
