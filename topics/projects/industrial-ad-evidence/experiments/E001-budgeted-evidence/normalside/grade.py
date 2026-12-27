"""PE01c. Confirm the native model reads the probe before relating it to OF."""
from collections import defaultdict
from itertools import product
import numpy as np

from amend.anticipate import prompts as og_prompts
from amend.anticipate_score import combine
from amend.panel import SETS
from amend.read import CAP
from common import expired,save,read_jsonl,parent_file
from normalside.read import prompts
from scorecard import parents,read,table


def contrast(answers,y):
    """Compare groups of equal size. Never count a cross-product of real exemplars."""
    y = np.asarray(y)
    a,b = y==0,y==1
    assert a.sum()==b.sum()>0 and (a|b).all()
    z,p = (np.stack(col) for col in zip(*(combine(r,"where",1) for r in answers),strict=True))
    assert z.shape==p.shape==(len(y),2,2)
    v = (z[a].mean(0)-z[b].mean(0))/2
    native,mean = v.mean(1)
    hit = p==y[:,None,None]
    strong = hit.all(2)
    up = ~hit[:,0]&hit[:,1]
    down = hit[:,0]&~hit[:,1]
    common = (z[:,1]-z[:,0]).mean()
    return dict(full=native,mean=mean,delta=mean-native,shift=common,
        full_hit=hit[:,0].sum(),mean_hit=hit[:,1].sum(),gain=up.sum(),loss=down.sum(),
        full_both=strong[:,0].sum(),mean_both=strong[:,1].sum(),
        gain_both=(strong[:,1]&~strong[:,0]).sum(),loss_both=(strong[:,0]&~strong[:,1]).sum(),
        invalid=(p<0).sum(),tilt=up[a].sum()-down[a].sum()-up[b].sum()+down[b].sum(),
        first_order=v[1,0]-v[0,0],second_order=v[1,1]-v[0,1])


def aggregate(g):
    assert len(g)==8
    avg = ("full","mean","delta","shift","first_order","second_order")
    counts = ("full_hit","mean_hit","gain","loss","full_both","mean_both","gain_both","loss_both","invalid","tilt")
    return dict(**{k:np.mean([r[k] for r in g]) for k in avg},
        **{k:sum(r[k] for r in g) for k in counts},
        **{f"{k}_{a}":np.mean([r[k] for r in g if r["phase"]==a]) for k in ("full","mean","delta") for a in (0,1)},
        full_pos=sum(r["full"]>0 for r in g),mean_pos=sum(r["mean"]>0 for r in g),
        full_pair=sum(r["full_both"]==2 for r in g),mean_pair=sum(r["mean_both"]==2 for r in g))


def main():
    ids = parents()
    edit_id = read(ids[0])["inputs"][0]
    exp = read(edit_id)
    og, = read(exp["inputs"][0])["inputs"]
    baseline = read_jsonl(parent_file(og,"normals.jsonl"))
    key = read(og)
    slots = defaultdict(dict)
    errors,checks,repairs = [],[],0
    for axis,rid in zip("xy",ids,strict=True):
        qs = prompts(axis)
        h = read(rid)
        assert h["questions"]==qs and h["inputs"]==[edit_id] and h["axis"]==axis
        assert h["model"]=="3B" and h["tokens"]==key["tokens"] and h["cap"]==CAP
        checks += h["checks"]
        intended = [x for x in exp["records"] if x["axis"]==axis]
        for rec,e in zip(read_jsonl(parent_file(rid,"trace.jsonl")),intended,strict=True):
            expired()
            assert rec["edit"]==e and e["digest"]==rec["rgb"]
            errors.append(rec["round_error"])
            repairs += int(bool(rec["repair"]))
            i = e["i"]
            assert baseline[i]["source"]==e["source"]
            assert rec["arms"]["full"]["ids"]==list(range(196))
            assert rec["arms"]["mean"]["ids"]==[14*y+x for y,x in product(range(0,14,2),repeat=2)]
            for j,(c,q) in enumerate(qs.items()):
                orig = baseline[i]["responses"][c]
                tmp = dict(zip(og_prompts(c),orig["template"],strict=True))
                assert [tmp[k] for k in q]==rec["templates"][2*j:2*j+2]
                group = slots[i,c,e["kind"],e["phase"]]
                assert e["side"] not in group
                group[e["side"]] = {arm:v["by"][c] for arm,v in rec["arms"].items()}
    pairs = []
    for (i,c,kind,phase),ans in slots.items():
        s = baseline[i]["source"]
        pairs.append(dict(target=c,source=s,i=i,kind=kind,phase=phase,
                          **contrast([ans[0],ans[1]],[0,1])))
    assert len(pairs)==288
    results = []
    for c,s,k in product(SETS,SETS,("spot","light")):
        if SETS[c][0]!=SETS[s][0]:
            continue
        rows = [r for r in pairs if (r["target"],r["source"],r["kind"])==(c,s,k)]
        results.append(dict(target=c,source=s,kind=k,**aggregate(rows)))
    same = [r for r in results if r["target"]==r["source"]]
    table("pairs.csv",pairs)
    table("matrix.csv",results)
    table("same.csv",same)
    primary = [r for r in same if r["kind"]=="spot"]
    pos = sum(int(r["full_pos"]) for r in primary)
    count = sum(int(r["full"]>0) for r in primary)
    save("summary.json",dict(inputs=ids,n=len(errors),pairs=len(pairs),positive=pos,products=count,
         readable=pos>24 and count>=4,max_round=max(errors),repairs=repairs,checks=len(checks),
         match=sum(t["top_match"] for t in checks),max_error=max(t["pair"] for t in checks)))


if __name__=="__main__":
    main()
