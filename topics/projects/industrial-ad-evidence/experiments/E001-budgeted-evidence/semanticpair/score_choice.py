"""C12. Score after coordinates and answers are stored. A tie retains the incumbent."""
from itertools import product
import numpy as np
from common import save,PRODUCTS,EXPAND,expired,parent_file,read_jsonl
from evidence.verify import load_map,mask_cells
from semanticpair.choice import candidates,primary_order,gaps,decode,WORDS,CODES,pick
from semanticpair.listing import definitions
from scorecard import parents,read,metric,dump_metrics,table

P = PRODUCTS+EXPAND
SCOPE = ("all","tiny","weak","strong","close","disagree","agree","first","second","weak_disagree","hard","normal")
DIRECT = ("b16.top2","b20.top2","b20.mean")
MAIN = "defective.single"


def collect(source):
    info = read(source)
    assert info["protocol"]["questions"]==definitions(WORDS,CODES)
    index = {r["id"]:r for r in read_jsonl(parent_file(source,"predictions.jsonl"))}
    assert len(index)==506
    records = []
    boundaries = []
    for p,h01 in zip(P,info["sources"],strict=True):
        expired()
        product_name,side,rows,h,g,names,maps = load_map(h01)
        assert p==product_name and side==392
        d = {k:maps[:,names.index(f"{k}.raw.eight")] for k in (16,20)}
        cut = max(float(d[16][i,candidates(d[16][i])[0]].astype(float).mean()) for i in range(g["nfit"]))
        assert g["nfit"]==16
        loc = {}
        methods = {}
        membership = {}
        for i in range(16,len(rows)):
            r = rows[i]
            assert r["role"]=="dev"
            uid = r["id"]
            v = index.pop(uid)
            assert (v["product"],v["order"])==(p,primary_order(uid))
            win = candidates(d[16][i])
            assert v["win"]==win.tolist()
            for k in (16,20):
                assert v["direct"][str(k)]==gaps(d[k][i],win)
            raw = {int(o):x for o,x in v["raw"].items()}
            out = decode(raw,v["order"],info["protocol"]["labels"])
            assert out==v["obs"]
            a,b = d[16][i,win].astype(float).mean(1)
            assert a>=b
            allscores = {"first":1.,"second":-1.,"hash":float(v["order"]),
                         "b16.top2":v["direct"]["16"]["top2"],"b20.top2":v["direct"]["20"]["top2"],
                         "b20.mean":v["direct"]["20"]["mean"],**out}
            selected = {key:win[pick(gap)] for key,gap in allscores.items()}
            selected["b20.free"] = candidates(d[20][i])[0]
            loc[uid] = selected
            methods[uid] = allscores
            membership[uid] = dict(peak=a,runner=b,weak=int(a<=cut),close=int(b>=.9*a),
                disagree=int(allscores["b20.top2"]<0),order=v["order"])
        # Selections and subgroups have all been reconstructed before testing masks.
        pos = [rows[j] for j in g["pos"]]
        counts = mask_cells(pos,14)
        mask_at = {r["id"]:j for j,r in enumerate(pos)}
        boundaries.append(dict(product=p,n_dev=len(loc),n_pos=len(pos),normal_peak_max=cut,
            weak=sum(r["weak"] for r in membership.values()),close=sum(r["close"] for r in membership.values()),
            disagree=sum(r["disagree"] for r in membership.values())))
        for uid,scores in methods.items():
            m = mask_at.get(uid)
            v = membership[uid]
            fields = dict(product=p,id=uid,label=int(m is not None),tiny=0 if m is None else int(pos[m]["tiny"]),**v)
            if m is not None:
                u = [int(counts[m,loc[uid][k]].sum()>0) for k in ("first","second")]
                fields.update(h0=u[0],h1=u[1],hard=(u[0]^u[1]))
            for arm,indices in loc[uid].items():
                score = scores.get(arm)
                r = dict(**fields,arm=arm,score=score,cell=int(indices[0]),tie=int(score==0),
                         changed=int(not np.array_equal(indices,loc[uid]["first"])))
                if m is not None:
                    overlap = counts[:,indices].sum(1)
                    hit = int(overlap[m]>0)
                    r.update(hit=hit,covered=overlap[m]/counts[m].sum(),
                        other=(int((overlap>0).sum())-hit)/(len(pos)-1))
                records.append(r)
    assert not index
    return records,boundaries


def scopes(r):
    if not r["label"]:
        return ("normal",)
    z = ["all","weak" if r["weak"] else "strong","disagree" if r["disagree"] else "agree",
         "first" if r["order"]==1 else "second"]
    if r["weak"] and r["disagree"]:
        z.append("weak_disagree")
    return z+[k for k in ("tiny","close","hard") if r[k]]


def reduce(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["arm"],[]).append(r)
    by_scope = {}
    for j,r in enumerate(groups["first"]):
        for s in scopes(r):
            for p in ("all",r["product"]):
                by_scope.setdefault((s,p),[]).append(j)
    panel=[]
    joint=[]
    for (s,p),ix in by_scope.items():
        n=len(ix)
        if p!="all" and s not in ("all","tiny","normal","disagree"):
            continue
        header=dict(scope=s,product=p,n=n)
        if p=="all" and s!="normal":
            names=np.array([groups["first"][j]["product"] for j in ix])
            rng=np.random.default_rng(3212)
            z=np.hstack([rng.choice(np.flatnonzero(names==name),(4096,int((names==name).sum())))
                         for name in P if (names==name).any()])
        else:
            z=None
        for arm,data in groups.items():
            assert all(data[j]["id"]==groups["first"][j]["id"] for j in ix)
            def x(field,m=arm):
                return np.array([groups[m][j][field] for j in ix])
            row=dict(**header,arm=arm,changed=int(x("changed").sum()),ties=int(x("tie").sum()))
            if s!="normal":
                h = x("hit")
                a,b = x("h0"),x("h1")
                u = h-a
                row.update(hit=int(h.sum()),gain=int((u>0).sum()),lost=int((u<0).sum()),delta=int(u.sum()),
                    other=float(x("other").sum()),all_coverage=x("covered").mean(),first_only=int((a>b).sum()),
                    second_only=int((a<b).sum()),both=int((a*b).sum()),neither=int(((a+b)==0).sum()))
                if arm!="b20.free":
                    assert np.array_equal(h,np.where(x("changed"),b,a))
                if z is not None:
                    row["lo"],row["hi"] = np.quantile(u[z].sum(1),[.025,.975])
                if arm in ("first","b20.top2","b20.mean","b20.free",MAIN,"defective.swap","quality.single"):
                    for lang in (MAIN,"defective.swap","quality.single"):
                        d = x("hit",lang)-h
                        add = dict(**header,base=arm,reader=lang,both=int((h*x("hit",lang)).sum()),
                            only_reader=int((d>0).sum()),only_base=int((d<0).sum()),neither=int(((h+x("hit",lang))==0).sum()))
                        if z is not None:
                            add["lo"],add["hi"] = np.quantile(d[z].sum(1),[.025,.975])
                        joint.append(add)
            panel.append(row)
    return panel,joint


def main():
    source = parents()[0]
    rows,thresholds=collect(source)
    panel,joint = reduce(rows)
    for scope,n in (("all",275),("tiny",213),("normal",231)):
        assert next(r["n"] for r in panel if r["product"]=="all" and r["scope"]==scope)==n
    table("items.csv",rows)
    table("panel.csv",panel)
    table("joint.csv",joint)
    table("thresholds.csv",thresholds)
    base = [r for r in panel if r["product"]=="all" and r["scope"]=="all"]
    dump_metrics([metric("C12","dev",r["arm"],"window_hit",r["hit"],"items","panel.csv") for r in base])
    save("summary.json",dict(source=source,rows=len(rows),arms=[r["arm"] for r in base],
         counts=thresholds,primary=next(r for r in base if r["arm"]==MAIN),
         definition="Each arm delivers one 2x2 merged-cell window. Ties retain b16 first. Use all other positive masks in same product for chance."))
if __name__=="__main__":
    main()
