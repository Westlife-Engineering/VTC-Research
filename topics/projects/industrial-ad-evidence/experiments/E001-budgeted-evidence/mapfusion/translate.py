"""DINO18b. Recover the source of the winning coordinates after a spatial shift.

Translate the low map on a periodic lattice. Always compare a position on
the unshifted high image with the low input position that supplied its
partner. The union of both is diagnostic and not a two-location measure.
"""
from itertools import product
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups,mask_cells
from mapfusion.pair import source,resize
from peakspace.peaks import select,get
from scale.score import alerts
from scorecard import read,parents,table,metric,dump_metrics
from smalltower.pairs import summarize,gate,cutoff_law


def shifts(n):
    yield "same",0,0
    for y,x in product(range(4),repeat=2):
        if y+x:
            yield f"q{y}{x}",round(y*n/4),round(x*n/4)
    for r in (1,2):
        for tag,y,x in (("l",0,-1),("r",0,1),("t",-1,0),("b",1,0)):
            yield tag+str(r),y*r,x*r


def backward(where,n,dy,dx):
    y,x = np.divmod(where,n)
    return ((y-dy)%n)*n + (x-dx)%n


def held_template(a,x):
    # Keep the current image's scalar score and use only the distribution
    # of normal-map shapes. Leave each fit image out of its own template.
    r = a[:16]-x[:16,None,None]
    u = r.mean(0)+x[:,None,None]
    u[:16] = (r.sum(0)-r)/15 + x[:16,None,None]
    return u


def candidates(a,x,b,y,where):
    n = b.shape[1]
    for k,z in (("mean",(x+y)/2),("min",np.minimum(x,y)),("max",np.maximum(x,y)),
                ("high",y),("priority",.25*x+.75*y)):
        yield k,"late",z,where,None
    low = resize(a,n,"near")
    for name,move in (("shape",low),("template",held_template(low,x))):
        for pos,dy,dx in shifts(n):
            if name=="template" and pos not in ("same","q20","q02","q22"):
                continue
            q = np.roll(move,(dy,dx),axis=(1,2))
            for weight in (.5,.25):
                z = q*weight+b*(1-weight)
                sel = select(z.reshape(len(b),-1),n,"far32")
                pulled = backward(sel.positions,n,dy,dx)
                assert np.array_equal(get(move.reshape(len(b),-1),pulled),get(q.reshape(len(b),-1),sel.positions))
                yield name+str(int(100*weight)),pos,sel.score,sel.positions,(pulled if name=="shape" else None)


def eval_one(s,x,rows,g,tiny,head,end,lo_end,ref):
    base,prev,old,pm0 = ref
    out,flag,beats,pm = summarize(s,g,rows)
    call = gate(x,out["cut"],"r15")
    assert np.array_equal(flag,np.where(call,s,x)>out["cut"])
    neg = g["neg"]
    high = np.where(call[tiny],end,head)
    cut,mass = cutoff_law(s[neg])
    used = gate(x[tiny],cut[:,None],"r15")
    valid = (s[tiny]>cut[:,None])
    assert np.allclose(mass@valid,pm)
    hit = np.where(used,end,head)
    shared = alerts(old & beats,14)
    out.update(calls=call[16:len(rows)].sum(),normal_calls=call[neg].sum(),tiny_calls=call[tiny].sum(),
               hit=high.sum(),alert_hit=(high&flag[tiny]).sum(),
               m14_hit=(mass@(valid & hit)).mean(),full_end=end.sum(),m14_full_end=(pm*end).mean(),
               delta=(pm-pm0).mean(),up=(pm-shared).sum(),down=(pm0-shared).sum(),
               rescue=(~prev[tiny]&flag[tiny]).sum(),lost=(prev[tiny]&~flag[tiny]).sum(),
               added=(~prev[neg]&flag[neg]).sum(),cleared=(prev[neg]&~flag[neg]).sum())
    if lo_end is not None:
        reverse = np.where(used,lo_end,head)
        out.update(from_low=lo_end.sum(),both=(lo_end&end).sum(),either=(lo_end|end).sum(),
                   m14_from_low=(mass@(valid & reverse)).mean(),m14_either=(mass@(valid & (hit|reverse))).mean())
    return out,call


def examine(job,curve,p):
    info = read(job)
    low,high = info["low"],info["high"]
    n = high//14
    rows,h,g,refs = groups(p)
    ids = [r["id"] for r in rows+h]
    assert ids==read(job,p+".json")["ids"]
    a,x,first = source(curve,p,low,ids,refs,"g2")
    b,y,last = source(curve,p,high,ids,refs,"far32")
    tiny = g["pos"][g["tiny"][g["pos"]]]
    mask0 = mask_cells([rows[i] for i in tiny],low//14)
    mask1 = mask_cells([rows[i] for i in tiny],high//14)
    hit = lambda w: get(mask1,w[tiny]).sum(1)>0
    head = get(mask0,first[tiny]).sum(1)>0
    ref = summarize(np.clip((x+y)/2,x-1.5,x+1.5),g,rows)
    out = []
    evidence = {}
    checked = 0
    with np.load(parent_file(job,p+".npz")) as prev:
        for mode,pos,z,ix,source_ix in candidates(a,x,b,y,last):
            expired()
            name = mode+"."+pos
            end = hit(ix)
            other = None if source_ix is None else hit(source_ix)
            evidence[name+".ix"] = ix
            if source_ix is not None:
                evidence[name+".low"] = source_ix
            for rule in ("raw","std"):
                key = name+"."+rule
                s = np.clip(standard(z) if rule=="std" else z,x-1.5,x+1.5)
                d,call = eval_one(s,x,rows,g,tiny,head,end,other,ref)
                if mode.startswith("shape") and pos in ("same","q20","q02","q22"):
                    earlier = {"same":"same","q20":"shiftY","q02":"shiftX","q22":"opposite"}[pos]
                    origin = "near."+mode[-2:]+"."+earlier
                    assert np.array_equal(prev[origin+"."+rule+".score"],s)
                    assert np.array_equal(prev[origin+".peaks"],ix)
                    assert np.array_equal(prev[origin+"."+rule+".call"],call)
                    checked+=len(ids)
                evidence[key+".score"] = s
                evidence[key+".use"] = call
                out.append(dict(arm=key,model=mode,position=pos,scale=rule,product=p,**d))
    save(p+".json",dict(ids=ids,tiny=tiny.tolist()))
    np.savez_compressed(OUT/(p+".npz"),**evidence)
    return out,checked


def aggregate(by):
    out = []
    fields = ("arm","model","position","scale")
    for name in dict.fromkeys(r["arm"] for r in by):
        a = [r for r in by if r["arm"]==name]
        assert [r["product"] for r in a]==list(P)
        row = {k:a[0][k] for k in fields}
        for k in a[0]:
            if k in (*fields,"cut","product"):
                continue
            values = np.array([r[k] for r in a])
            row[k] = values.mean() if k.startswith("m14") or k in ("roc05","roc05_all","auc_all","delta") else values.sum()
        out.append(row)
    return out


def main():
    job = parents()[0]
    info = read(job)
    curve = read(info["curve"])
    by = []
    checks = 0
    for p in P:
        rows,ok = examine(job,curve,p)
        by+=rows
        checks+=ok
    macro = aggregate(by)
    table("by.csv",by)
    table("macro.csv",macro)
    dump_metrics([metric("DINO18b","six-dev",r["arm"],"m14",r["m14"],"ratio","macro.csv") for r in macro])
    save("summary.json",dict(source=job,low=info["low"],high=info["high"],arms=len(macro),aligned=checks,
          positions=list(shifts(info["high"]//14)),
          recovery="Inverse rolling of selected high cells. Each remains one high-pitch patch footprint.",
          labels="Neither ground truth nor other dev rows enter scoring. Template from 16 trainfit only.",
          caution="Union covers up to four sites, unlike same. Both methods recompute calls per cutoff."))


if __name__=="__main__":
    main()
