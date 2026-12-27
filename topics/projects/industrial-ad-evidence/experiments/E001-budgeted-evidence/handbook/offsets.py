"""OQ01c. Does the manual change what distinguishes photographs or a shared product-level preference?"""
from itertools import product
import numpy as np

from common import expired,save
from handbook.panel import CHAPTERS
from handbook.score import collect
from scorecard import parents,table,dump_metrics,metric

EDITS = [((a,u),(a,"linked")) for a in ("full","mean","small") for u in ("notes","label","crossed","entry")]
EDITS += [(("full",f),(a,f)) for f in ("label","linked") for a in ("mean","small")]
ROUTES = ("start","target","pilot","other_model","no_images","posthoc","without_common")
EPS = (0.,.03125,.0625,.125)


def grid(records,arm):
    """Axis order is product, first or second defect, photograph, candidate order."""
    bucket = {}
    for u,v,_ in records:
        key = u["category"],u["kind"],u["rep"]
        assert key not in bucket
        bucket[key] = v[arm]
    reps = sorted({g[-1] for g in bucket})
    assert len(reps)*2*len(CHAPTERS)==len(bucket)
    shape = len(CHAPTERS),2,len(reps),2
    scores = np.array([bucket[z]["score"] for z in product(CHAPTERS,(0,1),reps)]).reshape(shape)
    preds = np.array([bucket[z]["pred"] for z in product(CHAPTERS,(0,1),reps)]).reshape(shape)
    assert np.isfinite(scores).all()
    return scores,preds


def average(a):
    return a.mean((1,2),keepdims=True)


def sign(s):
    return np.where(s>0,0,np.where(s<0,1,-1))


def measure(s,eps=0):
    good = s*np.array([1,-1])[None,:,None,None]>eps
    final = good.all(-1)
    four = final[:,0,:,None]&final[:,1,None,:]
    direction = (s[:,0,:,None,:]-s[:,1,None,:,:]>2*eps).all(-1)
    assert np.all(~four|direction)
    return good,four,direction


def pred4(p):
    q = (p==np.arange(2)[None,:,None,None]).all(-1)
    return q[:,0,:,None]&q[:,1,None,:]


def counts(g):
    good,z,d = g
    return dict(hit=good.sum(),both=good.all(-1).sum(),four=z.sum(),direction=d.sum())


def evaluate(m,self_pilot,other_pilot,rest):
    out,audit,detail,leave,epsilon = [],[],[],[],[]
    for start,target in EDITS:
        expired()
        base = dict(model=m,source=".".join(start),target=".".join(target))
        s,ps = grid(rest,start)
        t,pt = grid(rest,target)
        a,b = pred4(ps),pred4(pt)
        assert s.shape==t.shape==(8,2,4,2)
        d = t-s
        common = average(d)
        p = average(grid(self_pilot,target)[0]-grid(self_pilot,start)[0])
        other = average(grid(other_pilot,target)[0]-grid(other_pilot,start)[0])
        blind = average(grid(rest,("blind",target[1]))[0]-grid(rest,("blind",start[1]))[0])
        routes = dict(start=s,target=t,pilot=s+p,other_model=s+other,no_images=s+blind,
                      posthoc=s+common,without_common=t-common)
        ref = measure(s)
        aim = measure(t)
        gains = aim[1]&~ref[1]
        losses = ref[1]&~aim[1]
        total = np.square(d).sum()
        ss = np.square(np.broadcast_to(common,d.shape)).sum()
        assert np.isclose(total,ss+np.square(d-common).sum())
        for name in ROUTES:
            z = routes[name]
            r = measure(z)
            if name not in ("target","without_common"):
                assert np.array_equal(r[2],ref[2])
            else:
                assert np.array_equal(r[2],aim[2])
            pred = sign(z)
            out.append(dict(**base,rule=name,n=128,**counts(r),ties=(pred<0).sum(),
                        same_target=(pred==pt).sum(),shared_four=(r[1]&aim[1]).sum(),gain=gains.sum(),loss=losses.sum(),
                        gain_reproduced=(gains&r[1]).sum(),loss_reproduced=(losses&~r[1]).sum(),
                        added_wrong=(~r[1]&aim[1]&ref[1]).sum(),direct_start=a.sum(),direct_target=b.sum(),
                        mae_to_target=np.abs(z-t).mean()))
        sa = average(s)
        ta = average(t)
        base_gap = (s[:,0]-s[:,1]).mean((1,2))*.5
        target_gap = (t[:,0]-t[:,1]).mean((1,2))*.5
        audit.append(dict(**base,common_mse_fraction=ss/total if total else 0,source_mean=base_gap.mean(),
                  target_mean=target_gap.mean(),source_common_abs=np.abs(sa).mean(),target_common_abs=np.abs(ta).mean(),
                  stronger=(target_gap>base_gap).sum(),weaker=(target_gap<base_gap).sum(),
                  changed_direction=(ref[2]!=aim[2]).sum(),direct_gain=(~a&b).sum(),direct_loss=(a&~b).sum(),
                  raw_score_disagree_source=(ps!=sign(s)).sum(),raw_score_disagree_target=(pt!=sign(t)).sum()))
        for k,c in enumerate(CHAPTERS):
            detail.append(dict(**base,category=c,start_gap=base_gap[k],target_gap=target_gap[k],delta=target_gap[k]-base_gap[k],
                old_four=a[k].sum(),new_four=b[k].sum(),pilot_four=measure(routes["pilot"][k:k+1])[1].sum(),
                center_before=np.abs(sa[k]).mean(),center_after=np.abs(ta[k]).mean()))
            keep = np.arange(len(CHAPTERS))!=k
            leave.append(dict(**base,exclude=c,pairs=112,four_start=a[keep].sum(),four_target=b[keep].sum(),
                         diff_four=int(b[keep].sum())-int(a[keep].sum()),
                         diff_gap=np.mean(target_gap[keep]-base_gap[keep])))
        for e in EPS:
            left,right = measure(s,e),measure(t,e)
            epsilon.append(dict(**base,epsilon=e,near_before=(np.abs(s)<=e).sum(),near_after=(np.abs(t)<=e).sum(),
                old_four=left[1].sum(),new_four=right[1].sum(),old_direction=left[2].sum(),new_direction=right[2].sum(),
                old_hit=left[0].sum(),new_hit=right[0].sum()))
    return out,audit,detail,leave,epsilon


def main():
    ids = parents()
    data = {}
    for j,m in enumerate(("3B","7B")):
        for k,(phase,runlist) in enumerate((("pilot",ids[1+j*3:2+j*3]),("rest",ids[2+j*3:4+j*3]))):
            name,split,seq,info = collect([ids[0],*runlist],k+1)
            assert name==m and split==phase
            data[m,phase] = seq
    src = lambda m:frozenset(t["digest"] for t,u,v in data[m,"pilot"])
    dst = lambda m:frozenset(t["digest"] for t,u,v in data[m,"rest"])
    assert src("3B")==src("7B") and dst("3B")==dst("7B") and not dst("7B")&src("7B")
    tables = [evaluate(x,data[x,"pilot"],data[y,"pilot"],data[x,"rest"]) for x,y in (("3B","7B"),("7B","3B"))]
    for name,a,b in zip(("offset","energy","products","leave","sensitivity"),*tables,strict=True):
        table(name+".csv",a+b)
    dump_metrics([metric("manual offset "+r["model"],"mmad",r["rule"],"both pictures both orders",r["four"],"count","offset.csv")
     for t in tables for r in t[0] if r["source"]=="mean.notes" and r["target"]=="mean.linked"])
    save("summary.json",dict(inputs=ids,models=["3B","7B"],n=64,pilot=32,eps=EPS,methods=ROUTES))


if __name__=="__main__":
    main()
