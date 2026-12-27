"""OV. Within-photo contrast between a layout chosen to favor entry zero and one favoring entry one."""
from collections import defaultdict
import sys

import numpy as np

from common import expired,parent_file,read_jsonl,save
from handbook.panel import CHAPTERS
from handbook.score import prediction,margin
from leanlayout.rules import FORMS,KEYS,LIMIT,MODES,panel
from multitask.release import load,BOX
from scorecard import dump_metrics,metric,parents,read,table
from semanticbudget.layout import MASKS
from semanticbudget.score import overlap


def collect(ids,n):
    q,t,book,plans,d = panel(ids[0],ids[1])
    order = {r["ticket"]:j for j,r in enumerate(q)}
    views = defaultdict(dict)
    boxes = load("mmad_bbox.json",BOX)
    audit = []
    for rid in ids[2:2+n]:
        h = read(rid)
        m = h["family"]
        assert [h["inputs"][k] for k in (0,2)]==ids[:2]
        assert h["keys"]==list(KEYS) and h["cap"]==LIMIT
        rows = read_jsonl(parent_file(rid,"out.jsonl"))
        assert len(rows)==h["n"] and len(h["checks"])==4*len(h["options"])
        assert sum(len(v["measures"]) for v in rows)==h["calls"]
        audit.append(dict(model=m,split=h["phase"],part=h["part"],n=h["n"],unique=h["calls"],checked=len(h["checks"]),
            matches=sum(int(s.get("top",s.get("top_match"))) for s in h["checks"]),
            error=max(s["diff"] for s in h["checks"]),repairs=sum(bool(r["repair"]) for r in rows)))
        for x in rows:
            expired()
            j = order[x["ticket"]]
            c = x["category"]
            assert x["file"]==q[j]["sha256"] and c==q[j]["category"] and h["phase"]==q[j]["split"]
            assert j not in views[m] and x["category"] in h["options"]
            if m=="llava":
                assert x["origin"]==d[j]["features"] and x["pixels"]==d[j]["pixels"]
                assert all(book[c][k] in z["text"] for k,z in zip(KEYS,h["options"][c]["settings"],strict=True))
            u = x["measures"]
            ix = sorted({k for v in plans[j]["layouts"].values() for k in v})
            assert list(map(int,u))==ix and len(set(z["visual"] for z in u.values()))==len(ix)
            assert all(z["slots"]==144 and list(z["responses"])==list(KEYS) for z in u.values())
            assert all(len(g["scores"])==2 and np.isfinite(g["scores"]).all() and 0<len(g["tokens"])<=LIMIT
                         for z in u.values() for g in z["responses"].values())
            obs = {}
            for method in MODES:
                i,k = plans[j]["layouts"][method]
                for f in FORMS:
                    def values(fun):
                        return np.array([[fun(u[str(a)]["responses"][f+str(seq)],seq) for seq in range(2)] for a in (i,k)])
                    obs[method,f] = dict(pred=values(prediction),gap=values(margin),strict=values(lambda v,l:prediction(v,l,True)))
            views[m][j] = obs
    assert len(views)==2 and "llava" in views and len({tuple(sorted(u)) for u in views.values()})==1
    indices = sorted(next(iter(views.values())))
    assert len({q[i]["split"] for i in indices})==1
    meta = q[indices[0]]["split"]
    assert len(indices)==(32 if meta=="pilot" else 64)
    records = []
    for j in indices:
        mass = overlap(boxes[t[j]["uid"]])
        groups = {}
        for k in MODES:
            ix = plans[j]["layouts"][k]
            groups[k] = dict(proxy=np.array(d[j]["candidate"])[ix],
                        title=np.array(d[j]["title"])[ix],area=(MASKS[ix]==2)@mass)
        records.append(dict(category=q[j]["category"],y=t[j]["kind"],views={m:v[j] for m,v in views.items()},
                            groups=groups,crossing=groups["target"]["proxy"].prod()<0,full=d[j]["full"][2]))
    return records,meta,audit


def direction(p,gap):
    assert p.shape==gap.shape and p.ndim==3 and p.shape[1:]==(2,2)
    d = gap[:,0]-gap[:,1]
    yes = (p[:,0]==0)&(p[:,1]==1)
    no = (p[:,0]==1)&(p[:,1]==0)
    return d,yes,no


def compare(records,phase):
    scores,parts,twins,summary = [],[],[],[]
    for scope in ("all","crosses","no_cross","first","second",*CHAPTERS):
        def use(t):
            if scope=="all":
                return True
            if scope in ("crosses","no_cross"):
                return (scope=="crosses")==t["crossing"]
            if scope in ("first","second"):
                return t["y"]==int(scope=="second")
            return t["category"]==scope
        rows = [r for r in records if use(r)]
        if not rows:
            continue
        n = len(rows)
        y = np.array([r["y"] for r in rows])
        for form in FORMS:
            expired()
            for k in MODES:
                group = dict(phase=phase,group=scope,form=form,policy=k,n=n)
                c = np.stack([v["groups"][k]["proxy"] for v in rows])
                a = np.stack([v["groups"][k]["area"] for v in rows])
                methods = {}
                for m in records[0]["views"]:
                    sub = [v["views"][m][k,form] for v in rows]
                    p,z,strict = [np.stack([v[t] for v in sub]) for t in ("pred","gap","strict")]
                    d,s,r = direction(p,z)
                    methods[m] = (d,s,r)
                    avg = d.mean(1)
                    hit = p==y[:,None,None]
                    scores.append(dict(**group,model=m,valid=(p>=0).sum(),bare=(strict>=0).sum(),
                           mean=avg.mean(),median=np.median(avg),toward=(avg>0).sum(),away=(avg<0).sum(),
                           both=(d>0).all(1).sum(),against=(d<0).all(1).sum(),
                           strong=(d>.125).all(1).sum(),negative=(d<-.125).all(1).sum(),
                           forward=s.sum(),reverse=r.sum(),either=s.any(1).sum(),either_reverse=r.any(1).sum(),
                           double=s.all(1).sum(),double_reverse=r.all(1).sum(),ties=(d==0).sum(),
                           hi_right=hit[:,0].sum(),lo_right=hit[:,1].sum(),
                           hi_both=hit[:,0].all(1).sum(),lo_both=hit[:,1].all(1).sum(),
                           gain=(hit[:,0]&~hit[:,1]).sum(),loss=(~hit[:,0]&hit[:,1]).sum()))
                    if scope=="all":
                        for j in (0,1):
                            parts.append(dict(**group,model=m,order=j,n_pos=(d[:,j]>0).sum(),n_neg=(d[:,j]<0).sum(),
                                forward=s[:,j].sum(),reverse=r[:,j].sum(),mean=d[:,j].mean()))
                (u,h1,l1),(v,h2,l2) = list(methods.values())
                twins.append(dict(**group,both_mean=((u.mean(1)>0)&(v.mean(1)>0)).sum(),
                    both_models=((u>0)&(v>0)).all(1).sum(),opposite=((u<0)&(v<0)).all(1).sum(),
                    aligned_flips=(h1&h2).sum(),opposing_flips=((h1&l2)|(h2&l1)).sum(),
                    clip=(c[:,0]-c[:,1]).mean(),clip_match=(c[:,0]>c[:,1]).sum(),
                    fine_hi=a[:,0].mean(),fine_lo=a[:,1].mean(),
                    fine_truth=((a[:,0]-a[:,1])*(1-2*y)).mean()))
    for m in records[0]["views"]:
        for f in FORMS:
            for ctrl in MODES[1:]:
                def response(k):
                    z = np.stack([v["views"][m][k,f]["gap"] for v in records])
                    return z[:,0]-z[:,1]
                a,b = response("target"),response(ctrl)
                x,y = (a>0).all(1),(b>0).all(1)
                d = (a-b).mean(1)
                summary.append(dict(model=m,phase=phase,form=f,vs=ctrl,n=len(d),
                            positive=(d>0).sum(),negative=(d<0).sum(),mean=d.mean(),
                            gain=(x&~y).sum(),loss=(~x&y).sum(),shared=(x&y).sum()))
    return scores,parts,twins,summary


def main():
    ids = parents()
    rows,phase,audit = collect(ids,int(sys.argv[1]))
    out = compare(rows,phase)
    for name,t in zip(("scores","orders","common","matched","audit"),(*out,audit),strict=True):
        table(name+".csv",t)
    dump_metrics([metric("paired direction "+phase,"mmad",u["model"]+"."+u["form"]+"."+u["policy"],
          "both orders in predicted direction",u["both"],"count","scores.csv") for u in out[0] if u["group"]=="all"])
    save("summary.json",dict(inputs=ids,phase=phase,n=len(rows),audit=audit))


if __name__=="__main__":
    main()
