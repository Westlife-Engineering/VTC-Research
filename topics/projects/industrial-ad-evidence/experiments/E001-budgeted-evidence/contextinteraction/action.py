"""PD03. Is sensitivity transfer specific to the proposed deletion?"""
import numpy as np
from scipy.stats import rankdata
from common import expired, parent_file, read_jsonl, save
from contextinteraction.effects import center, rms, weights
from contextinteraction.masks import inputs
from contextinteraction.records import nz
from multitask.panel import panel
from multitask.grade import TASK, bootstrap
from multitask.vqa import parse
from scorecard import parents, read, table, metric, dump_metrics

ACTIONS = ("near","peak","bins","mirror")


def load(run):
    model,data = nz(run)  # verifies layouts, identities and all endpoints
    frozen,original,x,y = read(run)["inputs"][:4]
    old = {r["id"]:r for r in read_jsonl(parent_file(original,"multi.jsonl"))}
    alt = {r["id"]:r for rid in (x,y) for r in read_jsonl(parent_file(rid,"cases.jsonl"))}
    out = {}
    for r in panel(frozen):
        expired()
        base = old[r["id"]]["arms"]["own.detail"]
        arms = alt[r["id"]]["arms"]
        for i,q in enumerate(r["questions"]):
            k = (r["id"],q["id"])
            ref = data.pop(k)
            assert ref["identity"][2:4]==(r["source"],TASK[q["task"]])
            v = [z["answers"][i] for z in (base,*(arms[a] for a in ACTIONS))]
            n = len(q["options"])
            scores = center([a["scores"][:n] for a in v])
            magnitude = rms(scores[1:]-scores[0])
            ans = [parse(a["raw"],n) for a in v]
            correct = np.array([int(a==q["answer"]) for a in ans])
            assert np.isclose(magnitude[0],ref["features"]["direct"])
            assert list(correct[:2])==[ref["y"]["base"],ref["y"]["short"]]
            out[k] = (ref["identity"],magnitude,correct)
    assert not data
    return model,out


def spread(w,d,ii,idx):
    contrib = np.bincount(ii,(w-.5)*d)
    lo,hi = np.percentile(contrib[idx].sum(1),[2.5,97.5])
    return dict(excess=contrib.sum(),lo=lo,hi=hi)


def analysis(m,source,target):
    assert source.keys()==target.keys()
    keys = sorted(source)
    assert all(source[k][0]==target[k][0] for k in keys)
    x = np.stack([source[k][1] for k in keys],axis=0)
    y = np.stack([target[k][2] for k in keys],axis=0)
    strata = [source[k][0][2:4] for k in keys]
    names = [u[0] for u in strata]
    bysrc = {k[0]:s for k,s in zip(keys,names)}
    images,ii = np.unique([k[0] for k in keys],return_inverse=True)
    ii = ii.reshape(-1)
    idx = bootstrap([bysrc[k] for k in images])
    groups = {s:np.array([v==s for v in strata]) for s in sorted(set(strata))}
    rows,summary,subgroups = [],[],[]
    for j,a in enumerate(ACTIONS):
        d = y[:,0]-y[:,1+j]
        scores = dict(zip(ACTIONS,x.T))
        scores["other"] = np.delete(x,j,axis=1).mean(1)
        same = weights(scores[a],strata)
        for b,u in scores.items():
            w = weights(u,strata)
            r = spread(w,d,ii,idx)
            v = np.bincount(ii,(same-w)*d)
            lo,hi = np.percentile(v[idx].sum(1),[2.5,97.5])
            rows.append(dict(teacher=m,target_action=a,predictor=b,**r,same_minus_this=v.sum(),
                             delta_lo=lo,delta_hi=hi))
            if b in (a,"other"):
                for s in sorted(set(names)):
                    ix = np.array(names)==s
                    subgroups.append(dict(teacher=m,target_action=a,predictor=b,source=s,n=ix.sum(),
                                          excess=(w[ix]-.5)@d[ix]))
        summary.append(dict(teacher=m,choice=a,n=len(x),hit=y[:,j+1].sum()))
    for rule,sign in [("min",1),("max",-1)]:
        score = sign*x
        w = (score==score.min(1,keepdims=True)).astype(float)
        w/=w.sum(1,keepdims=True)
        uniform = np.zeros_like(w)
        for ix in groups.values():
            uniform[ix] = w[ix].mean(0)
        assert np.allclose(w.sum(0),uniform.sum(0))
        n = w.sum(0)
        c = y[:,1:]
        v = np.bincount(ii,((w-uniform)*c).sum(1))
        lo,hi = np.percentile(v[idx].sum(1),[2.5,97.5])
        summary.append(dict(teacher=m,choice=rule,n=len(x),hit=(w*c).sum(),matched=(uniform*c).sum(),
                            excess=v.sum(),lo=lo,hi=hi,**dict(zip(ACTIONS,n))))
    return rows,summary,subgroups


def recheck(ids):
    x,y = [inputs(k)[0] for k in ids[:2]]
    rows = []
    for field,j in [("even",4),("odd",5)]:
        keys = sorted(x)
        u,v = np.array([[np.sqrt(np.mean(z[k][j]**2)) for k in keys] for z in (x,y)])
        imgs = np.array([k[0] for k in keys])
        leave = [np.corrcoef(u[imgs!=image],v[imgs!=image])[0,1] for image in np.unique(imgs)]
        rows.append(dict(field=field,pearson=np.corrcoef(u,v)[0,1],
                         rank=np.corrcoef(rankdata(u),rankdata(v))[0,1],
                         omit_min=min(leave),omit_max=max(leave)))
    table("check.csv",rows)


def main():
    ids = parents()
    ref = read(ids[4])
    assert ref["inputs"][:4]==ids[:4]
    data = dict(load(k) for k in ids[2:4])
    results = [analysis(m,data[m],data[t]) for m,t in [("3B","7B"),("7B","3B")]]
    for name,(a,b) in zip(("cross","choices","sources"),zip(*results)):
        table(name+".csv",a+b)
    recheck(ids)
    dump_metrics([metric("PD03 fixed width","mmad",q["teacher"],"min change",q["hit"],
                         "expected count","choices.csv") for r in results for q in r[1] if q["choice"]=="min"])
    save("summary.json",dict(inputs=ids,n=144,questions=712,seed=2481,bootstrap=4096,actions=ACTIONS))


if __name__=="__main__":
    main()
