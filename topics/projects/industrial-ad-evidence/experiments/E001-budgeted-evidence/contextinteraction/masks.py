"""PD01. Compare both parities across models on the same 16 held-out masks per image."""
from collections import defaultdict
import numpy as np
from common import expired, save
from contextinteraction.effects import center, components, rms, seam
from responsefield.estimate import checked, cosine
from responsefield.probe import N,HOLD
from scorecard import read, parents, metric, dump_metrics, table


def inputs(score):
    first = read(score)["inputs"][0]
    rows, model = checked(read(first)["inputs"])
    assert model==read(score)["model"] and len(rows)==16 and HOLD==16
    data = {}
    for r,d,x,obs in rows:
        expired()
        mask = x[N:]
        edge = seam(mask.reshape(HOLD,7,7))
        area = mask.sum(-1)
        geom = np.stack([np.ones(HOLD),abs(area),edge],-1)
        for i,(t,o) in enumerate(obs.items()):
            n = len(r["questions"][i]["options"])
            pair = center([[v["scores"][i][:n] for v in block] for block in d["runs"][N:]])
            q,b = center([d["base"][k]["scores"][i][:n] for k in ("query","normal")])
            a, c = pair[:,0], pair[:,1]
            even,_,_ = components(q,b,a,c)
            odd = a-c
            assert np.allclose(odd,o["y"][N:]) and np.allclose(even,a+c-q-b)
            data[r["id"],t] = (d["plan"],r["questions"][i]["id"],geom,area,even,odd)
    assert len(data)==80
    return data,model


def compare():
    ids = parents()
    a,ma = inputs(ids[0])
    b,mb = inputs(ids[1])
    assert a.keys()==b.keys() and ma=="3B" and mb=="7B"
    results = defaultdict(list)
    for uid,t in a:
        ha,qa,g,area,e,o = a[uid,t]
        hb,qb,h,area2,f,p = b[uid,t]
        assert ha==hb and qa==qb and np.array_equal(g,h) and np.array_equal(area,area2)
        for parity,x,y,design in (("even",e,f,g),("odd",o,p,np.stack([area],-1))):
            def resid(z):
                return z-design@np.linalg.lstsq(design,z,rcond=None)[0]
            dx = x-x.mean(0)
            dy = y-y.mean(0)
            rx,ry = resid(x),resid(y)
            rec = dict(rms3=float(np.sqrt(np.mean(x*x))),rms7=float(np.sqrt(np.mean(y*y))),
                       cx=cosine(x,y),within=cosine(dx,dy),adjusted=cosine(rx,ry),
                       resid3=np.mean(rx**2)/max(np.mean(x**2),1e-12),
                       resid7=np.mean(ry**2)/max(np.mean(y**2),1e-12),
                       strength=np.corrcoef(rms(x),rms(y))[0,1])
            assert np.isfinite(list(rec.values())).all()
            for group in ("all",t):
                results[parity,group].append((uid,t,rec))
    summary = []
    for (key,task),rows in results.items():
        rr = [d for _,_,d in rows]
        avg = {k:np.mean([d[k] for d in rr]) for k in rr[0]}
        summary.append(dict(parity=key,task=task,n=len(rr),**avg))
    table("mask.csv",summary)
    controls = []
    for k in ("even","odd"):
        rows = results[k,"all"]
        us = sorted({r[0] for r in rows})
        ts = sorted({r[1] for r in rows})
        mats = np.array([[[next(d[j] for u,t,d in rows if u==id_ and t==t_) for t_ in ts]
                           for id_ in us] for j in ("rms3","rms7")])
        for mode,m in [("overall",mats),("within_task",mats-mats.mean(1,keepdims=True))]:
            x,y = m-m.mean((1,2),keepdims=True)
            same = cosine(x,y)
            other = np.mean([cosine(x,np.roll(y,i,axis=1)) for i in range(1,len(ts))])
            controls.append(dict(parity=k,mode=mode,same=same,other=other))
    table("control.csv",controls)
    dump_metrics([metric("PD01 masks","mmad",r["parity"],"adjusted cosine",r["adjusted"],"cosine","mask.csv")
                  for r in summary if r["task"]=="all"])
    save("summary.json",dict(inputs=ids,n=16,questions=80,held=HOLD))


if __name__=="__main__":
    compare()
