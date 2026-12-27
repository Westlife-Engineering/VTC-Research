"""PF03. Align both model outputs and interventions by source, question and response order."""
from collections import defaultdict
import numpy as np

from amend.panel import SETS
from attributelearn.factors import FACTOR,inputs
from attributelearn.geometry import KEYS,AXES,analyze
from attributelearn.score import calc,summary
from common import parent_file,read_jsonl,save
from scorecard import parents,read,table

ARMS = ("full","mean","contrast",*FACTOR)


def collect(roots):
    data = {c:{a:{} for a in ARMS} for c in SETS}
    feat = defaultdict(list)
    seen = set()
    for rid in roots:
        h = read(rid)
        model = h["model"]
        assert h["model"]==read(roots[0])["model"] and h["arms"]==list(FACTOR)
        assert h["n"]==24*len(h["folds"])
        prev = read(h["inputs"][7+(model=="7B")])
        assert prev["inputs"][:4]==[h["inputs"][0],*h["inputs"][4+(model=="7B"):7+(model=="7B")]]
        assert prev["model"]==model and prev["n"]==72
        raw = read_jsonl(parent_file(rid,"answers.jsonl"))
        assert len(raw)==h["n"]
        for f in map(int,h["folds"]):
            pics,by,checks,uid,old = inputs(h["inputs"],model,f)
            for x,q in zip([row for row in raw if row["fold"]==f],pics,strict=True):
                t,c = q["ticket"],q["category"]
                cell = by[t]["code"],by[t]["rep"]
                assert x["ticket"]==t and t not in seen and x["fit"]==uid
                seen.add(t)
                assert x["digest"]==q["sha256"] and x["ids"]==checks[t]["ids"]
                assert x["base"]==checks[t]["mean"] and x["learned"]==old[t]["arms"]["contrast"]["content"]
                for a in ARMS:
                    records = x["arms"] if a in FACTOR else old[t]["arms"]
                    assert cell not in data[c][a] and tuple(records[a]["answers"])==KEYS
                    data[c][a][cell] = records[a]["answers"]
                    if a in x["property"]:
                        feat[c,a].append(x["property"][a])
    assert len(seen)==72
    stats = []
    for (c,a),rows in feat.items():
        assert len(rows)==12
        stats.append(dict(model=model,category=c,arm=a,**{k:np.mean([d[k] for d in rows]) for k in rows[0]}))
    return data,stats,model


def compare(model,data):
    rows = []
    for axis in AXES:
        y = {a:[analyze(data[c][a],axis)[1] for c in SETS] for a in ARMS}
        def v(a,k):
            return np.stack([t[k] for t in y[a]])
        def scores(a):
            return v(a,"gap")-v("mean","gap")
        for a in ARMS:
            q,r = scores("contrast"),scores(a)
            assert q.shape==r.shape==(6,2,2,3,2)
            for name in ("all","remove_offset","relevant","unasked"):
                def component(z):
                    if name=="all":
                        return z
                    if name=="remove_offset":
                        return z-z.mean((1,2,3),keepdims=True)
                    u = z.mean((3,4))
                    return ((u[:,0]-u[:,1]) if name=="relevant" else (u[:,:,0]-u[:,:,1])).mean(-1)/2
                g,h = map(component,(q,r))
                p = np.dot(g.flat,h.flat)
                s,t = np.linalg.norm(g),np.linalg.norm(h)
                actual = v(a,"p")
                target = v("contrast","p")
                mean = v("mean","p")
                rows.append(dict(model=model,arm=a,axis=axis,condition=name,
                    proj=p/s**2,cos=p/s/t if t else "",residual=np.linalg.norm(h-g)/s,
                    contrast_rms=np.sqrt(np.mean(g*g)),rms=np.sqrt(np.mean(h*h)),
                    changed=int((mean!=target).sum()),follow=int(((actual==target)&(target!=mean)).sum()),
                    new=int(((actual!=target)&(target==mean)).sum()),exact=int((actual==target).sum())))
    return rows


def main():
    ids = parents()
    data,stats,model = collect(ids[:2])
    feats,reports,moves,co = calc(model,data,ARMS)
    scores = summary(feats,ARMS)
    for key,u in (("features",stats),("geometry",feats),("summary",scores),("response",compare(model,data)),
                  ("reports",reports),("changes",moves),("shared",co)):
        table(key+".csv",u)
    save("summary.json",dict(inputs=ids,n=72,model=model,arms=ARMS,axes=AXES))


if __name__=="__main__":
    main()
