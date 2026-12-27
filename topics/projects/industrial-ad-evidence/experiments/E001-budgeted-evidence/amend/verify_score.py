"""OF02. Keep verdicts, other-field effects and paired repair actions separate."""
from itertools import product
import numpy as np

from amend.verify import key,fields,claims,answer,TERMS,FACTS,WAYS
from amend.read import METHODS,SIZE,CAP
from amend.panel import SETS,queries,select
from amend.score import CONTRAST,EXTRA
from common import expired,parent_file,read_jsonl,save,sha
from scorecard import dump_metrics,metric,parents,read,table

CONTEXTS = ("alone","true","false")
PAIR = (("alone","true"),("true","false"),("alone","false"))
STYLES = ("single","double")


def collect(ids,reverse=False):
    panel = ids[0]
    path = parent_file(panel,"labels.jsonl")
    assert sha(path.read_bytes())==read(panel)["labels"]
    truth = read_jsonl(path)
    assert truth==select(read(panel)["inputs"][0])
    labels = {r["ticket"]:r for r in truth}
    first = read(ids[1])
    checks,rows = [],[]
    for j,rid in enumerate(ids[1:3]):
        h = read(rid)
        assert h.get("reverse",False)==reverse
        assert all(h[k]==first[k] for k in ("model","words","tokens","sizes","cap"))
        assert h["n"]==36 and h["fold"]==str(j) and h["inputs"][0]==panel
        assert h["words"]==list(TERMS) and h["sizes"]==SIZE and h["calls"]==636 and h["cap"]==CAP
        assert len(h["checks"])==32
        checks.extend(h["checks"])
        ctrl = read(rid,"controls.json")
        jobs = [r for r in queries(panel) if list(SETS).index(r["category"])%2==j]
        for x,r in zip(read_jsonl(parent_file(rid,"checks.jsonl")),jobs,strict=True):
            expired()
            t = labels.pop(x["ticket"])
            c = t["category"]
            assert x["ticket"]==r["ticket"] and c==r["category"]
            assert x["image"]==r["sha256"]==t["image"] and h["questions"][c]==claims(c,reverse)
            assert tuple(x["arms"])==METHODS
            code = 2*t["defect"]+t["where"]
            z = dict(x["arms"],blind=ctrl[c]["-1"],gold=ctrl[c][str(code)])
            assert all(set(u)==set(claims(c)) for u in z.values())
            rows.append((c,code,z))
    assert len(rows)==72 and not labels
    return first["model"],rows,checks


def unpack(z,code):
    """Axes are focal attribute, question polarity, truth of focal assertion and companion."""
    y = np.zeros((2,2,2,3),dtype=int)
    d = np.zeros_like(y,dtype=float)
    values = fields(code)
    seen = set()
    for f,p,match in product(range(2),repeat=3):
        v = values[f]^(1-match)
        b = values[1-f]
        for j,other in enumerate((-1,b,1-b)):
            k = key(f,p,v,other)
            a = z[k]
            assert 0<len(a["tokens"])<=CAP
            u = answer(a)
            y[f,p,match,j] = (u^p) if u>=0 else -1
            d[f,p,match,j] = (a["scores"][0]-a["scores"][1])*(1-2*p)
            seen.add(k)
    assert np.isfinite(d).all() and len(seen)==24
    return y,d


def edits(y):
    """Assemble the two *generated* verdicts using a fixed Boolean rule, no scores or labels at inference."""
    # Loop over four possible matching relationships between draft and photograph.
    # This only changes evaluation order. Every draft and polarity has already been asked.
    out = np.empty((len(y),2,2,4),dtype=int)
    for i,p,t,l in product(range(2),range(2),range(2),range(2)):
        a = y[:,0,p,t,(2-l if i else 0)]
        b = y[:,1,p,l,(2-t if i else 0)]
        out[:,i,p,2*t+l] = np.where((a<0)|(b<0),-1,2*(a==t)+(b==l))
    return out


def count(y,d):
    assert y.shape==d.shape and y.shape[-1]==2
    return dict(n=y.size,valid=int((y>=0).sum()),correct=int((y==[0,1]).sum()),
        accept=int((y==1).sum()),keep=int((y[...,1]==1).sum()),reject=int((y[...,0]==0).sum()),
        both=int(((y==[0,1]).all(-1)).sum()),offset=float(d.mean()),delta=float(np.diff(d,axis=-1).mean()),
        rank=float(((d[...,1]>d[...,0])+.5*(d[...,1]==d[...,0])).mean()))


def score(model,rows):
    direct,context,combined,move = [],[],[],[]
    scores = {}
    for arm in (*METHODS,*EXTRA):
        y,d = [np.stack(col) for col in zip(*(unpack(r[2][arm],r[1]) for r in rows),strict=True)]
        assert y.shape==d.shape==(72,2,2,2,3)
        derived = edits(y)
        scores[arm] = y,derived
        for group in ("all",*SETS):
            expired()
            ix = np.array([group=="all" or r[0]==group for r in rows])
            base = dict(model=model,arm=arm,group=group,photos=int(ix.sum()))
            for f,p in product(range(2),repeat=2):
                u,g = y[ix,f,p],d[ix,f,p]
                meta = dict(**base,field=FACTS[f],polarity=WAYS[p])
                for j,name in enumerate(CONTEXTS):
                    a = u[:,:,j]
                    direct.append(dict(**meta,other=name,**count(a,g[:,:,j]),
                        reverse_consistent=int(((a==y[ix,f,1-p,:,j])&(a>=0)).sum())))
                for before,after in PAIR:
                    a,b = CONTEXTS.index(before),CONTEXTS.index(after)
                    P,Q = u[:,:,a],u[:,:,b]
                    target = np.array([0,1])
                    ok,new = P==target,Q==target
                    context.append(dict(**meta,start=before,end=after,n=ok.size,changed=int((P!=Q).sum()),
                        gain=int((~ok&new).sum()),loss=int((ok&~new).sum()),inward=int(((P==0)&(Q==1)).sum()),
                        outward=int(((P==1)&(Q==0)).sum()),signed=float((g[:,:,b]-g[:,:,a]).mean()),
                        keep_shift=float((g[:,1,b]-g[:,1,a]).mean()),reject_shift=float((g[:,0,b]-g[:,0,a]).mean())))
            for i,style in enumerate(STYLES):
                for p in (0,1,-1):
                    v = derived[ix,i] if p<0 else derived[ix,i,p]
                    s = v.reshape(sum(ix),-1)
                    combined.append(dict(**base,style=style,polarity=WAYS[p] if p>=0 else "all",n=v.size,
                        pair_hit=int((v==3).sum()),none_hit=int((v==0).sum()),type_only=int((v==2).sum()),
                        place_only=int((v==1).sum()),invalid=int((v<0).sum()),whole=int((s==3).all(1).sum()),
                        **{"match"+str(j):int((v[...,j]==3).sum()) for j in range(4)}))
    for a,b in CONTRAST:
        y,d = scores[a]
        q,t = scores[b]
        by = {FACTS[f]+"."+name:(y[:,f,:,:,j]==[0,1],q[:,f,:,:,j]==[0,1])
              for f in (0,1) for j,name in enumerate(CONTEXTS)}
        by.update({name:(d[:,j]==3,t[:,j]==3) for j,name in enumerate(STYLES)})
        for name,(u,v) in by.items():
            move.append(dict(model=model,arm=a,base=b,task=name,n=u.size,hit=int(u.sum()),prior=int(v.sum()),
                   gain=int((u&~v).sum()),loss=int((v&~u).sum()),whole=int(u.all((1,2)).sum()),
                   images=int((u!=v).any((1,2)).sum())))
    return direct,context,combined,move


def main():
    ids = parents()
    m,rows,checks = collect(ids)
    a,b,c,d = score(m,rows)
    for fname,entries in zip(("checks","other","combined","moves"),(a,b,c,d),strict=True):
        table(fname+".csv",entries)
    dump_metrics([metric("OF02 "+m+" "+x["style"],"mmad",x["arm"],"two verdicts correct",
                         x["pair_hit"],"count","combined.csv") for x in c if x["group"]==x["polarity"]=="all"])
    save("summary.json",dict(inputs=ids,model=m,n=len(rows),checks=len(checks),top=sum(x["top_match"] for x in checks),
                            error=max(x["diff"] for x in checks),primary="correct and incorrect polarities separate"))


if __name__=="__main__":
    main()
