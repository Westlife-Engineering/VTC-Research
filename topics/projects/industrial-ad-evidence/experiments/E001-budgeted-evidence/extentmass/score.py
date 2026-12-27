"""PI. Separate question-dependent changes, shifts shared by the two questions and output reversals."""
import numpy as np

from common import parent_file,read_jsonl,save
from extentqa.read import POS,ORDERS,panel
from extentmass.design import ARMS,KINDS
from extentqa.score import assess,effect
from scorecard import parents,read,table
from viewchoice.score import unpack

REF = ("full","mean","copy0","copy1","same0","same1")


def gather(ids):
    h0 = read(ids[1])
    model,base = h0["model"],h0["base"]
    data = panel(ids[0],"next")
    tok = h0["tokens"]
    original = read_jsonl(parent_file(base,"readings.jsonl"))
    assert read(base)["model"]==model and read(base)["inputs"][0]==ids[0]
    assert read(base)["tokens"]==tok and len(data)==len(original)==18
    seen,rows,checks = set(),[],[]
    for rid in ids[1:3]:
        h = read(rid)
        assert h["arms"]==list(ARMS) and h["tokens"]==tok and h["restored"] and h["base"]==base
        assert h["inputs"][0]==ids[0] and h["model"]==model and h["orders"]==list(map(list,ORDERS))
        i,m = map(int,h["fragment"].split("/"))
        fresh = read_jsonl(parent_file(rid,"readings.jsonl"))
        assert len(fresh)==h["n"] and m==2
        for d,x,y in zip(data[i::m],original[i::m],fresh,strict=True):
            assert d["uid"]==x["uid"]==y["uid"] and x["info"]==y["info"] and d["uid"] not in seen
            seen.add(d["uid"])
            seq = {a:[] for a in (*REF,"plain",*ARMS[1:])}
            for q in ("larger","smaller",*POS[d["axis"]]):
                old,new = x["answers"][q],y["answers"][q]
                assert old["templates"]==new["templates"] and tuple(new["arms"])==ARMS
                for a in seq:
                    p = (old["arms"][a] if a in REF else new["arms"]["mean" if a=="plain" else a])
                    assert p["n"]==(392 if a=="full" else 98 if a in ("plain","mean")
                                      or a[:-1] in ("read","prefix","boost") else 147)
                    seq[a].append([unpack(z,u,v,tok) for z,(u,v) in zip(p["y"],ORDERS,strict=True)])
                for a,b in (("mean","plain"),("twin0","cancel0"),("twin1","cancel1"),
                          ("split0","balance0"),("split1","balance1")):
                    if a=="mean":
                        assert old["arms"]["mean"]["positions"]==new["arms"]["mean"]["pos"]
                    else:
                        assert new["arms"][a]["pos"]==new["arms"][b]["pos"]
                def responses(a):
                    if a=="original":
                        return old["arms"]["mean"]["y"]
                    return new["arms"][a]["y"]
                for key,a,b in (("mask","original","mean"),("cancel0","mean","cancel0"),("cancel1","mean","cancel1")):
                    for v,w in zip(responses(a),responses(b),strict=True):
                        err = max(abs(j-k) for j,k in zip(v["scores"][:2],w["scores"][:2],strict=True))
                        checks.append((key,q,v["tokens"]==w["tokens"],v["tokens"][0]==w["tokens"][0],err))
            rows.append((d,seq))
    assert len(seen)==18
    return model,rows,checks


def response(w,name):
    # Margins are in common image coordinates. The pair of questions asks for opposite attributes.
    return (w[name+"0"][...,0]-w[name+"1"][...,0])/2


def difference(w,left,right):
    x,y = response(w,left),response(w,right)
    flat = lambda z:z.reshape(-1)
    a = np.stack([w[left+j] for j in "01"])
    b = np.stack([w[right+j] for j in "01"])
    g,h = np.linalg.norm(x),np.linalg.norm(y)
    f = flat(x)@flat(y)
    return dict(left=left,right=right,n=x.size,answers=a[...,1].size,
         changed=int((a[...,1]!=b[...,1]).sum()),
         rms_left=np.sqrt(np.mean(x*x)),rms_right=np.sqrt(np.mean(y*y)),
         overlap=f/(g*h) if g*h else "",proj=f/(h*h) if h else "",
         error=np.sqrt(np.mean((x-y)**2)),rel=np.linalg.norm(x-y)/h if h else "")


def main():
    ids = parents()
    model,data,audit = gather(ids)
    raw = {a:np.asarray([r[a] for d,r in data]) for a in data[0][1]}
    high = np.array([1-2*d["high"] for d,r in data])[:,None,None]
    scores,contrasts,compare,checks,parts = [],[],[],[],[]
    for task,sl,direction in (("area",slice(0,2),1),("location",slice(2,4),high)):
        w = {a:v[:,sl] for a,v in raw.items()}
        truth = direction*np.array([1,-1])[None,:,None]
        ok,_,_ = assess(w["mean"],truth)
        for a,v in w.items():
            correct,_,s = assess(v,truth)
            scores.append(dict(model=model,task=task,arm=a,**s,
                gain=int((correct&~ok).sum()),loss=int((ok&~correct).sum())))
        for k in ("copy","same",*KINDS):
            contrasts.append(dict(model=model,task=task,arm=k,**effect(w[k+"0"],w[k+"1"])))
        for l,r in (("same","twin"),("boost","twin"),("read","boost"),("prefix","boost"),
                    ("cancel","twin"),("balance","split"),("balance","twin"),("split","twin")):
            compare.append(dict(model=model,task=task,**difference(w,l,r)))
        for k in ("read","prefix","boost","split","balance","twin","cancel"):
            q = response(w,k)
            residual = response(w,"boost")-response(w,"read")-response(w,"prefix")
            for group in sorted({d["category"] for d,v in data}):
                sel = np.array([d["category"]==group for d,v in data])
                s = ((q[:,0]-q[:,1])/2).mean(1)[sel]
                parts.append(dict(model=model,task=task,arm=k,category=group,n=len(s),effect=s.mean(),
                                  positive=(s>0).sum(),negative=(s<0).sum(),interaction_rms=np.sqrt(np.mean(residual[sel]**2))))
        for k in ("mask","cancel0","cancel1"):
            v = np.asarray([[c,b,e] for a,q,c,b,e in audit if a==k and (q in ("larger","smaller"))==(task=="area")])
            assert len(v)==144
            checks.append(dict(model=model,task=task,control=k,n=len(v),seq=int(v[:,0].sum()),
                           first=int(v[:,1].sum()),peak=v[:,2].max(),mean=v[:,2].mean()))
    for name,stats in (("audit",checks),("effects",contrasts),("scores",scores),("compare",compare),("products",parts)):
        table(name+".csv",stats)
    save("summary.json",dict(inputs=ids,model=model,n=len(data),reference=REF,arms=ARMS))


if __name__=="__main__":
    main()
