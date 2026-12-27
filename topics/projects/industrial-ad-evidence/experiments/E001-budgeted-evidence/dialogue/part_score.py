"""OB02. Break down visual conditioning of the same transcript by text role."""
from itertools import combinations

import numpy as np

from common import expired,parent_file,read_jsonl,save
from dialogue.read import FIELDS,history
from dialogue.parts import ARMS,FACTORS
from dialogue.score import SETS,decode,quantities,split,truth
from fruitqa.design import images,parse
from scorecard import dump_metrics,metric,parents,read,table


def get(ids):
    frozen,orig,proof = ids[:3]
    _,_,*runs = read(proof)["inputs"][:4]
    data = {}
    old = read_jsonl(parent_file(orig,"read.jsonl"))
    gold = read_jsonl(parent_file(frozen,"targets.jsonl"))
    roles = None
    mm = read(proof)["model"]
    pref = []
    for k,run in enumerate(ids[3:5]):
        h = read(run)
        assert h["model"]==mm and h["index"]==k and h["prior"]==orig and h["baseline"]==runs[k]
        assert h["fields"]==list(FIELDS) and h["arms"]==list(ARMS)
        assert h["n"]==len(images(frozen)[k::2])
        if roles is None:
            roles = h["locations"]
        assert roles==h["locations"]
        b = read_jsonl(parent_file(runs[k],"dialogue.jsonl"))
        xdata = read_jsonl(parent_file(run,"parts.jsonl"))
        for j,(a,z) in enumerate(zip(xdata,b,strict=True)):
            expired()
            i = j*2+k
            assert a["ticket"]==z["ticket"]==gold[i]["ticket"]==old[i]["ticket"]
            assert a["image"]==z["image"]==old[i]["sha256"]
            pref.append(a["prefix_error"])
            self = history(old[i],"full")
            parts = {}
            assert set(FIELDS)<=set(a["answers"])<=set((*FIELDS,self))
            for field,y in a["answers"].items():
                v = z["answers"]["full"][field]
                assert list(y)==list(ARMS) and y["000"]==v["blind"]
                parts[field] = {r:decode(out) for r,out in y.items()}
                parts[field]["prior"] = decode(v["evict"])
                parts[field]["live"] = decode(v["live"])
            data[i] = (" ".join(map(str,gold[i]["qty"])),parts,self)
    assert len(data)==19
    return mm,[data[j] for j in range(19)],roles,pref


def allocate(y):
    """Mean marginal difference for each of the three blocks over all six replacement orders."""
    assert set(y)==set(FACTORS)
    out = []
    for j in range(3):
        diff = []
        for base in FACTORS:
            if base[j]=="1":
                continue
            other = base[:j]+"1"+base[j+1:]
            effect = y[other]-y[base]
            diff.extend([effect]*(1 if base.count("1")==1 else 2))
        assert len(diff)==6
        out.append(np.mean(diff,0))
    assert np.allclose(sum(out),y["111"]-y["000"])
    return np.array(out)


def report(m,rows,roles):
    av,values,parts,checks = [],[],[],[]
    for group in ("cross","gold","self"):
        block = [(gold,f,self) for gold,f,self in rows if group!="self" or self in f]
        if not block:
            continue
        fields = [FIELDS if group=="cross" else (self,) if group=="self" else (gold,) for gold,f,self in block]
        t = np.array([truth(g) for g,f,self in block])[:,None,:]
        rec = np.array([[truth(q) if parse("both",q) else np.zeros(6) for q in seq] for seq in fields])
        actual,record = np.broadcast_arrays(t,rec)
        by = {}
        for arm in (*ARMS,"prior","live"):
            pairs = [[a[q][arm] for q in seq] for (_,a,self),seq in zip(block,fields,strict=True)]
            y = np.array([[u[0] for u in p] for p in pairs])
            z = np.array([[u[1] for u in p] for p in pairs])
            by[arm] = y,z
        for task,idx in list(SETS.items())[:3]:
            ix = list(idx)
            meta = dict(model=m,group=group,task=task,images=len(block))
            for k,(y,z) in by.items():
                count = quantities(actual,record,y,z,ix)
                def rms(a):
                    return np.sqrt(np.mean(a[:,:,ix]**2))
                diff = dict(hit_changes=int((y[:,:,ix]!=by["000"][0][:,:,ix]).sum()),
                            prior_change=int((y[:,:,ix]!=by["prior"][0][:,:,ix]).sum()),
                            score_error=rms(z-by["prior"][1]))
                on = len(roles["rows"][k]) if k in ARMS else ""
                av.append(dict(**meta,arm=k,rows=on,**count,**diff))
                if group=="cross":
                    delta = split(z,actual)
                    v = (z-z.mean(0,keepdims=True))
                    values.append(dict(**meta,arm=k,rows=on,conditional=float(delta[ix].mean()),
                                      varies=int((y[:,:,ix].min(0)!=y[:,:,ix].max(0)).sum()),
                                      rms=rms(v),text=float(split(z,record)[ix].mean())))
                if k=="111":
                    checks.append(dict(**meta,maxerr=float(np.max(np.abs(z[:,:,ix]-by["prior"][1][:,:,ix]))),
                          changed=diff["prior_change"],rms=diff["score_error"]))
            hits = allocate({k:(by[k][0][:,:,ix]==actual[:,:,ix]).astype(float) for k in FACTORS})
            support = allocate({k:(by[k][1][:,:,ix]*actual[:,:,ix]) for k in FACTORS})
            if group=="cross":
                contrast = allocate({k:split(by[k][1],actual)[ix] for k in FACTORS})
            for j,term in enumerate(("question","boundaries","digits")):
                per_image = hits[j].sum((1,2))
                parts.append(dict(**meta,term=term,size=len(roles["rows"][("100","010","001")[j]]),
                            net=hits[j].sum(),margin=support[j].mean(),
                            conditional=contrast[j].mean() if group=="cross" else "",
                            better=int((per_image>1e-8).sum()),worse=int((per_image< -1e-8).sum())))
    return av,values,parts,checks


def main():
    ids = parents()
    m,data,roles,pref = get(ids)
    av,values,parts,checks = report(m,data,roles)
    for k,rows in (("read",av),("depend",values),("parts",parts),("checks",checks)):
        table(k+".csv",rows)
    dump_metrics([metric("contextual text "+m,"mmad",v["arm"],"conditional image contrast",v["conditional"],
                         "logit","depend.csv") for v in values if v["task"]=="all"])
    save("summary.json",dict(inputs=ids,model=m,roles=roles,n=len(data),pre_min=min(pref),pre_max=max(pref),
              self_valid=sum(self in p for g,p,self in data),self_skipped=sum(self not in p for g,p,self in data)))


if __name__=="__main__":
    main()
