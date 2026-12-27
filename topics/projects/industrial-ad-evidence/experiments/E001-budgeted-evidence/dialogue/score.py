"""OB01. Conditional image information in otherwise identical visible transcripts."""
import numpy as np

from common import expired,parent_file,read_jsonl,save,sha
from dialogue.read import history,FIELDS,ARMS,SOURCES,WORDS
from fruitqa.design import DECISIONS,qa,parse,targets,images
from scorecard import dump_metrics,metric,parents,table,read

SETS = dict(all=range(6),compare=range(3),rule=range(3,6),
            **{q:(j,) for j,q in enumerate(DECISIONS)})


def truth(field):
    a,b = map(int,field.split())
    return np.array([1 if v else -1 for v in (a>b,b>a,a==b,min(a,b)>0,a+b==2,a+b==3)])


def decode(seq):
    assert len(seq)==len(DECISIONS) and all(0<len(p["tokens"])<=10 for p in seq)
    z = np.array([p["scores"] for p in seq])
    assert np.isfinite(z).all() and z.shape==(6,2)
    resp = [parse(k,p["raw"]) for k,p in zip(DECISIONS,seq,strict=True)]
    signs = np.array([{"Yes":1,"No":-1,"":0}[v] for v in resp])
    return signs,z[:,0]-z[:,1]


def check(ids):
    panel,source,*parts = ids[:4]
    h = read(source)
    assert h["panel"]==panel
    rows = images(panel)
    old = read_jsonl(parent_file(source,"read.jsonl"))
    gold = read_jsonl(parent_file(panel,"targets.jsonl"))
    assert len(old)==len(rows)==len(gold)==19
    assert read(panel)["targets"]==sha(parent_file(panel,"targets.jsonl").read_bytes())
    assert set(FIELDS)=={targets(*d["qty"])["both"] for d in gold}
    data = {}
    pure = {}
    templates = {}
    inspect = []
    costs = []
    for part in parts:
        meta = read(part)
        j = meta["index"]
        assert meta["model"]==h["model"] and meta["prior"]==source and meta["stride"]==2
        assert meta["keys"]==list(DECISIONS) and meta["fields"]==list(FIELDS)
        assert meta["tokens"]==[9454,2753] and meta["words"]==list(WORDS)
        assert meta["arms"]==list(ARMS) and meta["prompt"]==qa()["both"]
        assert meta["questions"]==[qa()[t] for t in DECISIONS] and meta["cap"]==10
        assert len(meta["checks"])==len(meta["storage"])==8
        for row in meta["checks"]:
            inspect.append(dict(shard=j,**row))
        if costs:
            assert costs==meta["storage"]
        else:
            costs = meta["storage"]
        for field,hashes in meta["templates"].items():
            assert templates.setdefault(field,hashes)==hashes
        src = read_jsonl(parent_file(part,"dialogue.jsonl"))
        assert len(src)==meta["n"]==len(rows[j::2])
        for k,r in enumerate(src):
            expired()
            i = j+2*k
            assert i not in data and r["ticket"]==gold[i]["ticket"]==rows[i]["ticket"]==old[i]["ticket"]
            assert r["image"]==rows[i]["sha256"]==old[i]["sha256"]
            value = targets(*gold[i]["qty"])
            assert truth(value["both"]).tolist()==[1 if value[x]=="Yes" else -1 for x in DECISIONS]
            observations = {}
            for name in SOURCES:
                self = history(old[i],name)
                cell = r["answers"][name]
                assert set(cell)==set((*FIELDS,self))
                for field,out in cell.items():
                    assert tuple(out)==ARMS
                    assert field in meta["templates"] and pure.setdefault(field,out["blind"])==out["blind"]
                observations[name] = (self,{f:{a:decode(y) for a,y in z.items()} for f,z in cell.items()})
            data[i] = (value["both"],observations)
    assert len(data)==len(rows)
    return h["model"],[data[i] for i in range(len(rows))],costs,inspect


def split(y,labels):
    """Difference between conditional means given opposing truth values, per task."""
    assert y.shape==labels.shape and y.ndim==3
    def avg(sign):
        b = labels==sign
        return (y*b).sum((0,1))/b.sum((0,1))
    return avg(1)-avg(-1)


def quantities(c,record,y,z,index):
    q = np.array(index)
    c,record,y,z = [a[:,:,q] for a in (c,record,y,z)]
    valid = record!=0
    conflict = (record!=c)&valid
    right = y==c
    follow = valid&(y==record)
    return dict(n=c.size,correct=int(right.sum()),whole=int(right.all(-1).sum()),
                record=int(follow.sum()),record_valid=int(valid.sum()),answered=int((y!=0).sum()),
                conflict=int(conflict.sum()),by_image=int((conflict&right).sum()),
                by_text=int((conflict&follow).sum()),margin=float((z*c).mean()))


def score(data,m):
    fields = [truth(t) for t,d in data]
    ref = np.array(fields)[:,None,:]
    written = np.array([truth(f) for f in FIELDS])[None,:,:]
    a,b = np.broadcast_arrays(ref,written)
    n,r,q = a.shape
    assert (n,r,q)==(19,8,6)
    counts,deltas,sharing,projection,metrics = [],[],[],[],[]
    all_obs = {}
    for name in SOURCES:
        self = [d[name][0] for t,d in data]
        txt = [parse("both",u) for u in self]
        field_ok = sum(t==f for (t,d),f in zip(data,txt,strict=True))
        all_obs[name] = {}
        for arm in ARMS:
            info = dict(model=m,method=name,arm=arm)
            vals = [d[name][1] for t,d in data]
            def assemble(lines):
                tmp = [[v[f][arm] for f in ff] for v,ff in zip(vals,lines,strict=True)]
                y = np.array([[row[0] for row in x] for x in tmp])
                z = np.array([[row[1] for row in x] for x in tmp])
                assert y.shape==z.shape
                return y,z
            fixed,z0 = assemble([FIELDS]*n)
            d_img = split(z0,a)
            d_rec = split(z0,b)
            # Every report is paired with every photo. Text and image interventions are orthogonal.
            image = z0.mean(1,keepdims=True)
            note = z0.mean(0,keepdims=True)
            base = z0.mean((0,1),keepdims=True)
            v_image = ((image-base)**2).mean((0,1))
            v_note = ((note-base)**2).mean((0,1))
            v_both = ((z0-image-note+base)**2).mean((0,1))
            assert np.allclose(v_image+v_note+v_both,z0.var((0,1)))
            for key,j in SETS.items():
                ix = list(j)
                def rms(v):
                    return np.sqrt(v[ix].mean())
                projection.append(dict(**info,task=key,img=float(d_img[ix].mean()),text=float(d_rec[ix].mean()),
                       img_rms=rms(v_image),text_rms=rms(v_note),int_rms=rms(v_both),
                       img_varies=int((fixed[:,:,ix].max(0)!=fixed[:,:,ix].min(0)).sum()),by_image=r*len(ix),
                       txt_varies=int((fixed[:,:,ix].max(1)!=fixed[:,:,ix].min(1)).sum()),by_text=n*len(ix)))
            for kind in ("cross","gold","self"):
                if kind=="cross":
                    x,t,y,z = a,b,fixed,z0
                elif kind=="gold":
                    x = t = ref
                    y,z = assemble([[f] for f,d in data])
                else:
                    x = ref
                    t = np.array([truth(f) if f else [0]*6 for f in txt])[:,None,:]
                    y,z = assemble([[f] for f in self])
                all_obs[name][arm,kind] = x,t,y,z
                for task,idx in SETS.items():
                    g = quantities(x,t,y,z,idx)
                    counts.append(dict(**info,condition=kind,task=task,fields=field_ok if kind=="self" else "",**g))
                    if kind=="self" and task in ("compare","rule","all"):
                        metrics.append(metric("two turn "+m+" "+task,"mmad",name+"."+arm,
                                   "own history correct",g["correct"],"count","read.csv"))
        expired()
    for method in SOURCES:
        tests = [(method,i,method,j) for i,j in (("evict","blind"),("late","blind"),
                              ("live","blind"),("live","evict"),("live","late"),("evict","late"))]
        if method=="mean":
            tests += [("mean",k,"full",k) for k in ARMS]
        for new,i,old,j in tests:
            for condition in ("cross","gold","self"):
                x,t,y,z = all_obs[new][i,condition]
                _,_,prev,w = all_obs[old][j,condition]
                for label,ix in list(SETS.items())[:3]:
                    diff = (y==x).astype(int)-(prev==x)
                    u = diff[:,:,ix]
                    d = y[:,:,ix]!=prev[:,:,ix]
                    effects = (z[:,:,ix]-w[:,:,ix])*x[:,:,ix]
                    deltas.append(dict(model=m,method=new,arm=i,baseline=old,base=j,condition=condition,task=label,
                      n=u.size,gain=int((u>0).sum()),loss=int((u<0).sum()),change=int(d.sum()),
                      images=int(d.any((1,2)).sum()),rms=float(np.sqrt((effects**2).mean())),margin=float(effects.mean())))
        for condition in ("gold","self","cross"):
            x,t,raw,z = all_obs[method]["live",condition]
            _,_,evc,c = all_obs[method]["evict",condition]
            _,_,no,w = all_obs[method]["blind",condition]
            _,_,late,p = all_obs[method]["late",condition]
            for task,ix in SETS.items():
                def align(a,b):
                    return int((a[:,:,ix]==b[:,:,ix]).sum())
                sharing.append(dict(model=m,method=method,condition=condition,task=task,n=raw[:,:,ix].size,
                      retained=align(raw,evc),independent=align(raw,no),late=align(raw,late),
                      interaction=float(np.mean((z-c-p+w)[:,:,ix]*x[:,:,ix]))))
    return counts,deltas,sharing,projection,metrics


def main():
    ids = parents()
    m,rows,costs,checks = check(ids)
    counts,deltas,sharing,projection,metrics = score(rows,m)
    for name,data in (("read",counts),("moves",deltas),("transport",projection),("agreement",sharing),
                      ("storage",costs),("checks",checks)):
        table(name+".csv",data)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=ids,model=m,n=len(rows),fields=FIELDS,tasks=DECISIONS,arms=ARMS,
                    maxerr=max(t["error"] for t in checks),checks=len(checks),first_ok=sum(t["top"] for t in checks)))


if __name__=="__main__":
    main()
