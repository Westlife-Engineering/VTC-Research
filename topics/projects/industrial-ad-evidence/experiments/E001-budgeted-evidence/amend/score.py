"""OF01. Agreement with the draft vs. visual discrimination and selective correction."""
from collections import defaultdict
from itertools import combinations,product

import numpy as np

from amend.design import LETTERS,desired,index,parse,questions,spec
from amend.panel import SETS,queries,select
from amend.read import CAP,METHODS,SIZE
from common import expired,parent_file,read_jsonl,save,sha
from multitask.grade import bootstrap
from reallocateqa.multiread import locations,pieces
from scorecard import dump_metrics,metric,parents,read,table

EXTRA = ("blind","gold")
TASKS = ("kind","where","joint","edit")
CONTRAST = (("mean","full"),("detail","full"),("detail","mean"),("peak","mean"),("peak","detail"))


def join(ids):
    panel,*runs = ids[:3]
    truth = read_jsonl(parent_file(panel,"labels.jsonl"))
    assert truth==select(read(panel)["inputs"][0])
    labels = {t["ticket"]:t for t in truth}
    rows,checks = [],[]
    models = set()
    for j,run in enumerate(runs):
        h = read(run)
        assert h["n"]==36 and int(h["fold"])==j and h["inputs"][0]==panel
        assert h["cap"]==CAP and h["sizes"]==SIZE and h["words"]==LETTERS and h["calls"]==477
        assert len(h["checks"])==24 and len(set(h["tokens"]))==4
        models.add(h["model"])
        checks.extend(h["checks"])
        control = read(run,"controls.json")
        jobs = [r for r in queries(panel) if list(SETS).index(r["category"])%2==j]
        for d,r in zip(read_jsonl(parent_file(run,"edits.jsonl")),jobs,strict=True):
            expired()
            t = labels.pop(d["ticket"])
            c = t["category"]
            assert d["ticket"]==r["ticket"] and r["category"]==c
            assert d["image"]==r["sha256"]==t["image"] and d["reference"]==r["reference_sha256"]
            assert h["questions"][c]==questions(c)
            assert all(len(x["ids"])==SIZE[k] for k,x in d["arms"].items())
            peak = sorted(sorted(range(196),key=lambda i:-d["values"][i])[:16])
            detail = [s[0] for s,b in pieces(locations(d["values"])["own"],"hot")]
            assert d["arms"]["detail"]["ids"]==detail and d["arms"]["peak"]["ids"]==peak
            assert d["arms"]["full"]["ids"]==list(range(196))
            assert d["arms"]["mean"]["ids"]==[14*y+x for y,x in product(range(0,14,2),repeat=2)]
            code = 2*t["defect"]+t["where"]
            arms = {k:v["answers"] for k,v in d["arms"].items()}
            arms["blind"],arms["gold"] = control[c]["-1"],control[c][str(code)]
            assert all(set(a)==set(questions(c)) for a in arms.values())
            rows.append((c,t["order"],code,arms,t["area"]))
    assert len(rows)==72 and len(models)==1 and not labels
    return models.pop(),rows,checks


def analyze(z,code):
    flags,readout,logits = {},{},{}
    for key,y in z.items():
        task,r,d,n = spec(key)
        a = parse(key,y)
        u = desired(key,code)
        v = np.array(y["scores"][:n])
        assert len(v)==n and np.isfinite(v).all() and 0<len(y["tokens"])<=CAP
        if r:
            v = v[::-1]
        flags[key] = int(a==u)
        readout[key] = a
        logits[key] = v
    predicted = {}
    for r in range(2):
        named,side = readout["kind"+str(r)],readout["where"+str(r)]
        predicted[r] = -1 if min(named,side)<0 else named*2+side
    out = dict(fields=sum(p==code for p in predicted.values()),both_fields=int(all(p==code for p in predicted.values())),
               solid=int(all(flags[k] for k in flags if k.startswith("joint"))),
               edit_all=int(all(flags[k] for k in flags if k.startswith("edit"))),
               fields_valid=sum(p>=0 for p in predicted.values()),
               fields_match=sum(p>=0 and p==readout["joint"+str(r)] for r,p in predicted.items()),
               class_read=sum(flags["kind"+str(i)] for i in range(2)),loc_read=sum(flags["where"+str(i)] for i in range(2)))
    for bit,tag in ((2,"type"),(1,"place")):
        for err in (False,True):
            need = [k for k in z if k.startswith("edit") and bool(desired(k,code)&bit)==err]
            assert len(need)==4
            out[tag+("_fix" if err else "_keep")] = sum(readout[k]>=0 and bool(readout[k]&bit)==err for k in need)
    edits = [k for k in z if k.startswith("edit")]
    out.update(dict(
        unchanged=sum(readout[k]==0 for k in edits),
        both_changed=sum(readout[k]==3 for k in edits),
        consistent=sum(readout[k]>=0 and (readout[k]^spec(k)[2])==predicted[spec(k)[1]] for k in edits),
        strategy=sum(flags[k] for k in edits if predicted[spec(k)[1]]==code),
        possible=4*out["fields"],
        unique=sum(all(readout[f"edit{r}.{i}"]>=0 for i in range(4)) and
                   len({readout[f"edit{r}.{i}"]^i for i in range(4)})==1 for r in range(2)),
        true_unique=sum(all(flags[f"edit{r}.{i}"] for i in range(4)) for r in range(2))))
    return flags,readout,logits,out


def evaluate(data,m):
    groups = [(q,[r for r in data if q=="all" or r[0]==q or SETS[r[0]][0]==q]) for q in ("all","x","y",*SETS)]
    counts,edits,decisions,signal,moves,metrics = [],[],[],[],[],[]
    for group,rows in groups:
        expired()
        n = len(rows)
        base = dict(model=m,group=group,images=n)
        codes = np.array([r[2] for r in rows])
        idx = bootstrap([r[0]+"/"+str(r[2]) for r in rows])
        scores = {}
        for arm in (*METHODS,*EXTRA):
            meta = dict(**base,arm=arm)
            obs = [a[arm] for c,i,t,a,v in rows]
            values = [analyze(z,k) for z,k in zip(obs,codes,strict=True)]
            y = [q[0] for q in values]
            pred = [q[1] for q in values]
            z = [q[2] for q in values]
            details = [q[3] for q in values]
            decisions.append(dict(**meta,**{k:sum(q[k] for q in details) for k in details[0]}))
            scores[arm] = {}
            for task in TASKS:
                keys = [k for k in y[0] if k.startswith(task)]
                hits = np.array([[q[k] for k in keys] for q in y])
                forecasts = np.array([[q[k] for k in keys] for q in pred])
                first = np.array([[np.argmax(u[k])==desired(k,t) and np.count_nonzero(u[k]==max(u[k]))==1
                                    for k in keys] for t,u in zip(codes,z,strict=True)])
                stable = int(((forecasts[:,:len(keys)//2]==forecasts[:,len(keys)//2:])&
                             (forecasts[:,:len(keys)//2]>=0)).sum())
                counts.append(dict(**meta,task=task,n=hits.size,hit=hits.sum(),whole=hits.all(1).sum(),
                                   valid=(forecasts>=0).sum(),strict=first.sum(),stable=stable))
                scores[arm][task] = hits,forecasts
                if group=="all":
                    metrics.append(metric("repair "+m+" "+task,"mmad",arm,"correct",hits.sum(),"count","answers.csv"))
                for bit,tag in ((2,"type"),(1,"place")):
                    if (task,bit) in (("kind",1),("where",2)):
                        continue
                    ds = []
                    for i,j in combinations(range(n),2):
                        if rows[i][0]!=rows[j][0] or codes[i]^codes[j]!=bit:
                            continue
                        local = []
                        for k in keys:
                            a,b = desired(k,codes[i]),desired(k,codes[j])
                            u,w = z[i][k],z[j][k]
                            d = ((u[a]-u[b])-(w[a]-w[b]))/2
                            local.append((d,float(d>0)+.5*(d==0),int(y[i][k] and y[j][k]),
                                         int(pred[i][k]!=pred[j][k])))
                        ds.append(np.mean(local,0))
                    assert len(ds)==n//2*3
                    sig,rank,both,ch = np.mean(ds,0)
                    signal.append(dict(**meta,task=task,vary=tag,pairs=len(ds),gap=sig,rank=rank,both=both,change=ch))
            for err,label in enumerate(("none","place","type","both")):
                keys = [[k for k in g if k.startswith("edit") and desired(k,t)==err] for g,t in zip(y,codes,strict=True)]
                assert all(len(g)==2 for g in keys)
                u = np.array([[p[k] for k in kk] for p,kk in zip(pred,keys,strict=True)])
                edits.append(dict(**meta,error=label,n=u.size,hit=int((u==err).sum()),dual=int((u==err).all(1).sum()),
                    neither=int((u==0).sum()),side=int((u==1).sum()),kind=int((u==2).sum()),
                    both=int((u==3).sum()),invalid=int((u<0).sum())))
        for a,b in CONTRAST:
            for k in TASKS:
                u,x = scores[a][k]
                v,y = scores[b][k]
                delta = u-v
                lo,hi = np.percentile(delta.sum(1)[idx].sum(1),[2.5,97.5])
                moves.append(dict(**base,task=k,arm=a,base=b,n=u.size,change=(x!=y).sum(),gain=(delta>0).sum(),
                                 loss=(delta<0).sum(),net=delta.sum(),lo=lo,hi=hi))
    return counts,edits,decisions,signal,moves,metrics


def main():
    ids = parents()
    m,rows,audit = join(ids)
    a,b,c,d,e,report = evaluate(rows,m)
    for name,items in (("answers",a),("edits",b),("decisions",c),("signal",d),("moves",e)):
        table(name+".csv",items)
    dump_metrics(report)
    save("summary.json",dict(inputs=ids,n=len(rows),model=m,checks=len(audit),top=sum(x["top_match"] for x in audit),
                             peak_error=max(x["diff"] for x in audit),seed=2481,bootstrap=4096))


if __name__=="__main__":
    main()
