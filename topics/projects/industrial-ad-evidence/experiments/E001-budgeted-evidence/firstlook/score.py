"""OD01. Task retention, image-specific behavior, and same-length text-role comparisons."""
from itertools import combinations

import numpy as np

from common import expired,parent_file,read_jsonl,save,sha
from firstlook.read import PHRASES,MODES,AREAS,METHODS,RECORD,scenario
from fruitqa import design as fruit
from slotqa import measure as bottle
from slotqa.design import panel
from scorecard import dump_metrics,metric,parents,read,table


def verify(ids):
    base,frozen = ids[:2]
    h = read(ids[2])
    dom,m = h["domain"],h["model"]
    qs,words = scenario(dom)
    f = dom=="fruit"
    all_ = fruit.images(frozen) if f else panel(frozen)
    records = read_jsonl(parent_file(base,"read.jsonl"))
    if f:
        truth_path = parent_file(frozen,"targets.jsonl")
        assert sha(truth_path.read_bytes())==read(frozen)["targets"]
        shards = ("all",)
    else:
        truth_path = parent_file(ids[4],"labels.jsonl")
        assert sha(truth_path.read_bytes())==read(ids[4])["labels"]
        shards = ("0","1")
    labels = read_jsonl(truth_path)
    assert len(records)==len(all_)==len(labels)==(19 if f else 60)
    results = {}
    checks = []
    pure = {}
    for j,shard in enumerate(shards):
        run = ids[2+j]
        t = read(run)
        assert t["base"]==base and t["inputs"][0]==frozen and t["shard"]==shard
        assert t["methods"]==list(METHODS) and t["modes"]==list(MODES) and t["record"]==RECORD
        assert t["keys"]==list(qs) and t["questions"]==qs and t["words"]==list(words)
        assert all(t[k]==h[k] for k in ("domain","model","cues","chats","storage","rows","tokens","cap"))
        assert h["tokens"]==read(base)["tokens"] and t["cap"]==10
        cue = [t["cues"][k] for k in MODES]
        assert cue[0]["loc"]==cue[1]["loc"] and sorted(cue[0]["ids"])==sorted(cue[1]["ids"])
        assert all(len(t["rows"][k])==8 for k in AREAS)
        for row in t["checks"]:
            checks.append(dict(shard=shard,**{k:row[k] for k in ("cue","arm","k","top","error")}))
        raw = read_jsonl(parent_file(run,"questions.jsonl"))
        assert len(raw)==t["n"]==len(all_[j::len(shards)])
        for i,d in enumerate(raw):
            expired()
            index = i*len(shards)+j
            x,y,z = all_[index],labels[index],records[index]
            assert x["ticket"]==y["ticket"]==z["ticket"]==d["ticket"]
            assert x["sha256"]==d["sha256"]==z["sha256"]
            assert d["visual"]==(z["meta"]["392"]["native"] if f else z["arms"]["full"]["visual"])
            targets = fruit.targets(*y["qty"]) if f else bottle.gold(y["slots"])
            state = targets["both"] if f else y["slots"]
            assert index not in results and tuple(d["answers"])==MODES
            arms = {}
            for k,v in d["answers"].items():
                assert pure.setdefault(k,v["blind"])==v["blind"] and list(v)==list(METHODS)
                arms.update({k+"."+method:dict(zip(qs,u,strict=True)) for method,u in v.items()})
            for method in ("full","mean"):
                native = z["arms"][method]["answers"]
                arms["direct."+method] = dict(zip(qs,native,strict=True)) if f else native
            results[index] = (targets,state,arms)
    return h,[results[i] for i in range(len(all_))],checks


def target(k,s,dom):
    """Letter or first digit. An empty model output never participates as a gold key."""
    if dom=="fruit":
        return s.split()[0]
    if k=="reverse":
        return "EDCBA"["ABCDE".index(s)]
    return s


def measures(pred,scores,truth,token):
    """Uniform average over unordered pairs with different original response prefixes."""
    assert len(pred)==len(scores)==len(truth)==len(token)
    n = len(pred)
    correct = sum(a==b for a,b in zip(pred,truth,strict=True))
    wrong = sum(a==b for i,a in enumerate(pred) for j,b in enumerate(truth) if i!=j)/(n-1)
    pairs = []
    for i,j in combinations(range(n),2):
        x,y = token[i],token[j]
        if x==y:
            continue
        d = ((scores[i,x]-scores[i,y])-(scores[j,x]-scores[j,y]))/2
        pairs.append((d,float(d>0)+.5*(d==0),int(pred[i]==truth[i] and pred[j]==truth[j])))
    assert pairs
    m,r,h = np.mean(pairs,axis=0)
    return dict(n=n,hit=correct,wrong=wrong,excess=correct-wrong,unique=len(set(pred)),valid=n-pred.count(""),
                different=len(pairs),shift=m,rank=r,joint=h)


def score(h,data):
    dom = h["domain"]
    qs,words = scenario(dom)
    f = dom=="fruit"
    records = {}
    answers,pairs,metrics = [],[],[]
    for arm in data[0][2]:
        cue,name = arm.split(".")
        expired()
        info = dict(domain=dom,model=h["model"],cue=cue,method=name)
        by = {}
        for k in qs:
            gt = [g[k] for g,s,d in data]
            cols = [words.index(target(k,a,dom)) for a in gt]
            a = [d[arm][k] for g,s,d in data]
            assert all(0<len(u["tokens"])<=10 for u in a)
            y = [fruit.parse(k,u["raw"]) if f else bottle.parse(k,u) for u in a]
            y = ["" if p=="?" else p for p in y]
            z = np.array([u["scores"] for u in a])
            assert z.shape==(len(data),len(words)) and np.isfinite(z).all()
            measure = measures(y,z,gt,cols)
            answers.append(dict(**info,task=k,**measure))
            by[k] = (np.array(y),np.array(gt),measure)
        records[arm] = by
    groups = (dict(all=tuple(qs),singles=fruit.NUMERIC[:2],digits=fruit.NUMERIC,
                   both=fruit.RECORD,rule=fruit.DECISIONS[3:],compare=fruit.DECISIONS[:3]) if f else
              dict(all=tuple(qs),count=("count",),two=("upper","lower"),fields=("count","upper","lower","above"),
                   above=("above",),orders=("action","reverse")))
    tabledata = []
    for group,keys in groups.items():
        states = {}
        for arm,stats in records.items():
            cue,name = arm.split(".")
            pred = np.stack([stats[k][0] for k in keys],axis=1)
            truth = np.stack([stats[k][1] for k in keys],axis=1)
            hits = pred==truth
            n = hits.size
            joined = hits.all(1)
            states[arm] = (pred,hits,joined)
            def avg(k):
                return float(np.mean([stats[q][2][k] for q in keys]))
            tabledata.append(dict(domain=dom,model=h["model"],cue=cue,method=name,task=group,images=len(data),
                           n=n,correct=int(hits.sum()),whole=int(joined.sum()),valid=int((pred!="").sum()),
                           excess=avg("excess")*len(keys),rank=avg("rank"),shift=avg("shift")))
            if group=="all":
                metrics.append(metric("first look "+h["model"]+" "+dom,"mmad",arm,"generated correct",
                             hits.sum(),"count","summary.csv"))
        contrasts = [("attend."+k,"ignore."+k) for k in METHODS]
        for cue in MODES:
            for x,y in (("evict","blind"),("evict","live"),("live","direct.full"),("read_all","evict"),
                    ("target","other"),("target","before"),("target","after"),("named","target")):
                contrasts.append((cue+"."+x,y if "." in y else cue+"."+y))
        for a,b in contrasts:
            x,c,j = states[a]
            y,d,k = states[b]
            pairs.append(dict(domain=dom,model=h["model"],arm=a,base=b,task=group,n=c.size,
                gain=int((c&~d).sum()),loss=int((d&~c).sum()),change=int((x!=y).sum()),
                images=int((x!=y).any(1).sum()),whole_gain=int((j&~k).sum()),whole_loss=int((k&~j).sum())))
    return answers,tabledata,pairs,metrics


def main():
    ids = parents()
    h,data,checks = verify(ids)
    a,b,p,m = score(h,data)
    for k,z in (("tasks",a),("summary",b),("moves",p),("cost",h["storage"]),("checks",checks)):
        table(k+".csv",z)
    dump_metrics(m)
    save("summary.json",dict(inputs=ids,n=len(data),domain=h["domain"],model=h["model"],rows=h["rows"],
           cues=h["cues"],count=len(checks),top=sum(r["top"] for r in checks),
           maxerr=max(r["error"] for r in checks),pairs="different first target only"))


if __name__=="__main__":
    main()
