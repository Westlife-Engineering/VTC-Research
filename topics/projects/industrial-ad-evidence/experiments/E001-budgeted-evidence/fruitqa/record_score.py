"""NO03. Route the same six downstream questions through a record made before any of them arrived."""
import numpy as np

from common import parent_file,read_jsonl,save
from fruitqa.design import KEYS,NUMERIC,DECISIONS,parse
from fruitqa.mass_score import assemble,ARMS
from fruitqa.record import VALUES,header
from scorecard import parents,read,table,metric,dump_metrics

ROUTES = {"direct":DECISIONS,"record":("both",),"reverse":("reverse",),"separate":NUMERIC[:2],
          "sum":NUMERIC,"bag":("both","reverse","total"),"gold":(),"swap":()}
ALL = ("full",)+ARMS+("small","blind")


def compute(x):
    if x is None:
        return {q:"" for q in DECISIONS}
    a,b = x
    bits = (a>b,b>a,a==b,min(a,b)>0,a+b==2,a+b==3)
    return dict(zip(DECISIONS,["Yes" if z else "No" for z in bits],strict=True))


def decide(a,b,c):
    # All pairs compatible with the one-digit sum instruction, no sample-specific ranges.
    options = [(x,y) for x in range(10) for y in range(10-x)]
    scores = np.array([a[x]+b[y]+c[x+y] for x,y in options])
    return options[int(np.argmax(scores))],int(np.count_nonzero(scores==scores.max())>1)


def plan(route,answers,raw,truth):
    if route=="sum" or route=="bag":
        a,b,c = ROUTES[route]
        return decide(raw[a]["scores"],raw[b]["scores"],raw[c]["scores"])
    if route=="direct":
        return None,0
    if route=="gold":
        return truth,0
    if route=="swap":
        return truth[::-1],0
    parts = [answers[k] for k in ROUTES[route]]
    if not all(parts):
        return None,0
    values = tuple(map(int," ".join(parts).split()))
    assert len(values)==2
    return (values[::-1] if route=="reverse" else values),0


def catalog(run,m):
    h = read(run)
    assert h["model"]==m["model"] and h["tokens"]==m["tokens"] and h["inputs"][0]==m["inputs"][0]
    assert h["keys"]==list(DECISIONS) and h["n"]==h["calls"]==101 and h["cap"]==10
    assert len(h["checks"])==6 and all(r["ok"] for r in h["checks"])
    rows = read_jsonl(parent_file(run,"catalog.jsonl"))
    lookup = {}
    for v,r in zip(VALUES,rows,strict=True):
        assert (tuple(r["fields"]) if r["fields"] is not None else None)==v and r["header"]==header(v)
        outputs = {k:parse(k,t["raw"]) for k,t in zip(DECISIONS,r["answers"],strict=True)}
        assert len(r["templates"])==len(r["text"])==6
        lookup[v] = (outputs,sum(r["text"]),sum(len(y["tokens"]) for y in r["answers"]))
    return lookup


def costs(raw,mass):
    seq = read_jsonl(parent_file(raw,"read.jsonl"))
    x = read_jsonl(parent_file(mass,"mass.jsonl"))
    blind = read(raw,"blind.json")
    rows = []
    for i,j in zip(seq,x,strict=True):
        assert i["ticket"]==j["ticket"]
        details = dict(i["arms"])
        details.update(j["arms"])
        details["blind"] = blind
        row = {}
        for key,a in details.items():
            row[key] = {t:np.array([len(a["selected"]),n,len(z["tokens"])]) for t,n,z in
                         zip(KEYS,a["text"],a["answers"],strict=True)}
        rows.append((i["ticket"],row))
    return rows


def evaluate(data,ledger,lookup):
    result,detail,comparison = [],[],[]
    for k in ALL:
        y = np.array([[r["truth"][q] for q in DECISIONS] for r in data])
        direct = np.array([[r["answers"][k][q] for q in DECISIONS] for r in data])==y
        for name,inputs in ROUTES.items():
            if k!="full" and name in ("gold","swap"):
                continue
            n = len(data)
            record,language,rules,amount = [],[],[],[]
            equal,ties = [],0
            for r,(ticket,cost) in zip(data,ledger,strict=True):
                assert r["ticket"]==ticket
                pair,tie = plan(name,r["answers"][k],r["raw"][k],r["qty"])
                eq = pair==r["qty"]
                record.append(pair)
                equal.append(eq)
                ties+=tie
                msg,text,gen = lookup[pair]
                if name=="direct":
                    msg = r["answers"][k]
                    text = gen = 0
                language.append([msg[q] for q in DECISIONS])
                rules.append([compute(pair)[q] for q in DECISIONS])
                summed = sum((cost[k][q] for q in inputs),start=np.zeros(3,dtype=int))
                amount.append([*summed,text,gen])
            equal = np.array(equal)
            for mode,value in (("llm",language),("logic",rules)):
                if name=="direct" and mode=="logic":
                    continue
                entries = np.asarray(value)
                hit = entries==y
                all_ok = hit.all(1)
                if name=="direct":
                    assert (direct==hit).all()
                if mode=="logic":
                    assert all_ok[equal].all()
                if name=="gold":
                    assert equal.all()
                v,c,g,t,h = np.sum(amount,axis=0).tolist()
                arm = "oracle" if name in ("gold","swap") else k
                result.append(dict(arm=arm,route=name,mode=mode,n=n,correct_fields=int(equal.sum()) if name!="direct" else "",
                     valid_fields=sum(x is not None for x in record) if name!="direct" else "",ties=ties,
                     rel=int(hit[:,:3].all(1).sum()),work=int(hit[:,3:].all(1).sum()),six=int(all_ok.sum()),
                     hit=int(hit.sum()),valid=int((entries!="").sum()),six_given=int((all_ok&equal).sum()),
                     six_wrong=int((all_ok&~equal).sum()),visual_rows=v,input_text=c+(t if mode=="llm" else 0),
                     generated=g+(h if mode=="llm" else 0),question_calls=n*(len(inputs)+(6 if mode=="llm" and name!="direct" else 0))))
                for z,q in enumerate(DECISIONS):
                    detail.append(dict(arm=arm,route=name,mode=mode,task=q,n=n,
                                       hit=int(hit[:,z].sum()),valid=int((entries[:,z]!="").sum())))
                if name not in ("gold","swap","direct"):
                    comparison.append(dict(arm=k,route=name,mode=mode,n=n,total=6*n,
                       rescue=int((hit&~direct).sum()),loss=int((direct&~hit).sum()),
                       six_gain=int((all_ok&~direct.all(1)).sum()),six_loss=int((direct.all(1)&~all_ok).sum())))
    return result,detail,comparison


def main():
    ids = parents()
    data,h = assemble(ids)
    lookup = catalog(ids[4],h)
    result,detail,moves = evaluate(data,costs(ids[1],ids[3]),lookup)
    table("record.csv",result)
    table("questions.csv",detail)
    table("moves.csv",moves)
    dump_metrics([metric("inventory reuse "+h["model"],"mmad",v["arm"]+"."+v["route"],
                         "six",v["six"],"correct","record.csv")
                  for v in result if v["mode"]=="llm" and v["arm"] in ("full","mean","raster")])
    save("summary.json",dict(inputs=ids,n=len(data),model=h["model"],methods=ALL,
                             lookup=len(lookup),routes=ROUTES,cost="no sharing, no padding, replayed original outputs"))


if __name__=="__main__":
    main()
