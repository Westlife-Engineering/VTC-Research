"""OM01. Change the guide, change the photo, or reverse its description. All ignored bands retained."""
import re
import numpy as np

from amend.panel import SETS,queries
from common import expired,parent_file,read_jsonl,save
from gauge.inner import ALL,targets
from gauge.panel import locate,coordinates
from gauge.read import ARMS,LIMIT,questions
from scorecard import dump_metrics,metric,parents,read,table
from unprompted.rubric import classify

METHODS = (*ARMS,"blind")
CODES = ("front","back")
METRICS = ("spoken","literal","number","middle","middle_line","inward")
ZONES = {"middle":[50],"inner":[40,60],"outer":[25,75],"off":[25,40,60,75],"all":list(ALL)}


def join(ids):
    base,panel = ids[:2]
    truth = locate(panel)
    assert read(panel)["inputs"][0]==base and truth==coordinates(base)
    q = queries(base)
    result = {}
    models,checks = set(),[]
    for f,rid in enumerate(ids[2:4]):
        h = read(rid)
        assert h["inputs"][0]==base and h["part"]==str(f) and h["n"]==36 and h["calls"]==150
        assert h["cap"]==LIMIT and len(h["checks"])==12 and h["arms"]==list(ARMS)
        checks.extend(h["checks"])
        models.add(h["model"])
        ctrl = read(rid,"blind.json")
        selected = [i for i,r in enumerate(q) if list(SETS).index(r["category"])%2==f]
        templates = {}
        for i,z in zip(selected,read_jsonl(parent_file(rid,"guide.jsonl")),strict=True):
            expired()
            x = q[i]
            c = x["category"]
            assert x["ticket"]==z["ticket"]==truth[i]["ticket"] and x["sha256"]==z["digest"]
            assert c==truth[i]["category"] and h["questions"][c]==questions(c)
            assert templates.setdefault(c,z["templates"])==z["templates"]
            assert tuple(z["arms"])==ARMS
            answers = dict(z["arms"],blind=ctrl[c])
            for a in answers.values():
                assert set(a)==set(questions(c))
                assert all(0<len(v["tokens"])<=LIMIT for v in a.values())
            result[i] = truth[i],answers
    assert len(result)==72 and len(models)==1
    return models.pop(),[result[i] for i in range(72)],checks


def numeral(z,j):
    s = z["raw"].strip()
    if z["stop"]=="eos" and re.fullmatch(r"(?:0|[1-9][0-9]?|100)\.?",s):
        x = int(s.rstrip("."))
        return 100-x if j else x
    return None


def side(c,z,conservative=True):
    v = classify(c,"where",z["raw"],z["stop"])
    if conservative and re.search("[0-9%]",z["raw"]):
        return -6
    return v


def axis(d,k):
    return -1 if d is None or d==k else int(d>k)


def unpack(row,j):
    u,answers = row
    c = u["category"]
    y = np.array(targets(u))
    out = {}
    for arm,z in answers.items():
        a = [z[f"line{j}.{k}"] for k in ALL]
        p = [side(c,v) for v in a]
        literal = [side(c,v,False) for v in a]
        d = numeral(z["number"+str(j)],j)
        keys = list(ALL)
        out[arm] = dict(spoken=p,literal=literal,number=[axis(d,k) for k in keys],
             middle=[side(c,z["middle"])]*len(keys),middle_line=[p[2]]*len(keys),
             inward=[axis(50,k) for k in keys],coordinate=d,tokens=[len(v["tokens"]) for v in a],
             digits=[bool(re.search("[0-9%]",v["raw"])) for v in a],cap=[v["stop"]!="eos" for v in a])
    return u,y,out


def metrics(p,y,use):
    n = use.sum()
    known = (p>=0)&use
    good = (p==y)&use
    return dict(n=n,hit=good.sum(),wrong=(known&~good).sum(),valid=known.sum(),omit=n-known.sum(),
                first=((p==0)&use).sum(),second=((p==1)&use).sum())


def regime(p,y):
    """An image qualifies at most once at each offset. Middle must always be unambiguous."""
    assert np.all(y[:,2]>=0)
    valid = y>=0
    center = y[:,2:3]
    same = (y==center)&valid
    same[:,2] = False
    shift = (y!=center)&valid
    both = (p==y)&(p[:,2:3]==center)
    jumped = (p!=p[:,2:3])&(p>=0)&(p[:,2:3]>=0)
    return dict(center=(p[:,2]==y[:,2]).sum(),stay=same.sum(),stay_hit=((p==y)&same).sum(),
         stay_both=(same&both).sum(),false_change=(jumped&same).sum(),switch=shift.sum(),
         switch_hit=((p==y)&shift).sum(),switch_both=(shift&both).sum(),changed=(jumped&shift).sum(),
         complete=(valid.sum(1)==5).sum(),complete_hit=((p==y).all(1)&valid.all(1)).sum(),
         all_clear_correct=((p==y)|~valid).all(1).sum())


def evaluate(m,data):
    lines,segments,stable,coordinates_,changes,flips = [],[],[],[],[],[]
    decoded = [[unpack(t,j) for t in data] for j in (0,1)]
    for group in ("all","x","y",*SETS):
        expired()
        selected = [[z for z in seq if group in ("all",z[0]["axis"],z[0]["category"])] for seq in decoded]
        a = selected[0]
        y = np.stack([z[1] for z in a])
        meta = dict(model=m,group=group,photos=len(y))
        v = y>=0
        truth = np.array([x["center"] for x,g,b in a])
        inward = np.array([axis(50,k) for k in ALL])[None,:]
        for arm in METHODS:
            seen = {}
            for j,seq in enumerate(selected):
                base = dict(**meta,arm=arm,origin=CODES[j])
                def array(t):
                    return np.array([z[2][arm][t] for z in seq])
                d = np.array([-1 if h is None else h for h in array("coordinate")])
                ok = d>=0
                err = d[ok]-truth[ok]
                coordinates_.append(dict(**base,valid=ok.sum(),unique=len(set(d[ok])),equals_50=(d==50).sum(),
                    mae=np.abs(err).mean() if len(err) else "",bias=err.mean() if len(err) else "",
                    center_mae=np.abs(truth-50).mean(),within10=(np.abs(err)<=10).sum()))
                p = array("spoken")
                seen[j] = p
                for i,k in enumerate(ALL):
                    flags = v[:,i]
                    minority = (y[:,i]!=inward[0,i])&flags if k!=50 else np.zeros(len(flags),dtype=bool)
                    lines.append(dict(**base,line=k,**metrics(p[:,i],y[:,i],flags),clear0=(y[:,i]==0).sum(),
                         clear1=(y[:,i]==1).sum(),literal=((array("literal")[:,i]==y[:,i])&flags).sum(),
                         digits=(array("digits")[:,i]&flags).sum(),cap=(array("cap")[:,i]&flags).sum(),
                         tokens=array("tokens")[:,i].sum(),away=minority.sum(),away_hit=((p[:,i]==y[:,i])&minority).sum()))
                for tag in METRICS:
                    pred = array(tag)
                    if group in ("all","x","y") or tag=="spoken":
                        stable.append(dict(**base,method=tag,**regime(pred,y)))
                    if group not in ("all","x","y"):
                        continue
                    for z,k in ZONES.items():
                        use = v&np.isin(ALL,k)[None,:]
                        minority = (inward!=y)&use&(inward>=0)
                        stats = metrics(pred,y,use)
                        segments.append(dict(**base,method=tag,region=z,**stats,
                               away=minority.sum(),away_hit=((pred==y)&minority).sum()))
                if group in ("all","x","y"):
                    for target in ("full","blind"):
                        if target==arm:
                            continue
                        prior = np.array([z[2][target]["spoken"] for z in seq])
                        for region,k in ZONES.items():
                            use = v&np.isin(ALL,k)[None,:]
                            now,old = p==y,prior==y
                            changes.append(dict(**base,other=target,region=region,n=use.sum(),
                               gain=(use&now&~old).sum(),loss=(use&~now&old).sum(),changed=(use&(prior!=p)).sum()))
            x,z = seen[0],seen[1]
            both = (x>=0)&(z>=0)
            for region,k in ZONES.items():
                use = v&np.isin(ALL,k)[None,:]
                flips.append(dict(**meta,arm=arm,region=region,n=use.sum(),both_answered=(both&use).sum(),
                      changed=(use&both&(x!=z)).sum(),both_correct=(use&(x==y)&(z==y)).sum(),
                      only_front=(use&(x==y)&(z!=y)).sum(),only_back=(use&(z==y)&(x!=y)).sum()))
    return lines,segments,stable,coordinates_,changes,flips


def main():
    ids = parents()
    m,data,audit = join(ids)
    tables = evaluate(m,data)
    for name,r in zip(("lines","zones","switch","numbers","moves","origins"),tables,strict=True):
        table(name+".csv",r)
    dump_metrics([metric("relative "+m+" "+x["origin"]+" "+x["region"],"mmad",x["arm"],
                 "side correct",x["hit"],"count","zones.csv") for x in tables[1] if x["group"]=="all" and x["method"]=="spoken"])
    save("summary.json",dict(inputs=ids,n=len(data),model=m,checks=len(audit),
                 top=sum(x["top_match"] for x in audit),error=max(x["diff"] for x in audit)))


if __name__=="__main__":
    main()
