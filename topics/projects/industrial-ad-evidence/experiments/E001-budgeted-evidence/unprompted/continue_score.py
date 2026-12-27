"""OJ02. Score only the model-generated continuation; count words in a supplied prefix separately."""
from itertools import product
import numpy as np

from amend.panel import select
from common import expired,parent_file,read_jsonl,save
from scorecard import dump_metrics,metric,parents,read,table
from unprompted.blind import collect
from unprompted.continue_read import donors,ARMS,BRANCHES,DONORS,LIMIT
from unprompted.fresh_score import measure,change,position,CENTER
from unprompted.rubric import match


def rows(ids):
    lock,base,panel = ids[:3]
    h,data = collect([lock,base])
    labels = {t["ticket"]:t for t in select(read(panel)["inputs"][0]) if t["order"]==0}
    records = donors(data,panel)
    assert h["model"]=="7B" and read(lock)["inputs"][0]==panel
    jobs,audit = {},[]
    for j,rid in enumerate(ids[3:5]):
        v = read(rid)
        assert v["model"]==h["model"] and v["inputs"][0]==lock and v["inputs"][2:4]==[base,panel]
        assert v["conditions"]==list(ARMS) and v["arms"]==list(BRANCHES) and v["cap"]==LIMIT
        assert v["part"]==str(j) and v["n"]==12 and len(v["checks"])==8
        audit.extend(v["checks"])
        for i,item in enumerate(read_jsonl(parent_file(rid,"continue.jsonl"))):
            expired()
            t = 2*i+j
            x,a = data[t]
            src = labels[x["ticket"]]
            assert item["ticket"]==x["ticket"] and item["digest"]==x["sha256"]
            assert item["donors"]==[e[0] for e in records[t]]
            for g in BRANCHES:
                assert tuple(item["arms"][g])==ARMS
                for k,b in item["arms"][g].items():
                    assert (b["prefix"]==0)==(k in ("alone","joint"))
                    assert b["template"]==item["arms"]["full"][k]["template"] or g=="blind"
                    assert 0<len(b["tokens"])<=LIMIT and b["stop"] in ("eos","cap")
            history = {tag:dict(raw=e[1],stop="eos") for tag,e in zip(DONORS,records[t],strict=True)}
            jobs[t] = src,a,item["arms"],history
    assert set(jobs)==set(range(24))
    return list(jobs.values()),audit


def evaluate(data):
    count,contrasts,links,quality = [],[],[],[]
    for group in ("all","x","y"):
        g = [t for t in data if group in ("all",t[0]["axis"])]
        y = np.array([u["where"] for u,a,b,t in g])
        meta = dict(model="7B",group=group,images=len(g))
        answers = {}
        for arm,k in product(BRANCHES,ARMS):
            expired()
            v = [b[arm][k] for u,a,b,t in g]
            z = np.array([position(u["category"],b[arm][k]) for u,a,b,t in g])
            answers[arm,k] = z
            absent_middle = sum(a==-1 and match(CENTER,t["raw"]) for a,t in zip(z,v,strict=True))
            count.append(dict(**meta,arm=arm,task=k,**measure(z,y),center_without_side=absent_middle,
               distinct=len({r["raw"] for r in v}),supplied=sum(r["prefix"] for r in v),
               generated=sum(len(r["tokens"]) for r in v)))
            if k in DONORS:
                d = DONORS.index(k)
                p = np.array([position(u["category"],t[k]) for u,a,b,t in g])
                txtdiff = np.array([t[k]["raw"]!=t["own"]["raw"] for u,a,b,t in g])
                ref = answers[arm,"own"]
                links.append(dict(**meta,arm=arm,source=k,caption_changed=txtdiff.sum(),
                     prefix_names_side=(p>=0).sum(),prefix_matches_donor=(p==(y^(d%2))).sum(),
                     prefix_matches_photo=(p==y).sum(),follows_prefix=((p>=0)&(p==z)).sum(),
                     different_when_same=((~txtdiff)&(z!=ref)).sum(),
                     unmarked_n=(p<0).sum(),unmarked_hit=((p<0)&(z==y)).sum(),
                     follows_donor=(z==(y^(d%2))).sum(),follows_photo=(z==y).sum(),
                     changed_only=((z!=ref)&txtdiff).sum()))
            if k in ("alone","joint"):
                q = "where" if k=="alone" else "KW"
                old = np.array([position(u["category"],a[arm][q]) for u,a,b,t in g])
                quality.append(dict(**meta,arm=arm,task=k,**change(z,old,y),
                    raw_same=sum(a[arm][q]["raw"]==b[arm][k]["raw"] for u,a,b,t in g)))
        comparisons = [((a,k),(b,k)) for a,b in (("mean","full"),("mean","blind"),("full","blind")) for k in ARMS]
        comparisons += [((arm,k),(arm,ref)) for arm in BRANCHES for k,ref in
                   [*((k,"alone") for k in ARMS[1:]),*((k,"joint") for k in ARMS[2:]),
                    *((k,"own") for k in DONORS[1:]),("neutral","own"),("uncertain","own"),
                    ("stem_alone","stem_joint"),("neutral","stem_joint")]]
        for a,b in comparisons:
            contrasts.append(dict(**meta,arm=".".join(a),baseline=".".join(b),**change(answers[a],answers[b],y)))
    return count,contrasts,links,quality


def main():
    ids = parents()
    data,audit = rows(ids)
    tables = evaluate(data)
    for name,r in zip(("answers","moves","donors","repeat"),tables,strict=True):
        table(name+".csv",r)
    dump_metrics([metric("location suffix "+r["arm"],"mmad",r["task"],"correct",r["hit"],"count","answers.csv")
            for r in tables[0] if r["group"]=="all"])
    save("summary.json",dict(inputs=ids,n=len(data),model="7B",checks=len(audit),
                    top=sum(x["top_match"] for x in audit),error=max(x["diff"] for x in audit)))


if __name__=="__main__":
    main()
