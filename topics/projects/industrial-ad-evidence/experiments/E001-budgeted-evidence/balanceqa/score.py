"""OA01. Verify anonymous groups, controls and first-token contrasts via immutable parents."""
import numpy as np

from common import parent_file,read_jsonl,save,sha
from balanceqa.design import WORDS,ARMS,PAIR,SINGLE,PAIRS,NUMBERS,NUTS,load
from balanceqa.evaluate import compare,assign,infer,language,decode_one,contrasts,OPTIONS
from scorecard import read,parents,table,dump_metrics,metric


def outcomes(name,groups):
    rows=[]
    for kind in ("all","fits","unequal","same"):
        cases=[v for z in groups for v in z.values() if kind in ("all",v["category"])]
        assert len(cases)==len(groups)*(12 if kind=="all" else 4)
        row=dict(arm=name,kind=kind,n=len(cases),affirm=sum(v["yes"]=="yes" for v in cases),
                 reject=sum(v["plan"]=="no" for v in cases))
        for key in ("valid","can","action","instruction","complete","more","direction","amount","agrees"):
            row[key]=sum(int(v[key]) for v in cases)
        rows.append(row)
    return rows


def both(name,groups):
    row=dict(arm=name,groups=len(groups),pairs=6*len(groups),anchors=4*len(groups))
    for field in ("can","instruction","complete","more"):
        row[field+"_reverse"]=sum(z[i,j][field] and z[j,i][field] for z in groups for i,j in PAIRS if i<j)
        row[field+"_triple"]=sum(all(z[i,j][field] for j in range(4) if i!=j)
                                  for z in groups for i in range(4))
        row[field+"_all"]=sum(all(v[field] for v in z.values()) for z in groups)
    row["fit_pairs"]=2*len(groups)
    row["fit_both"]=sum(z[i,j]["instruction"] and z[j,i]["instruction"] for z in groups
                        for i,j in PAIRS if i<j and z[i,j]["category"]=="fits")
    row["can_same_reverse"]=sum(z[i,j]["valid"] and z[i,j]["yes"]==z[j,i]["yes"]
                                  for z in groups for i,j in PAIRS if i<j)
    return row


def analyze(name,groups):
    a=[contrasts(z) for z in groups]
    return dict(arm=name,groups=len(a),anchors=4*len(a),top=sum(r["anchor"] for r in a),
                strict=sum(r["strict"] for r in a),tie=sum(r["tie"] for r in a),
                hard_pos=sum(r["hard"]>0 for r in a),easy_pos=sum(r["easy"]>0 for r in a),
                **{k:np.mean([r[k] for r in a]) for k in ("fits","unequal","same","hard","easy")},
                yes_pos=sum(v["gap"]>0 for z in groups for v in z.values() if v["category"]=="fits"),
                more_pos=sum(z[i,j]["moregap"]>z[j,i]["moregap"] for z in groups
                             for i,j in PAIRS if z[i,j]["left_more"]))


def truth(panel):
    path=parent_file(panel,"review.jsonl")
    assert sha(path.read_bytes())==read(panel)["truth"]
    return {r["ticket"]:r["qty"][-2] for r in read_jsonl(path)}


def verify(rows,results,arm):
    template={}
    sizes=[]
    for inputs,z in zip(rows,results,strict=True):
        assert [(r["ticket"],r["sha256"]) for r in inputs]==[(r["ticket"],r["image"]) for r in z["images"]]
        assert [(q["i"],q["j"]) for q in z["direct"]]==list(PAIRS) and len(z["single"])==4
        for key,width,questions in (("direct",2,3),("single",1,2)):
            for q in z[key]:
                d=q[arm]
                token=width*(196 if arm=="full" else 49)
                assert d["n"]==[u+token for u in q["text"]]
                assert len(d["out"])==len(q["text"])==questions
                signature=(q["hashes"],q["text"],d["positions"])
                assert template.setdefault(key,signature)==signature
                assert all(len(v["scores"])==len(WORDS) and 0<len(v["tokens"])<=8
                           and np.isfinite(v["scores"]).all() for v in d["out"])
                sizes.append((key,len(d["out"]),token*len(d["out"]),sum(q["text"]),
                              sum(len(v["tokens"]) for v in d["out"])))
    return [dict(arm=arm,call=k,requests=len(g),questions=sum(r[1] for r in g),vision=sum(r[2] for r in g),
                 text=sum(r[3] for r in g),generated=sum(r[4] for r in g))
            for k in ("single","direct") for g in [[v for v in sizes if v[0]==k]]]


def main():
    ids=parents()
    panel,run=ids[:2]
    h=read(run)
    assert h["inputs"][0]==panel and tuple(h["words"])==WORDS and tuple(h["arms"])==ARMS
    assert tuple(h["questions"])==PAIR and tuple(h["single"])==SINGLE and h["n"]==6 and h["calls"]==206+sum("native" in x for x in h["checks"])
    assert len(h["checks"])==8
    rows=load(panel)
    labels=truth(panel)
    results=read_jsonl(parent_file(run,"groups.jsonl"))
    controls=read(run,"controls.json")
    assert [(r["a"],r["b"]) for r in controls["records"]]==list(NUMBERS)
    direct={}
    raw={(r["a"],r["b"]):r["out"] for r in controls["records"]}
    for name in ("gold","blind"):
        direct[name]=[{(i,j):language(a,b,raw[a,b] if name=="gold" else controls["blind"]["out"])
                       for (i,j),(a,b) in zip(PAIRS,NUMBERS,strict=True)}]
    proxy={}
    fields=[]
    resources=[]
    for arm in ARMS:
        resources.extend(verify(rows,results,arm))
        direct[arm]=[]
        records=[]
        for g,(cases,group) in enumerate(zip(rows,results,strict=True)):
            target=[labels[x["ticket"]] for x in cases]
            assert sorted(target)==list(NUTS) and group["group"]==g
            direct[arm].append({(i,j):language(target[i],target[j],r[arm]["out"])
                                for (i,j),r in zip(PAIRS,group["direct"],strict=True)})
            single=[decode_one(r[arm]["out"]) for r in group["single"]]
            for x,u,n in zip(single,assign([s["values"] for s in single]),target,strict=True):
                x.update(assign=u,truth=n)
                records.append(x)
            for rule in OPTIONS:
                proxy.setdefault(arm+"."+rule,[]).append({(i,j):infer(target[i],target[j],single[i][rule],single[j][rule])
                                                          for i,j in PAIRS})
        for scope in ("all",*NUTS):
            rec=[u for u in records if scope in ("all",u["truth"])]
            fields.append(dict(arm=arm,scope=scope,n=len(rec),sum4=sum(y["valid"] for y in rec),
                **{k:sum(u[k]==u["truth"] for u in rec) for k in OPTIONS},
                **{"ok_"+k:sum(u[k] is not None for u in rec) for k in OPTIONS},
                **{"n"+str(a):sum(u["read_nut"]==str(a) for u in rec) for a in range(5)},
                **{"w"+str(a):sum(u["read_washer"]==str(a) for u in rec) for a in range(5)}))
    all_methods={**direct,**proxy}
    counts=[r for key,z in all_methods.items() for r in outcomes(key,z)]
    table("outcomes.csv",counts)
    table("orders.csv",[both(key,z) for key,z in all_methods.items()])
    table("fields.csv",fields)
    table("cost.csv",resources)
    table("matching.csv",[analyze(key,z) for key,z in direct.items()])
    table("audit.csv",h["checks"])
    dump_metrics([metric("OA01 plan","mmad",r["arm"],"executable",r["instruction"],
                         "correct","outcomes.csv") for r in counts if r["kind"]=="fits"])
    save("summary.json",dict(inputs=ids,groups=len(rows),items=24,ordered=72,distinct_gold=12))


if __name__=="__main__":
    main()
