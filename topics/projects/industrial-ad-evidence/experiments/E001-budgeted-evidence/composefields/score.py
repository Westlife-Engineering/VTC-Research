"""PV01. Check all tickets, regenerate endpoint labels, then score the two widths together."""
from collections import defaultdict
from pathlib import Path
import runpy
import numpy as np

from common import parent_file,read_jsonl,save,sha
from amend.panel import SETS
from composefields.design import WIDTHS,SOURCES,ARMS,plan
from composefields.measure import OUTPUTS,COMPARISONS,contrasts,diagnostic,rank,disjoint,moves,margins,choices
from queryfields.design import KEYS,CAP
from queryfields.measure import analyze
from queryfields.score import join,groups
from scorecard import dump_metrics,metric,parents,read,table


def load(ids):
    scope = read(ids[6])
    rd = ids[7]
    h = read(rd)
    assert scope["inputs"]==ids[:6] and h["inputs"]==ids[:7]
    old,labels,obs,_ = join(ids)
    assert h["qa"]==2160 and h["exact_images"]==72 and h["audit"]==old["audit"]
    assert h["arms"]==list(ARMS) and h["widths"]==list(WIDTHS) and h["cap"]==CAP
    jobs = plan(labels,SETS)
    assert jobs==scope["jobs"] and scope["source"]==sha(parent_file(ids[4],"read.jsonl").read_bytes())
    assert h["checks"]==[dict(ticket=jobs[0]["target"],width=w,keys=list(KEYS)) for w in WIDTHS]
    lookup = {t["ticket"]:i for i,t in enumerate(labels)}
    rows = read_jsonl(parent_file(rd,"read.jsonl"))
    refs = defaultdict(list)
    norms = []
    for i,(r,(j,w)) in enumerate(zip(rows,((j,w) for j in jobs for w in WIDTHS),strict=True)):
        assert all(r[k]==v for k,v in j.items()) and r["width"]==w
        assert tuple(r["arms"])==ARMS and r["norm_err"]<.001
        if j["code"]>=2:
            mate = rows[i-(j["code"]*2-3)*2]
            assert mate["code"]==j["code"]^3 and mate["width"]==w
            assert r["arms"]["mean"]==mate["arms"]["mean"]
        for a in SOURCES:
            refs[w,a].append(obs["q"+str(w)][lookup[j[a]]])
        for a,p in r["arms"].items():
            assert set(p["answers"])==set(KEYS)
            for v in p["answers"].values():
                assert len(v["scores"])==4 and np.isfinite(v["scores"]).all()
                assert 0<len(v["tokens"])<=CAP and (v["tokens"][-1]==2)==(v["stop"]=="eos")
                assert v["stop"]=="eos" or len(v["tokens"])==CAP
            refs[w,a].append(p["answers"])
        norms.append(dict(width=w,category=r["category"],ticket=r["target"],err=r["norm_err"],
                     **{k:v["norm"] for k,v in r["arms"].items()}))
    return jobs,refs,norms


def compare_margins(arms,ix,head,tables):
    for role in ("joint","fields"):
        for arm,base in (("add","mean"),("add","flip"),("flip","mean"),("linear","mean")):
            t,w = [x[ix]-y[ix] for x,y in zip(margins(arms[arm],role),margins(arms[base],role),strict=True)]
            up = (t>0)&(w>0)
            down = (t<0)&(w<0)
            tables["margins"].append(dict(**head,task=role,arm=arm,base=base,n=t.size,
                type_up=int((t>0).sum()),type_down=int((t<0).sum()),side_up=int((w>0).sum()),
                side_down=int((w<0).sum()),up=int(up.sum()),down=int(down.sum()),
                up_both=int(up.all(1).sum()),down_both=int(down.all(1).sum()),
                type_delta=t.mean(),side_delta=w.mean()))


def score(w,arms,cat,tables):
    common = arms["target"]["truth"]
    for g,ix in groups(cat):
        head = dict(width=w,group=g)
        for name,data in arms.items():
            base = dict(**head,arm=name,method="greedy" if "pred" in data else "score")
            p = choices(data)
            for role in OUTPUTS:
                x = p[role][ix]
                hit = x==common[role][ix]
                tables["answers"].append(dict(**base,task=role,n=x.size,hit=int(hit.sum()),
                    hit0=int(hit[:,0].sum()),hit1=int(hit[:,1].sum()),both=int(hit.all(1).sum()),
                    same=int(((x[:,0]==x[:,1])&(x[:,0]>=0)).sum()),valid=int((x>=0).sum()),
                    unique_hit=int((data["first"][role][ix]==common[role][ix]).sum())))
            tables["signal"].extend(dict(**base,**row) for row in rank(data,ix))
        for role in OUTPUTS:
            for a,b in COMPARISONS:
                diff = moves(choices(arms[a])[role][ix],choices(arms[b])[role][ix],common[role][ix])
                tables["moves"].append(dict(**head,task=role,arm=a,base=b,**diff))
            tables["donors"].extend(dict(**head,**row) for row in disjoint(arms,ix,role))
        compare_margins(arms,ix,head,tables)


def totals(tables):
    """Small all-product export for the branch index. Preserve fields and denominators."""
    def key(r):
        return r["width"],r["arm"],r["task"]
    rows = {key(r):dict(r) for r in tables["answers"] if r["group"]=="all"}
    for r in tables["signal"]:
        if r["group"]=="all":
            rows[key(r)]["rank"+str(r["bit"])] = r["rank"]
            rows[key(r)]["pairs"] = r["pairs"]
    for r in tables["donors"]:
        if r["group"]=="all":
            rows[key(r)].update(r)
    for r in tables["moves"]:
        if r["group"]=="all" and r["base"]=="mean":
            for m in ("gain","loss","both_gain","both_loss"):
                rows[key(r)][m+"_vs_mean"] = r[m]
    assert len(rows)==80
    return list(rows.values())


def main():
    tests = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_composefields.py"))
    names = [k for k in tests if k.startswith("test_")]
    assert len(names)>=7
    for k in names:
        tests[k]()
    ids = parents()
    jobs,refs,norms = load(ids)
    tables = defaultdict(list)
    tables["norms"] = norms
    codes = [j["code"] for j in jobs]
    cat = np.array([j["category"] for j in jobs])
    bank = {}
    for w in WIDTHS:
        arms = bank[w] = {a:analyze(refs[w,a],codes) for a in (*SOURCES,*ARMS)}
        diagnostic(arms)
        score(w,arms,cat,tables)
        for a,data in arms.items():
            for i,j in enumerate(jobs):
                tables["responses"].append(dict(**j,width=w,arm=a,
                    **{k+str(o):int(choices(data)[k][i,o]) for k in OUTPUTS for o in (0,1)}))
    for a in (*SOURCES,*ARMS):
        for task in OUTPUTS:
            diff = moves(choices(bank[64][a])[task],choices(bank[256][a])[task],bank[64][a]["truth"][task])
            tables["moves"].append(dict(width=64,group="all",task=task,arm=a,base=a+"_256",**diff))
    tables["contrasts"] = list(contrasts(bank))
    tables["totals"] = totals(tables)
    for k,rows in tables.items():
        table(k+".csv",rows)
    dump_metrics([metric("composefields "+r["task"],"mmad","q"+str(r["width"])+"_"+r["arm"],
                  "hit",r["hit"],"answers","answers.csv")
                  for r in tables["answers"] if r["group"]=="all" and r["method"]=="greedy"])
    save("summary.json",dict(inputs=ids,tests=names,n=len(jobs),max_row_error=max(r["err"] for r in norms),
              groups=len(jobs)//4,seed=12027,draws=4096,arms=list(bank[64]),widths=WIDTHS,keys=KEYS))


if __name__=="__main__":
    main()
