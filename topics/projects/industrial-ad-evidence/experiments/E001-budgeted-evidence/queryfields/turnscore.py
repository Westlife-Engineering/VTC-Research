"""OK02. Compare the same image pairs, grouped by original product and current question axis."""
from collections import defaultdict
from pathlib import Path
import csv
import runpy

import numpy as np
from amend.panel import SETS
from common import expired,parent_file,read_jsonl,save
from queryfields.design import ARMS,CONTROLS,KEYS,CAP
from queryfields.measure import (analyze,VARY,MODES,TASKS,pair_index,pair_stats,sampling,
                                  rank_draw,bounds)
from queryfields.rotation import axis,bit,prompts,NATIVE
from queryfields.score import join,lexical,panel_stats
from scorecard import dump_metrics,metric,parents,read,table

METHODS = (*NATIVE,*CONTROLS)


def collect(ids,labels):
    rid = ids[6]
    h = read(rid)
    assert h["inputs"]==ids[:6] and h["vocab"]==[319,350,315,360] and h["cap"]==CAP
    assert h["questions"]=={c:prompts(c) for c in SETS}
    assert len(h["checks"])==12 and h["n"]==72
    text = read(rid,"text.json")
    raw = read_jsonl(parent_file(rid,"read.jsonl"))
    old = read_jsonl(parent_file(ids[4],"read.jsonl"))
    by = {}
    for d,w in zip(raw,old,strict=True):
        assert all(d[k]==w[k] for k in ("ticket","image","category"))
        assert d["axis"]==axis(d["category"])
        assert d["pix"]!=w["pix"] and d["clip"]!=w["clip"]
        assert {k:a["k"] for k,a in d["arms"].items()}=={k:ARMS[k] for k in NATIVE}
        by[d["ticket"]] = d
    data = defaultdict(list)
    for t in labels:
        c = t["category"]
        code = (2*t["defect"]+t["where"])^bit(c)
        d = by[t["ticket"]]
        ans = {k:v["answers"] for k,v in d["arms"].items()}
        ans.update(blind=text[c]["-1"],gold=text[c][str(code)])
        for arm,x in ans.items():
            assert set(x)==set(KEYS)
            for v in x.values():
                assert len(v["scores"])==4 and np.isfinite(v["scores"]).all()
                assert 0<len(v["tokens"])<=CAP and (v["tokens"][-1]==2)==(v["stop"]=="eos")
            data[arm].append(x)
    return h,data


def restore(a,flips,key):
    """Convert *semantic* target and answer back to the original axis. Align letter order for binary side."""
    if key=="kind":
        return a.copy()
    b = np.where(a<0,-1,a^flips[:,None])
    if key=="where":
        b[flips==1] = b[flips==1,::-1]
    return b


def sweep(arms,cats,codes,flips,tables):
    idx = sampling()
    for task,tag,v in VARY:
        i,j = pair_index(cats,codes,v)
        orig_x = flips[i]==0
        delta = {}
        for rot in (0,1):
            before = arms[rot,"q64"]
            after = arms[rot,"reverse64"]
            _,a = pair_stats(before,task,i,j)
            _,b = pair_stats(after,task,i,j)
            delta[rot] = b-a
        for name,values in (("old",delta[0]),("turn",delta[1]),
                  ("y_minus_x",np.where(orig_x,delta[1]-delta[0],delta[0]-delta[1]))):
            draws = rank_draw(values,i,j,idx)
            per = values.reshape(len(SETS),-1).mean(1)
            tables["axis"].append(dict(input=name,task=task,vary=tag,**bounds(values.mean(),draws,per),
                                  **dict(zip(SETS,per))))
    for key in TASKS:
        for method in METHODS:
            old,turn = arms[0,method],arms[1,method]
            t = old["truth"][key]
            assert np.array_equal(t,restore(turn["truth"][key],flips,key))
            for mode in MODES:
                a = old["pred"][mode][key]
                b = restore(turn["pred"][mode][key],flips,key)
                for group in ("all","x","y"):
                    ix = np.ones(len(cats),bool) if group=="all" else flips==int(group=="y")
                    u = a[ix]==t[ix]
                    w = b[ix]==t[ix]
                    tables["mapping"].append(dict(original=group,task=key,arm=method,mode=mode,
                      n=u.size,original_hit=int(u.sum()),rotated_hit=int(w.sum()),
                      retained=int((u&w).sum()),gain=int((~u&w).sum()),loss=int((u&~w).sum()),
                      stable=int(((a[ix]>=0)&(a[ix]==b[ix])).sum()),both_orders=int((u&w).all(1).sum())))


def main():
    ids = parents()
    tests = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_queryfields_turn.py"))
    names = [k for k in tests if k.startswith("test_")]
    for k in names:
        tests[k]()
    _,labels,old,_ = join(ids)
    h,new = collect(ids,labels)
    assert read(ids[5])["inputs"]==ids[:5] and read(ids[7])["identical_weights"]
    cats = np.array([t["category"] for t in labels])
    codes = np.array([t["defect"]*2+t["where"] for t in labels])
    flips = np.array([bit(c) for c in cats])
    tables = defaultdict(list)
    arms = {}
    for rot,records in enumerate((old,new)):
        for method in METHODS:
            d = arms[rot,method] = analyze(records[method],codes^(flips*rot))
            tmp = defaultdict(list)
            panel_stats(d,cats,codes^(flips*rot),method,tmp)
            for name,rows in tmp.items():
                for r in rows:
                    original = r["group"]
                    if original in SETS:
                        original = SETS[original][0]
                    now = original if not rot or original=="all" else {"x":"y","y":"x"}[original]
                    tables[name].append(dict(rot=rot,current_axis=now,**r))
            tables["lexical"].extend(dict(rot=rot,**r) for r in lexical(records[method],d,method))
    for name in ("answers","signal","agreement","lexical"):
        oldtable = list(csv.DictReader(parent_file(ids[5],name+".csv").open()))
        expected = [r for r in oldtable if r["arm"] in METHODS]
        got = [{k:str(v) for k,v in r.items() if k not in ("rot","current_axis")}
               for r in tables[name] if r["rot"]==0]
        assert got==expected,name
    sweep(arms,cats,codes,flips,tables)
    for k,rows in tables.items():
        table(k+".csv",rows)
    dump_metrics([metric("turn "+x["task"],"mmad",x["arm"],x["mode"],x["hit"],"answers","answers.csv")
        for x in tables["answers"] if x["group"]=="all" and x["rot"]==1])
    save("summary.json",dict(inputs=ids,tests=names,n=len(labels),native=len(h["checks"]),
         match=sum(q["match"] for q in h["checks"]),peak=max(q["diff"] for q in h["checks"]),
         seed=2481,bootstrap=4096,original_replay=True))


if __name__=="__main__":
    main()
