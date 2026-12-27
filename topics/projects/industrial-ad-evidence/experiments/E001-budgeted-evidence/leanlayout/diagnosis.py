"""OV02/03. Signed within-photo movements for two different tests of an apparent semantic effect."""
import sys
from collections import defaultdict
import numpy as np
from common import save,parent_file,read_jsonl,expired
from handbook.panel import CHAPTERS
from handbook.score import prediction,margin
from leanlayout import factor,conflict
from leanlayout.rules import FORMS,KEYS,LIMIT,panel
from leanlayout.score import direction
from scorecard import read,parents,table,dump_metrics,metric


def fetch(ids,n,mode,phase):
    is_cut = mode=="factor"
    assert mode in ("factor","conflict") and phase in ("pilot","rest")
    q,t,_,plans,details = panel(*ids[:2])
    labels = {r["ticket"]:r for r in t}
    base = {r["ticket"]:r for r in plans}
    if not is_cut:
        plans = conflict.locked(*ids[:3])[3]
    order = [x["ticket"] for x in q if x["split"]==phase]
    new = ids[2:2+n] if is_cut else ids[3:3+n]
    layouts = {}
    for plan in plans:
        k = plan["ticket"]
        if k not in order:
            continue
        if is_cut:
            layouts[k] = {(method,cut):[str(i)+"."+cut for i in plan["layouts"][method]]
                          for method in factor.MODES for cut in factor.TYPES}
        else:
            layouts[k] = {(key,"joint"):[str(i) for i in v["pair"]] for key,v in plan["modes"].items() if v}
        assert layouts[k]
    assert len(layouts)==len(order)
    data,checks = defaultdict(dict),[]
    for rid in new:
        h = read(rid)
        assert h["keys"]==list(KEYS) and h["cap"]==LIMIT and h["phase"]==phase
        assert [h["inputs"][u] for u in (0,2)]==ids[:2]
        assert h["factor"]==is_cut and bool(h.get("conflict",False))!=is_cut
        if not is_cut:
            assert h["inputs"][3]==ids[2]
        model = h["family"]
        prior = h["inputs"][3+int(not is_cut)]
        g = read(prior)
        assert g["family"]==model and g["phase"]==phase and g["part"]=="all"
        frozen = {r["ticket"]:r for r in read_jsonl(parent_file(prior,"out.jsonl"))}
        assert list(frozen)==order
        rows = read_jsonl(parent_file(rid,"out.jsonl"))
        assert len(rows)==h["n"] and len(h["checks"])==4*len(h["options"])
        repeated,same,exact,tokens,maximum = 0,0,0,0,0.
        for x in rows:
            expired()
            k = x["ticket"]
            old = frozen[k]
            assert k not in data[model] and h["options"][x["category"]]==g["options"][x["category"]]
            assert x["file"]==base[k]["digest"]
            assert {f:v for f,v in x.items() if f!="measures"}=={f:v for f,v in old.items() if f!="measures"}
            u = x["measures"]
            assert set(u)=={j for w in layouts[k].values() for j in w}
            for a,v in u.items():
                assert v["slots"]==(576 if a.endswith(".detail") else 144)
                assert list(v["responses"])==list(KEYS)
                for z in v["responses"].values():
                    assert 0<len(z["tokens"])<=LIMIT and len(z["scores"])==2 and np.isfinite(z["scores"]).all()
                j = a.removesuffix(".joint")
                if j in old["measures"]:
                    reference = old["measures"][j]
                    assert reference["visual"]==v["visual"]
                    repeated += 1
                    exact += int(reference==v)
                    for word,z in v["responses"].items():
                        orig = reference["responses"][word]
                        tokens += 1
                        same += int(z["tokens"]==orig["tokens"])
                        maximum = max(maximum,float(np.max(abs(np.array(z["scores"])-orig["scores"]))))
            data[model][k] = u
        assert sum(len(r["measures"]) for r in rows)==h["calls"]
        if is_cut:
            assert repeated==4*len(rows)
        checks.append(dict(model=model,phase=phase,part=h["part"],pictures=len(rows),layouts=h["calls"],
            checked=len(h["checks"]),match=sum(z.get("top",z.get("top_match")) for z in h["checks"]),
            difference=max(z["diff"] for z in h["checks"]),repeated=repeated,exact=exact,
            comparisons=tokens,same=same,largest=maximum,repairs=sum(bool(r["repair"]) for r in rows)))
    assert len(data)==2 and all(set(v)==set(order) for v in data.values())
    return labels,layouts,order,data,checks


def obs(data,layouts,subset,arm,f):
    def measure(k,fun):
        def val(j,w):
            return fun(data[k][j]["responses"][f+str(w)],w)
        return [[val(i,w) for w in (0,1)] for i in layouts[k][arm]]
    p,z = (np.stack([measure(k,fun) for k in subset]) for fun in (prediction,margin))
    d,a,b = direction(p,z)
    return p,d,a,b


def report(labels,layouts,order,data,phase):
    rows,cross,assn = [],[],[]
    distinct = sorted({u for z in layouts.values() for u in z})
    for arm in distinct:
        m,cut = arm
        records = [k for k in order if arm in layouts[k]]
        scopes = ["all","first","second",*CHAPTERS]
        if m in conflict.MODES:
            scopes.append("shared")
        for scope in scopes:
            def use(k):
                if scope=="all":return True
                if scope=="shared":return len(layouts[k])==3
                if scope in ("first","second"):return labels[k]["kind"]==int(scope=="second")
                return labels[k]["category"]==scope
            active = [k for k in records if use(k)]
            if not active:continue
            y = np.array([labels[k]["kind"] for k in active])
            for f in FORMS:
                expired()
                tag = dict(phase=phase,group=scope,form=f,policy=m,cut=cut,n=len(y))
                blocks = {}
                for model,g in data.items():
                    p,d,a,b = obs(g,layouts,active,arm,f)
                    right = p==y[:,None,None]
                    pos,neg = (d>0).all(1),(d<0).all(1)
                    blocks[model] = (d,pos,neg,a,b)
                    rows.append(dict(**tag,model=model,avg=d.mean(),median=np.median(d.mean(1)),
                         toward=(d.mean(1)>0).sum(),away=(d.mean(1)<0).sum(),both=pos.sum(),
                         against=neg.sum(),strong=(d>.125).all(1).sum(),negative=(d<-.125).all(1).sum(),
                         forward=a.sum(),reverse=b.sum(),ties=(d==0).sum(),valid=(p>=0).sum(),
                         hi=right[:,0].sum(),lo=right[:,1].sum(),saved=(right[:,0]&~right[:,1]).sum(),
                         lost=(right[:,1]&~right[:,0]).sum()))
                    if scope=="all" and cut!="joint":
                        _,orig,up,down = obs(g,layouts,active,(m,"joint"),f)
                        u,v = orig.mean(1),d.mean(1)
                        corr = np.corrcoef(u,v)[0,1] if min(np.std(u),np.std(v))>0 else ""
                        baseline = (orig>0).all(1)
                        assn.append(dict(**tag,model=model,correlation=corr,
                            stayed=(baseline&pos).sum(),lost=(baseline&~pos).sum(),gained=(pos&~baseline).sum(),
                            flip_kept=(up&a).sum(),flip_reversed=(up&b).sum(),both_flip=(up&a).any(1).sum(),
                            magnitude=np.abs(v).mean(),base=np.abs(u).mean(),shift=(v-u).mean()))
                (u,x,w,a,b),(v,y1,w1,a1,b1) = blocks.values()
                cross.append(dict(**tag,both=(x&y1).sum(),opposite=(w&w1).sum(),split=((x&w1)|(y1&w)).sum(),
                   positive=((u.mean(1)>0)&(v.mean(1)>0)).sum(),negative=((u.mean(1)<0)&(v.mean(1)<0)).sum(),
                   forward=(a&a1).sum(),reverse=(b&b1).sum(),conflict=((a&b1)|(b&a1)).sum()))
    return rows,cross,assn


def main():
    mode,phase,n = sys.argv[1:]
    ids = parents()
    labels,layouts,order,data,checks = fetch(ids,int(n),mode,phase)
    parts = report(labels,layouts,order,data,phase)
    for key,z in zip(("scores","common","link","audit"),(*parts,checks),strict=True):
        if z:
            table(key+".csv",z)
    dump_metrics([metric("OV "+mode+" "+phase,"mmad",
                  r["form"]+"."+r["policy"]+"."+r["cut"],"both models two orders",r["both"],"count",
                  "common.csv") for r in parts[1] if r["group"]=="all"])
    save("summary.json",dict(inputs=ids,mode=mode,phase=phase,n=len(order),audit=checks))


if __name__=="__main__":
    main()
