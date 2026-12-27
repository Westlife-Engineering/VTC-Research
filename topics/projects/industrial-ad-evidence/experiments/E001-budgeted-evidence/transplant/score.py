"""NX01. Which of two real answers does an exchanged local representation favor?"""
import csv
import numpy as np

from common import expired,parent_file,read_jsonl,save
from identical.freeze import restore
from identical.grade import contrast
from multitask.grade import bootstrap
from multitask.vqa import ABC,parse
from reallocateqa.score import TASKS
from scorecard import parents,read,table,metric,dump_metrics
from transplant.measure import CODES,REGIONS

ARMS = {"native":"AAA","center":"AA0","delta":"AAB","mean":"ABA","site":"ABB","mean_only":"AB0"}


def swap(code):
    return code.translate(str.maketrans("AB","BA"))


def signs(values):
    """Walsh coefficients on the donor indices, at a fixed item and option order."""
    terms = {}
    ids = [k for k in CODES if k[-1]!="0"]
    for label in ("O","M","D","OM","OD","MD","OMD"):
        def weight(code):
            return np.prod([1 if code["OMD".index(j)]=="A" else -1 for j in label])
        terms[label] = np.mean([values[k]*weight(k) for k in ids],axis=0)
    def dx(k):
        return (values[k]-values[swap(k)])/2
    for name,code in ARMS.items():
        terms[name] = dx(code)
    own,zero,other = [dx(u) for u in ("AAA","AA0","AAB")]
    terms.update(gain=own-zero,other_gain=other-zero,source=(own-other)/2,
                 unsigned=(own+other)/2-zero,block=(own-dx("ABB"))/2,
                 mean_move=(own-dx("ABA"))/2,outer=(own+dx("ABB"))/2)
    assert np.allclose(own,sum(terms[w] for w in ("O","M","D","OMD")))
    assert np.allclose(terms["source"],terms["D"]+terms["OMD"])
    assert np.allclose(terms["gain"],terms["source"]+terms["unsigned"])
    assert np.allclose(terms["block"],terms["M"]+terms["D"])
    return terms


def individual(d,cell,tokens):
    values = {}
    per = {}
    for k,z in cell.items():
        margin,ans = [],[]
        for a,v in zip(z["answers"],d["views"],strict=True):
            u = a["scores"]
            x,y = v["targets"]
            assert x!=y and np.isfinite(u).all() and len(tokens)==len(u)
            assert 0<len(a["tokens"])<=8
            margin.append(u[ABC.index(x)]-u[ABC.index(y)])
            resp = parse(a["raw"],len(v["options"]))
            ans.append(1 if resp==x else -1 if resp==y else 0)
        values[k] = np.array(margin)
        per[k] = np.array(ans)
    terms = signs(values)
    generated = {}
    directions = {}
    for name,k in ARMS.items():
        # Hits count agreement with the carrier's real answer, including on mixed inputs.
        x = dict(cases=[dict(arms={name:cell[v]}) for v in (k,swap(k))])
        m = contrast(d,x,name,tokens)
        assert np.isclose(m["evidence"],terms[name].mean())
        generated[name] = m
        directions[name] = np.r_[per[k],-per[swap(k)]]
    moves = {}
    for ref,test in (("center","native"),("center","delta"),("native","delta"),
                     ("native","mean"),("native","site"),("center","mean_only")):
        a,b = directions[ref],directions[test]
        moves[ref,test] = dict(home_to_donor=int(((a==1)&(b==-1)).sum()),donor_to_home=int(((a==-1)&(b==1)).sum()),
                 new_donor=int(((a!=-1)&(b==-1)).sum()),lost_donor=int(((a==-1)&(b!= -1)).sum()),
                 new_home=int(((a!=1)&(b==1)).sum()),lost_home=int(((a==1)&(b!=1)).sum()))
    return {k:float(v.mean()) for k,v in terms.items()},generated,moves


def get(ids):
    raw,orig,panel,geometry = ids[:4]
    h = read(raw)
    b = read(orig)
    assert h["original"]==orig and h["frozen"]==panel==b["frozen"]
    assert h["model"]==b["model"] and h["tokens"]==b["tokens"] and h["part"]==b["part"]
    assert h["codes"]==list(CODES) and h["calls"]==16*h["n"]+8
    with parent_file(geometry,"pairs.csv").open() as f:
        loc = {int(x["rank"]):x for x in csv.DictReader(f)}
    assert len(loc)==40 and sum(v["core"]=="True" for v in loc.values())==19
    rows = []
    jobs = [(d,y) for d,y in restore(panel,h["part"]) if d["task"] in TASKS]
    obs = read_jsonl(parent_file(raw,"cases.jsonl"))
    base = read_jsonl(parent_file(orig,"density.jsonl"))
    for i,((d,y),x,r) in enumerate(zip(jobs,obs,base,strict=True)):
        expired()
        assert d["uid"]==x["uid"]==r["uid"] and x["images"]==d["digests"] and x["layout"]==r["design"]
        core = False
        if d["task"]=="loc":
            assert loc[d["rank"]]["source"]==d["source"]
            core = loc[d["rank"]]["core"]=="True"
        parts = {}
        for region in REGIONS:
            cell = x["cells"][region]
            assert tuple(cell)==CODES
            for code,z in cell.items():
                k = code[0]
                anchor = code[1]==k and code[2] in (k,"0")
                assert z["source_endpoint"]==anchor and z["replayed"]==(anchor and i==0)
                if anchor:
                    leaf = "repeat" if code[2]=="0" else "detail"
                    q = r["cases"]["AB".index(k)]["arms"][region+"."+leaf+".raw"]
                    assert all(z[a]==q[a] for a in ("content","answers"))
            parts[region] = individual(d,cell,h["tokens"])
        rows.append((d,x["layout"]["clean"],core,parts))
    assert len(rows)==h["n"]==len({q[0]["uid"] for q in rows})
    return h,rows


def evaluate(rows):
    effects,marks,moves = [],[],[]
    for label in ("all","clean","core",*TASKS):
        g = [(d,q) for d,clean,core,q in rows if label in ("all",d["task"]) or
             (label=="clean" and clean) or (label=="core" and core)]
        if not g:
            continue
        expired()
        idx = bootstrap([d["task"]+"/"+d["source"] for d,q in g])
        meta = dict(group=label,n=len(g))
        for region in (*REGIONS,"near_minus_far"):
            for k in g[0][1]["hot"][0]:
                if region in REGIONS:
                    z = np.array([q[region][0][k] for d,q in g])
                else:
                    z = np.array([q["hot"][0][k]-q["cold"][0][k] for d,q in g])
                lo,hi = np.percentile(z[idx].mean(1),[2.5,97.5])
                effects.append(dict(**meta,region=region,term=k,mean=float(z.mean()),lo=lo,hi=hi,
                                    positive=int((z>0).sum()),negative=int((z<0).sum())))
            if region not in REGIONS:
                continue
            for name in ARMS:
                m = [q[region][1][name] for d,q in g]
                marks.append(dict(**meta,region=region,arm=name,
                    **{k:sum(u[k] for u in m) for k in ("hits","both","four","to_rival","other","valid","sepboth")},
                    evidence=np.mean([u["evidence"] for u in m])))
            for ref,test in g[0][1][region][2]:
                m = [q[region][2][ref,test] for d,q in g]
                moves.append(dict(**meta,region=region,base=ref,arm=test,
                                      **{k:sum(u[k] for u in m) for k in m[0]}))
    return effects,marks,moves


def main():
    ids = parents()
    h,rows = get(ids)
    effects,answers,moves = evaluate(rows)
    table("effects.csv",effects)
    table("answers.csv",answers)
    table("moves.csv",moves)
    dump_metrics([metric("exchanged detail "+h["model"],"mmad",v["region"],"directional shift",
                         v["mean"],"logit","effects.csv") for v in effects if v["group"]=="all" and v["term"]=="source"])
    save("summary.json",dict(inputs=ids,n=len(rows),model=h["model"],part=h["part"],arms=ARMS,
                 anchor_replay=8,bootstrap=4096,seed=2481,scope="agreement with original carrier, no mixed labels"))


if __name__=="__main__":
    main()
