"""OG01. Can normal products predict the *direction* of losses on real defective ones?"""
from itertools import permutations
import numpy as np

from amend.anticipate import K,SEED,ARMS,panel,prompts
from amend.design import spec,parse,desired
from amend.panel import SETS
from amend.period import strip_dot
from amend.score import join
from common import expired,parent_file,read_jsonl,save
from scorecard import dump_metrics,metric,parents,read,table

TARGETS = {"kind":("kind",1),"where":("where",1),"joint_type":("joint",2),"joint_place":("joint",1)}
MODES = ("same","others","gray","zero")


def margins(z,task,bit):
    """Always score first semantic value minus second. For joint, marginalize by averaging logits."""
    value,answer = [],[]
    for j in (0,1):
        key = task+str(j)
        pred = z[key]
        n = spec(key)[-1]
        x = np.array(pred["scores"][:n])
        if j:
            x = x[::-1]
        b = (np.arange(n)&bit)>0
        assert b.sum()*2==n and np.isfinite(x).all()
        value.append(x[~b].mean()-x[b].mean())
        k = parse(key,dict(pred,raw=strip_dot(pred["raw"])))
        answer.append(k if k<0 else int(bool(k&bit)))
    return np.array(value),np.array(answer)


def combine(z,task,bit):
    return tuple(np.stack(v) for v in zip(*(margins(z[k],task,bit) for k in ARMS),strict=True))


def effects(values):
    """Array [photo,full/mean,order]. Semantic and antisymmetric (order-dependent) offsets."""
    delta = values[:,1]-values[:,0]
    return np.stack([delta.mean(1),(delta[:,0]-delta[:,1])/2],1)


def real(rows,task,bit):
    y = np.array([int(bool(desired(task+"0",t)&bit)) for c,i,t,a,h in rows])
    x,pred = [np.stack(v) for v in zip(*(combine(r[3],task,bit) for r in rows),strict=True)]
    assert y.sum()==6 and x.shape==pred.shape==(12,2,2)
    d = effects(x)
    visual = (x[y==0].mean((0,2))-x[y==1].mean((0,2)))/2
    hit = pred==y[:,None,None]
    gains = ~hit[:,0]&hit[:,1]
    losses = hit[:,0]&~hit[:,1]
    shift = (hit[:,1].astype(int)-hit[:,0].astype(int))
    net = np.stack([shift[y==q].sum(0) for q in (0,1)])
    common,order = d.mean(0)
    directional = (net[0]-net[1])
    # Within-order semantic net counts. A positive value favors option zero.
    return dict(common=common,order=order,full=visual[0],mean=visual[1],separation_change=visual[1]-visual[0],
             full_hit=hit[:,0].sum(),mean_hit=hit[:,1].sum(),invalid=(pred<0).sum(),
             gain0=gains[y==0].sum(),loss0=losses[y==0].sum(),
             gain1=gains[y==1].sum(),loss1=losses[y==1].sum(),
             net=directional.sum(),net_order=directional[0]-directional[1])


def read_inputs(ids):
    model,rows,checks = join(ids)
    rid = ids[3]
    h = read(rid)
    assert h["model"]==model and h["seed"]==SEED and h["k"]==K and h["n"]==K*len(SETS)+1
    assert h["questions"]=={c:prompts(c) for c in SETS} and h["inputs"][0]==ids[0]
    assert h["tokens"]==read(ids[1])["tokens"]==read(ids[2])["tokens"]
    records = read_jsonl(parent_file(rid,"normals.jsonl"))
    # Every normal and gray control uses the same question strings as defective products.
    digest = {}
    observed = set()
    for run in ids[1:3]:
        for u in read_jsonl(parent_file(run,"edits.jsonl")):
            observed.add(u["image"])
            digest[u["ticket"]] = {k:v for k,v in u["template"].items() if not k.startswith("edit")}
    cat = {}
    for r in read_jsonl(parent_file(ids[0],"labels.jsonl")):
        c = r["category"]
        assert cat.setdefault(c,list(digest[r["ticket"]].values()))==list(digest[r["ticket"]].values())
    for r,u in zip(records,panel(),strict=True):
        assert r["source"]==u["source"] and r["sha256"]==u["sha256"] and r["sha256"] not in observed
        assert all(r["responses"][c]["template"]==cat[c] for c in SETS)
    return model,rows,records,h["checks"]


def agree(x,y):
    x,y = np.asarray(x),np.asarray(y)
    assert x.shape==y.shape
    z = x*y
    use = y!=0
    return dict(n=len(z),informative=use.sum(),right=(z>0).sum(),tie=((x==0)&use).sum(),
                wrong=(z<0).sum(),mae=np.abs(x-y).mean(),size=np.abs(x).mean(),actual=np.abs(y).mean(),
                signed=float((np.sign(x)*y).sum()),potential=float(np.abs(y).sum()))


def score(m,rows,records):
    data,matrix,selected,examples = [],[],[],[]
    for c in SETS:
        g = [r for r in rows if r[0]==c]
        for tag,(task,bit) in TARGETS.items():
            expired()
            base = dict(model=m,category=c,task=tag)
            vec = np.stack([combine(r["responses"][c],task,bit)[0] for r in records])
            norms = effects(vec)
            sources = {}
            for src in (*SETS,"gray"):
                v = norms[[r["source"]==src for r in records]]
                sources[src] = v.mean(0)
                matrix.append(dict(**base,normal=src,n=len(v),common=v[:,0].mean(),order=v[:,1].mean(),
                       spread=v[:,0].std(),lean0=(v[:,0]>0).sum(),lean1=(v[:,0]<0).sum()))
            own = sources[c]
            others = np.mean([sources[x] for x in SETS if x!=c],axis=0)
            real_ = real(g,task,bit)
            data.append(dict(**base,**real_,same=own[0],same_order=own[1],others=others[0],others_order=others[1],
                       gray=sources["gray"][0],gray_order=sources["gray"][1],zero=0,zero_order=0))
    for scope in ("all","single","joint",*TARGETS):
        obs = [r for r in data if scope=="all" or scope==r["task"] or
               (scope=="joint" and r["task"].startswith(scope)) or
               (scope=="single" and not r["task"].startswith("joint"))]
        for goal in ("common","order","net","net_order"):
            act = np.array([r[goal] for r in obs])
            component = "order" if "order" in goal else "common"
            for method in MODES:
                est = np.array([r[method+("_order" if component=="order" else "")] for r in obs])
                selected.append(dict(model=m,scope=scope,goal=goal,method=method,**agree(est,act)))
            # Exact product assignments. All questions are the target's own, only the source of normals changes.
            slot = {(x["category"],x["task"],x["normal"]):x[component] for x in matrix}
            vals = []
            for perm in permutations(SETS):
                by = dict(zip(SETS,perm,strict=True))
                p = np.array([slot[r["category"],r["task"],by[r["category"]]] for r in obs])
                vals.append([np.abs(p-act).mean(),np.sign(p)@act])
            loss,util = np.array(vals).T
            examples.append(dict(model=m,scope=scope,goal=goal,n=len(obs),permutations=len(vals),
                    mae=loss[0],mae_avg=loss.mean(),mae_le=(loss<=loss[0]+1e-10).sum(),
                    signed=util[0],signed_avg=util.mean(),signed_ge=(util>=util[0]-1e-10).sum()))
    return data,matrix,selected,examples


def main():
    ids = parents()
    m,rows,records,audit = read_inputs(ids)
    a,b,c,d = score(m,rows,records)
    for path,entries in zip(("truth","normal","prediction","permutation"),(a,b,c,d),strict=True):
        table(path+".csv",entries)
    dump_metrics([metric("OG01 "+m+" "+r["goal"],"mmad",r["method"],"right",r["right"],"count",
                        "prediction.csv") for r in c if r["scope"]=="all"])
    save("summary.json",dict(inputs=ids,model=m,normal=K*len(SETS),defect=len(rows),checks=len(audit),
                 top=sum(x["top_match"] for x in audit),error=max(x["diff"] for x in audit)))


if __name__=="__main__":
    main()
