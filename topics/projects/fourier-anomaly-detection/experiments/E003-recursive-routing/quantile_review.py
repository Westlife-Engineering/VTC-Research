"""D116. Conditional quantile substitution, cost-matched controls and readout attribution."""
from __future__ import annotations
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import action_matrix as am
import detector_score as ds
import paired as p
import one_branch as ob
import quantile_route as qr
import study as st
import tail_exit as ex
import tail_review as prior
from tables import output, render

R,X,P,M=am.CUT,prior.X,am.P,am.M
AXES={"r69":(X,R),"d16":("d16",P)}
MODE={"L":("L",False,False),"rev":("L",True,False),"H":("H",False,False),
      "both":("both",False,False),"top":("L",False,True),"back":("L",True,True)}
RULES={"e116_"+key+"_"+mode:(key,mode) for key in AXES for mode in MODE}
BASE=(R,P,M,X,"d16")
LEGACY={ob.NO:(X,R,True,False),ob.HI:(X,R,False,True),
        ob.C:(X,R,True,True),"e113_p16":("d16",P,False,True)}
ARMS=(*BASE,*LEGACY,*RULES)
PAIRS=[]
for a,(axis,mode) in RULES.items():
    x,z=AXES[axis]
    name="e116_"+axis+"_"
    refs=[z,P,M,x,*([ob.NO,ob.HI,ob.C] if axis=="r69" else ["e113_p16"])]
    refs.extend(name+k for k in {"L":["rev","both","H"],"top":["back","L"]}.get(mode,[]))
    PAIRS.extend((a,b) for b in dict.fromkeys(refs))
TABLES=("quality","pairs","cost","admission","cuts","products","omitted","reflow","assignment")


def config(name="D116"):
    old=ob.config("D113a")
    return dict(name=name,retry_of=None if name=="D116" else "D116",kind="analysis",
        decision="records/D116.md",program="quantile_review.py",parents=old["parents"]+["D113a"],
        samples=old["samples"],pred=old["pred"],seed=p.SEED,resamples=p.REPS,
        code=old["code"]+["one_branch.py","quantile_route.py","test_quantile_route.py",
                         "test_quantile_review.py","QUANTILE_ROUTE.md"],
        rules={a:[*AXES[k],*MODE[m]] for a,(k,m) in RULES.items()},pairs=[list(q) for q in PAIRS],
        reserve_bytes=250_000_000,outputs=["summary.json","alarms.npz",*[k+".csv" for k in TABLES]])


def median(x,w):
    """Lower empirical median among the positive-weight calibration scores."""
    order=np.argsort(x,kind="stable")
    total=np.cumsum(w[:,order],axis=1)
    return x[order[(total>=(total[:,-1:]+1)//2).argmax(axis=1)]]


def auc(score,stage,labels,w):
    """Tie-aware AUROC of (early positive exit, visible score) with draw-specific ranks."""
    assert stage.shape==score.shape==w.shape and w.shape[1]==len(labels)>0
    assert np.isfinite(score).all() and labels.dtype==bool
    # Negative weights before and within each tie via two stable orders.
    key=stage==2
    out=np.empty(len(w))
    order=np.lexsort((score,key),axis=1)
    ix=np.arange(len(w))[:,None]
    v,s=score[ix,order],key[ix,order]
    same=(v[:,1:]==v[:,:-1])&(s[:,1:]==s[:,:-1])
    cols=np.arange(w.shape[1])
    start=np.maximum.accumulate(np.where(np.pad(same,((0,0),(1,0))),0,cols),axis=1)
    stop=np.minimum.accumulate(np.where(np.pad(same,((0,0),(0,1))),len(labels),cols+1)[:,::-1],axis=1)[:,::-1]
    pos=w[ix,order]*labels[order]
    neg=w[ix,order]*(~labels[order])
    cumulative=np.zeros((len(w),len(labels)+1),np.int64)
    np.cumsum(neg,axis=1,out=cumulative[:,1:])
    twice=(pos*(cumulative[ix,start]+cumulative[ix,stop])).sum(1)
    mass=pos.sum(1)*cumulative[:,-1]
    out[:]=p.divide(twice,2*mass)
    assert ((out>=0)&(out<=1)|np.isnan(out)).all()
    return out


def match(rows,stage,can,late,proxy,y,alarm):
    """Expected net value of the actual assignment, including same-size groups with no choice."""
    assert np.all((stage!=2)|~can) and not ((stage==0)&~can).any()
    assert np.array_equal(alarm,np.where(stage==2,True,np.where(stage==1,late,proxy)))
    group=p.bucket(range(len(rows)),lambda i:rows[i]["group_id"])
    prob=(stage==1).astype(float)
    for block in p.bucket(list(group.values()),lambda ids:(len(ids),int(can[ids].sum()))).values():
        ids=[i for g in block for i in g if can[i]]
        if ids:
            prob[ids]=np.mean(stage[ids]==1)
    assert np.isclose(prob.sum(),np.sum(stage==1))
    assert np.isclose((1-prob[can]).sum(),np.sum(stage==0))
    correct=alarm==y
    success=np.where(can,prob*(late==y)+(1-prob)*(proxy==y),correct)
    oracle=np.where(can,(late==y)|(proxy==y),correct)
    assert np.all(oracle|~correct)
    return success,oracle,(prob>0)&(prob<1)


def masks(y,tiny,timed):
    return dict(tiny=tiny,other=y&~tiny,anomaly=y,normal=~y,all=np.ones_like(y),timed=timed)


def audit(z,cx,cy,g,x,y,w,which,rev,top):
    """Check point visibility, expanded calibration order and every draw's strict alarm rank."""
    assert np.all(w[0]==1) and np.isfinite(z["score"]).all()
    assert np.array_equal(z["alarm"],(z["stage"]==2)|(z["score"]>z["cut"][:,None]))
    threshold=z["cut"][:,None]
    inc=((z["cal_score"]>threshold)*w).sum(1)
    ties=((z["cal_score"]==threshold)*w).sum(1)
    slots=w.sum(1)//20
    assert ((inc<=slots)&(slots<inc+ties)).all()
    t=float(z["cut"][0])
    cut=sorted(z["cal_score"][0])[len(cx)-len(cx)//20-1]
    assert cut==t
    assert np.array_equal(z["top"],np.max(np.broadcast_to(cx,w.shape),axis=1,where=w>0,initial=-np.inf))
    g0=float(np.asarray(g).reshape(-1)[0])
    for j,x0 in enumerate(x):
        used=[]
        def get():
            used.append(j)
            return y[j]
        result=qr.single(cx,cy,g0,x0,get,which,reverse=rev,extreme=top)
        assert tuple(result)==tuple(z[k][0,j] for k in ("alarm","stage","score"))+(t,z["top"][0])
        assert used==([j] if result[1]==1 else [])
    distinct=True
    for tag,take in (("L",cx<g0),("H",cx>=g0)):
        if which in (tag,"both") and len(np.unique(cx[take]))!=int(take.sum()):
            distinct=False
    identity=np.array_equal(np.sort(cy),np.sort(z["cal_score"][0]))
    assert not distinct or identity
    return int(inc[0]),int(ties[0]),int(distinct),int(identity)


def counterfactual(cx,cy,g,x,y,rev):
    # Independent of query labels. The oracle below compares the two actual empirical policies
    # at the fitted, common threshold of the evaluated arm.
    z=qr.fit_apply(cx,cy,g,np.ones((1,len(cx)),np.int32),x,y,"both",reverse=rev)
    return z["score"][0],z["stage"][0]==0


def policy(out,prefix,a,x,z,cx,cy,gate,w,wc,q,y,tiny,timed,truth,parent_cut,add,paths):
    chain,mode=RULES[a]
    which,rev,top=MODE[mode]
    d=qr.fit_apply(cx,cy,gate,wc,x,z,which,reverse=rev,extreme=top)
    over,ties,distinct,identity=audit(d,cx,cy,gate,x,z,wc,which,rev,top)
    add(a,d["alarm"],auc(d["score"],d["stage"],y,w))
    row=dict(**prefix,arm=a)
    t=d["cut"][0]
    g0=float(d["gate"][0])
    stage=d["stage"][0]
    hit=d["alarm"][0]
    if paths is not None:
        paths[a]=(stage.copy(),d["score"][0].copy())
    surrogate,available=counterfactual(cx,cy,g0,x,z,rev)
    can=available&(stage!=2)
    late=z>t
    proxy=surrogate>t
    assert np.array_equal(d["score"][0,stage==0],surrogate[stage==0])
    exp,best,movable=match(q,stage,can,late,proxy,y,hit)
    fixed=(stage==2)|(d["score"][0]>parent_cut[0])
    assert np.array_equal(truth,z>parent_cut[0])
    assert np.array_equal(fixed[stage==1],truth[stage==1])
    cal=cy>parent_cut[0]
    new=d["cal_score"][0]>t
    assert not identity or t==parent_cut[0]
    out["cuts"].append(dict(**row,first=AXES[chain][0],teacher=AXES[chain][1],gate=g0,
        side=which,reverse=rev,extreme=top,top=float(d["top"][0]) if top else None,
        cut=float(t),parent_cut=float(parent_cut[0]),same=bool(t==parent_cut[0]),
        same_multiset=identity,distinct=distinct,cal_n=len(cx),cal_l=int((cx<g0).sum()),
        cal_fp=over,cal_ties=ties,parent_fp=int(cal.sum()),cal_up=int((new&~cal).sum()),
        cal_down=int((cal&~new).sum()),replaced=int(d["cal_replaced"][0].sum()),
        cut_changed_draws=int((parent_cut[1:]!=d["cut"][1:]).sum()),
        table_bytes=16*int(d["cal_replaced"][0].sum())))
    depth=32 if chain=="r69" else 16
    for size,m in masks(y,tiny,timed).items():
        key=dict(**row,size=size)
        skip=m&(stage!=1)
        changes=ds.outcome(m,y,hit,truth)
        wins=int((m&(hit==y)).sum())
        out["cost"].append(dict(**key,**changes,calls=int((m&(stage==1)).sum()),
            proxy=int((m&(stage==0)).sum()),above_max=int((m&(stage==2)).sum()),
            empty_side_calls=int((m&~available&(stage==1)).sum()),saved_blocks=(32-depth)*int(skip.sum()),
            executed_blocks=32*int(m.sum())-(32-depth)*int(skip.sum()),correct=wins,
            first_correct=int((skip&(hit==y)).sum()),first_wrong=int((skip&(hit!=y)).sum())))
        out["assignment"].append(dict(**key,n=int(m.sum()),correct=wins,shuffled=float(exp[m].sum()),
            net_correct=float(wins-exp[m].sum()),movable=int(movable[m].sum()),
            best=int(best[m].sum()),headroom=int(best[m].sum())-wins,
            late_only=int((m&can&(late==y)&(proxy!=y)).sum()),
            proxy_only=int((m&can&(late!=y)&(proxy==y)).sum()),
            common_fail=int((m&can&(late!=y)&(proxy!=y)).sum())))
        for side,idx in (("L",x<g0),("H",x>=g0)):
            sub=m&idx
            def n(mask):
                return int((sub&mask).sum())
            out["reflow"].append(dict(**key,branch=side,n=int(sub.sum()),calls=n(stage==1),
                parent=n(truth),fixed=n(fixed),own=n(hit),direct_up=n(fixed&~truth),
                direct_down=n(~fixed&truth),refit_up=n(hit&~fixed),refit_down=n(~hit&fixed),
                unchanged_score_flip=n((stage==1)&(hit!=truth)),proxy_alarm=n((stage==0)&hit),
                extreme=n(stage==2),cancelled=n((truth==hit)&(truth!=fixed))))

def product(d,name,rows,ai,ci,fields,frozen,timed,rng,paths=None):
    q=[rows[i] for i in ai]
    c=[rows[i] for i in ci]
    assert all(s["role"]=="A" for s in q)
    assert all(s["role"]=="calibration" and not s["label"] for s in c)
    w=p.weights(q,rng[0])[0][:p.BASE]
    wc=p.weights(c,rng[1])[0][:p.BASE]
    y=np.asarray([s["label"] for s in q],bool)
    tiny=np.asarray([s["tiny"] for s in q],bool)
    counts=(tiny,y,~y)
    den=np.column_stack([w[:,m].sum(1) for m in counts])
    valid=(den[:,1]>0)&(den[:,2]>0)
    totals,flags,cuts={},{},{}
    out=defaultdict(list)
    prefix=dict(dataset=d,product=name)
    def add(a,hit,auc_value):
        assert hit.shape==w.shape and hit.dtype==bool and a not in totals
        assert np.array_equal(np.isfinite(auc_value),valid)
        n=np.column_stack([(w[:,m]*hit[:,m]).sum(1) for m in counts])
        totals[a]=(np.column_stack((n,np.nan_to_num(auc_value))),np.column_stack((den,valid)))
        flags[a]=hit[0].copy()
        out["products"].append(dict(**prefix,arm=a,**dict(zip(ds.STATS,n[0].tolist(),strict=True)),
            **dict(zip(ds.DEN,den[0].tolist(),strict=True)),auc=float(auc_value[0]) if valid[0] else None))
    for a in BASE:
        arr=fields[a]
        cuts[a]=p.thresholds(arr[ci],wc)
        add(a,arr[ai]>cuts[a][:,None],p.auc(arr[ai],y,w)[0])
    for a,(first,z,low,high) in LEGACY.items():
        x=fields[first]
        late=fields[z]
        # In the D113 low-exit rule the low side is never read. On H, R69 is UB.
        pars=ob.fit(x[ci],late[ci],frozen,low,high,wc)
        alarm,stage=ob.replay(x[ai],late[ai],frozen,low,pars)
        add(a,alarm,ex.auc(x[ai],late[ai],stage,y,w))
    for a,(chain,mode) in RULES.items():
        first,z=AXES[chain]
        risk=fields[first]
        late=fields[z]
        gate=frozen if chain=="r69" else median(risk[ci],wc)
        policy(out,prefix,a,risk[ai],late[ai],risk[ci],late[ci],gate,w,wc,q,y,tiny,
               timed[ai],flags[z],cuts[z],add,paths)
    assert set(totals)==set(flags)==set(ARMS)
    return totals,flags,out


def gather(parts,rows,tables,seen):
    for d in am.DS:
        totals=ds.amounts(parts[d],ARMS)
        idx=np.array([i for i,r in enumerate(rows) if r["role"]=="A" and r["dataset"]==d])
        y=np.array([rows[i]["label"] for i in idx],bool)
        tiny=np.array([rows[i]["tiny"] for i in idx],bool)
        for a in ARMS:
            num,den,v=totals[a]
            assert tuple(den[0,[2,1,0]])==am.COUNTS[d]
            assert am.count(seen[a][idx]==1,y,tiny)==tuple(num[0,[2,1,0]])
            for j,m in enumerate(ds.END):
                tables["quality"].append(dict(dataset=d,arm=a,metric=m,numerator=float(num[0,j]),
                                              denominator=int(den[0,j]),**p.interval(v[:,j])))
        for a,b in PAIRS:
            for j,m in enumerate(ds.END):
                change=totals[a][2][:,j]-totals[b][2][:,j]
                r=dict(dataset=d,candidate=a,reference=b,metric=m,**p.interval(change))
                if j<3:
                    r.update(ds.outcome((tiny,y,~y)[j],y,seen[a][idx]==1,seen[b][idx]==1))
                    assert abs((r["rescued"]-r["lost"])*(1 if j!=2 else -1)*100/r["n"]-change[0])<1.e-10
                tables["pairs"].append(r)
        tables["omitted"].extend(ds.omit_rows(parts[d],ARMS,d))
    for name in ("cost","assignment","reflow"):
        cols=("dataset","arm","size")+(("branch",) if name=="reflow" else ())
        for k,block in p.bucket(tables[name],lambda r:tuple(r[u] for u in cols)).items():
            row=dict(zip(cols,k,strict=True),product="*")
            row.update({t:sum(r[t] for r in block) for t in block[0] if t not in row})
            tables[name].append(row)
    by={(r["dataset"],r["candidate"],r["reference"],r["metric"]):r for r in tables["pairs"]}
    cost={(r["dataset"],r["arm"],r["size"]):r for r in tables["cost"] if r["product"]=="*"}
    matchs={(r["dataset"],r["arm"]):r for r in tables["assignment"] if r["product"]=="*" and r["size"]=="all"}
    for a,(axis,mode) in RULES.items():
        first,teacher=AXES[axis]
        for d in am.DS:
            def guard(b,ci=False):
                for m,limit in p.LIMIT.items():
                    v=by[d,a,b,m]["point" if not ci else "hi" if limit>0 else "lo"]
                    if v is None or (v>limit+1.e-10 if limit>0 else v<limit-1.e-10):
                        return False
                return True
            h=cost[d,a,"timed"]
            v=cost[d,a,"all"]
            benefit=matchs[d,a]["net_correct"]
            assert h["n"]==100 and v["n"]==sum(am.COUNTS[d][:2])
            assert v["calls"]+v["proxy"]+v["above_max"]==v["n"]
            enough=4*h["calls"]<=3*h["n"]
            forward=None
            if mode in ("L","top"):
                b="e116_"+axis+("_rev" if mode=="L" else "_back")
                forward=v["correct"]>cost[d,b,"all"]["correct"] and by[d,a,b,"tiny_recall"]["point"]>=0.
            tables["admission"].append(dict(dataset=d,arm=a,first=first,teacher=teacher,mode=mode,
                p61_ok=guard(P),teacher_ok=guard(teacher),ci_ok=guard(P,True) and guard(teacher,True),
                skipped=v["n"]-v["calls"],n=v["n"],timed_skip=h["n"]-h["calls"],timed_n=h["n"],
                quarter=enough,majority=h["calls"]*2<h["n"],net_correct=benefit,
                headroom=matchs[d,a]["headroom"],forward=forward,
                potential=guard(P) and guard(teacher) and enough and benefit>1.e-9))


def cross(tables,seen,ids,state):
    for tag in ("D95","D96","R69","G66","S66","D112"):
        assert st.info("D113a")[1]["receipts"][tag]==state["receipts"][tag]
    assert all(st.info("D113a")[1]["code"][key]==state["code"][key]
               for key in ("tail_review.py","one_branch.py","tail_exit.py","detector_score.py","paired.py"))
    legacy=(*BASE,*LEGACY)
    with np.load(st.path_for("D113a","out/alarms.npz"),allow_pickle=False) as h:
        assert np.array_equal(h["ids"],ids)
        names=list(h["methods"])
        for a in legacy:
            assert np.array_equal(h["alarms"][:,names.index(a)],seen[a]),a
    check={(r["dataset"],r["arm"],r["metric"]):r for r in tables["quality"] if r["arm"] in legacy}
    n=len(check)
    assert n==len(legacy)*len(am.DS)*len(ds.END)
    with st.path_for("D113a","out/quality.csv").open() as f:
        for r in csv.DictReader(f):
            if r["arm"] not in legacy:
                continue
            k=r["dataset"],r["arm"],r["metric"]
            new=check.pop(k)
            for c in ("numerator","denominator","point","lo","hi","valid"):
                assert str(render(new[c]))==r[c],(k,c)
    assert not check
    return n


def main(path):
    state=st.get(path)
    assert state["config"]==config(state["name"])
    rows,fields,timed,ids=prior.inputs(state)
    fits=st.get(st.path_for("G66","out/fits.json"))
    rng=[np.random.default_rng(q) for q in np.random.SeedSequence(p.SEED).spawn(2)]
    seen={a:np.zeros(len(rows),np.int8) for a in ARMS}
    stages=np.full((len(ids),len(ARMS)),-1,np.int8)
    visible=np.full(stages.shape,np.nan)
    tables=defaultdict(list)
    parts=defaultdict(dict)
    for d,name,ai,ci in am.grouped(rows):
        st.check_stop()
        gate=fits[d+"/"+name]["typical"]["rules"]["uen"]["mad"]["cut"]
        paths={}
        part,flags,t=product(d,name,rows,ai,ci,fields,gate,timed,rng,paths=paths)
        assert paths.keys()==RULES.keys()
        for a,(stage,score) in paths.items():
            j=ARMS.index(a)
            stages[ai,j]=stage
            visible[ai,j]=score
        parts[d][name]=part
        for a,v in flags.items():
            seen[a][ai]=2*v.astype(np.int8)-1
        for k,v in t.items():
            tables[k].extend(v)
        print(d,name,len(ai),len(ci),flush=True)
    gather(parts,rows,tables,seen)
    assert set(tables)==set(TABLES)
    matched=cross(tables,seen,ids,state)
    out=path.parent/"out"
    out.mkdir()
    for k,v in tables.items():
        output(out,k,v)
    assert list(seen)==list(ARMS)
    assert np.array_equal(stages>=0,np.isfinite(visible))
    assert np.count_nonzero(stages>=0)==len(RULES)*2381
    np.savez(out/"alarms.npz",ids=ids,methods=np.array(list(seen)),alarms=np.column_stack(list(seen.values())),
             stage=stages,visible=visible)
    p.write(out/"summary.json",dict(control_endpoints=matched,images=len(rows),seed=p.SEED,resamples=p.REPS,
            rows={k:len(v) for k,v in tables.items()},arms=list(seen)))


def export(tag):
    from reference_tables import Export
    from review_tables import subset
    e=Export(tag)
    e.source(tag,"summary.json")
    for key in TABLES:
        if key=="products":
            continue
        if key in ("cost","assignment","reflow"):
            subset(e,tag,key,lambda r:r["product"]=="*")
        else:
            subset(e,tag,key)
    e.end()


if __name__=="__main__":
    if sys.argv[1]=="export":
        with st.lock("timing",shared=True):
            export(sys.argv[2])
    else:
        main(Path(sys.argv[1]))
