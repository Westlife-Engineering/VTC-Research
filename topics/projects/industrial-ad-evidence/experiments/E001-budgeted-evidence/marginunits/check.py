"""D56. Independent checks of frozen actions by ranked cutoffs, exact permutation identities and transfer."""
from fractions import Fraction
from itertools import permutations
from math import comb
import numpy as np
import pandas as pd
from common import OUT,expired,parent_file,save
from learnallocation.fit import NAMES
from marginunits.units import PLANS,units,piece
from marginunits.pairing import binary
from scorecard import parents,metric,dump_metrics
from validationcost.law import ranklaw


def synthetic():
    # Distinct and simultaneous crossings in either direction, including zero.
    b=np.array([-6.,-3.,-3.,0.,0.,1.,1.,2.,6.])
    g=np.array([0,1,1,0,1,0,0,1,1],bool)
    for t in (-3.,0.,2.):
        for hi in (0,1):
            init,seq=piece(t,b,hi,g)
            for factor in ({x for x,_ in seq}|{Fraction(1),Fraction(1,11),Fraction(11)}):
                for direction in (-1,0,1):
                    count=init+sum(step for x,step in seq if x<factor or (x==factor and
                                   (direction==1 or (direction==0 and step>0))))
                    exact=factor+Fraction(direction,10000)
                    ref=sum((exact if a else 1)*int(z)>=(exact if hi else 1)*int(t) for a,z in zip(g,b))
                    assert ref==count
    perm=np.array(list(permutations(range(6))))
    for l in range(7):
        for h in range(7):
            x=((perm<h)*1-(np.arange(6)<l)).astype(int)
            y=np.sort(x)[:,::-1]
            for k in range(7):
                assert abs(binary(6,l,h,k)-y[:,:k].sum(1).mean())<1.e-10


def rates(x,b):
    v,w=ranklaw(b,30,2)
    return (x[...,None]>v)@w


def probe(meta,mx,col,acts,marks,flips):
    rep=meta["rep"]
    n=len(col["tiny"])
    for cut in flips[rep]:
        add=(1.e-10 if cut["direction"]=="right" else -1.e-10) if cut["kind"]=="open" else 0.
        ratio=Fraction(cut["exact"])
        c=float(ratio)+add
        delta=np.zeros(2)
        for mult,plan in zip((1,-1),cut["contrast"].split("-")):
            u=acts[plan]
            l="196" if plan=="196" else "98"
            x=np.where(u,mx["392"],mx[l])
            y=np.where(u,c*x,x)
            score=rates(y[:n],y[n:])
            # At a boundary compare exact dyadics with the precise rational factor.
            if not add:
                close=np.isclose(y[:n,None],y[None,n:],rtol=1.e-13,atol=0).any(1)
                if close.any():
                    b=sorted([Fraction(float(z))*(ratio if t else 1) for z,t in zip(x[n:],u[n:])],reverse=True)
                    w=ranklaw(np.zeros(56),30,2)[1]
                    for j in np.flatnonzero(close):
                        a=Fraction(float(x[j]))*(ratio if u[j] else 1)
                        score[j]=sum(weight for m,weight in zip(b,w) if a>m)
            v=np.where(u[:n],col["vh"]["392"],col["vh"][l])
            delta+=mult*np.array([score@v,score@(~col["pos"])])
        marks.append(dict(**meta,contrast=cut["contrast"],direction=cut["direction"],half=delta[0],fp=delta[1]))


def main():
    synthetic()
    source,model,original=parents()[:3]
    a,b=parents()[4:6]
    def read(job,file):
        return pd.read_csv(parent_file(job,file+".csv"))
    raw=read(a,"flips")
    flips={r:[] for r in raw.rep.unique()}
    for r in raw[(raw.metric=="half")&(raw.band=="all")].to_dict("records"):
        for d in ("left","right"):
            if pd.isna(r[d]):
                continue
            flips[r["rep"]].append(dict(direction=d,kind=r[d+"_kind"],contrast=r["contrast"],exact=r[d+"_exact"],
                                         half=r[d+"_half"],fp=r[d+"_fp"]))
    marks=[]; moments=[]
    for meta,ix,risk,acts,col,mx,_,_ in units(source,model):
        probe(meta,mx,col,acts,marks,flips)
        # Both first and second moments are needed for nonbinary R30 payoffs.
        n=len(ix)
        bins=np.empty(n,int)
        bins[np.lexsort((ix,-risk))]=3*np.arange(n)//n
        z=np.stack([mx["98"],mx["392"]],1)
        for plan in ("signed","risk","tiny","maximum"):
            pool=np.where(acts[plan][n:],mx["392"][-56:],mx["98"][-56:])
            for rule,w in (("R",rates(z[:n],pool)),("T",z[:n]>0)):
                for loc in ("center","vh"):
                    e=w*np.stack([col[loc]["98"],col[loc]["392"]],1)
                    for scheme,tags in (("risk",bins),("risk_class",bins*2+col["tiny"])):
                        for g in np.unique(tags):
                            l,h=e[tags==g].T.astype(float)
                            moments.append(dict(**meta,scheme=scheme,plan=plan,endpoint=rule+"_"+loc,bin=g,
                                actual_energy=(h-l)@(h-l),random_energy=l@l+h@h-2*l.sum()*h.mean()))
    fields=["rep","contrast","direction"]
    checked=pd.DataFrame(marks).groupby(fields)[["half","fp"]].sum()/8
    truth=pd.DataFrame([dict(rep=r,**v) for r in flips for v in flips[r]]).set_index(fields)
    np.testing.assert_allclose(checked.values,truth.loc[checked.index,["half","fp"]].values,atol=1.e-9,rtol=0)
    checked.to_csv(OUT/"checked.csv")
    expired()
    k=["rep","fold","product","side","plan"]
    x=read(a,"halves")
    halves=x[x["mode"]=="base"].set_index(k)
    s=read(b,"strata")
    orig=read(original,"half")
    orig=orig[orig.plan.isin(PLANS.values())].copy()
    orig["plan"]=orig.plan.map({v:q for q,v in PLANS.items()})
    orig=orig.set_index(k+["loc"])
    tier=s.groupby(k+["scheme","endpoint"]).real.sum().reset_index()
    for ep,d in tier.groupby("endpoint"):
        rule,head=ep.split("_")
        loc=d.assign(loc=head).set_index(k+["loc"])
        ref=orig.reindex(loc.index)
        np.testing.assert_allclose(loc.real,ref[rule+"_half"],rtol=0,atol=1.e-9)
    np.testing.assert_allclose(s.uniform,s.low+(s.high-s.low)*s.k/s.n,rtol=0,atol=1.e-10)
    index=k+["endpoint","scheme","bin"]
    cols=["actual_energy","random_energy"]
    mom=pd.DataFrame(moments).set_index(index)
    np.testing.assert_allclose(s[cols].values,mom.loc[s.set_index(index).index,cols].values,rtol=0,atol=1.e-10)
    by=s.groupby(["rep","plan","endpoint","scheme","product"])[["real","uniform","oracle","transfer","gain",
                           "avoid","target","real_transfer","actual_plus","actual_minus","shuffle"]].sum()/8
    by.to_csv(OUT/"products.csv")
    q=read(b,"pairs")
    keys=["rep","plan","endpoint","scheme","fold","target_fold"]
    trans=q.groupby(keys)[["transfer","real_transfer"]].sum().reset_index()
    trans=trans[(trans.fold>0)&(trans.target_fold>0)]
    held=trans.groupby(keys[:4]).agg(transfer=("transfer","mean"),actual=("real_transfer","mean"),
                wins=("transfer",lambda z:(z>1.e-9).sum()),real_wins=("real_transfer",lambda z:(z>1.e-9).sum()))
    held.to_csv(OUT/"other.csv")
    # Query and normal assignment are crossed with the other gate held fixed.
    gr=x.groupby(["rep","mode","fold","plan"])[["half","fp","micro","center","Rc","hi_half","hi_fp"]].sum()
    rows=[]
    for plan,ref in (("signed","risk"),("signed","196"),("risk","196"),("tiny","196"),
                     ("signed","risk_signed"),("signed_risk","risk"),("signed","signed_risk"),("risk_signed","risk")):
        diff=gr.xs(plan,level="plan")-gr.xs(ref,level="plan")
        for (rep,mode),t in diff.groupby(level=["rep","mode"]):
            vals=t.mean().to_dict()
            rows.append(dict(rep=rep,mode=mode,contrast=plan+"-"+ref,wins=(t.half>1.e-9).sum(),
                      other=t[t.index.get_level_values("fold")>0].half.mean(),**vals))
    change=pd.DataFrame(rows)
    change.to_csv(OUT/"changes.csv",index=False)
    omit=change[change["mode"].str.startswith("omit")].groupby(["rep","contrast"]).agg(
        lo=("half","min"),hi=("half","max"),fp_lo=("fp","min"),fp_hi=("fp","max"))
    omit.to_csv(OUT/"omit.csv")
    y=x[(x.plan=="signed")&x["mode"].str.startswith("omit")].scale
    quantiles=np.quantile(y,[0,.025,.5,.975,1]).tolist()
    dump_metrics([metric("DINO56","six-dev",r["rep"]+"."+r["contrast"],"delta_half",r["half"],"items","changes.csv")
                  for r in rows if r["mode"]=="base"])
    save("summary.json",dict(inputs=parents(),crossings=len(checked),replay=len(tier),strata=len(s),
                             leave1=quantiles,overlap="leave 0 out of both source and target"))


if __name__=="__main__":
    main()
