"""DINO69a. Exact continuation and same-capacity controls on D62 paired pools."""
import numpy as np
from itertools import product
from common import OUT,save,expired,parent_file
from contrast.score import P
from evidence.verify import groups
from productmix.upper import load_csv
from scorecard import parents,read
from validationcost.law import ranklaw,joint

PAIRS=(("b11","map.11.12"),("b11","image.11.12"),("b10","map.10.11"))
FIXED=("b10","b11","b12","map.10.11","map.11.12","image.11.12","add.11.12")
RULES=("R30","T","R30c")
SCALES=("max","avg")
WIDTHS=(.25,.5,1.,1.5,2.,3.)
POLICIES=("neg","band")
CUTS=("original","refit")
OPTIONS=tuple(product(PAIRS,SCALES,WIDTHS,POLICIES,CUTS))
CORE=("half","micro","fp","tp")
FEATURES=CORE+("calls","normal","tiny","positive","low","high","high_tiny",
    "deep_half","loc_gain","loc_loss","full_same_cut","micro_same_cut","fp_same_cut",
    "early_same_cut","shuffled","shuf_micro","shuf_fp","balanced","bal_micro","bal_fp",
    "half_win","half_loss","alarm_win","alarm_loss","disagree","pure_paid")


def standard(raw,scale):
    x=raw.astype(float)
    t=x[:16]
    assert np.isfinite(x).all() and t.std()>1.e-8
    return (x-(t.max() if scale=="max" else t.mean()))/t.std()


def law(v,rule):
    if rule=="T":
        return np.array([v[:16].max()]),np.ones(1)
    return ranklaw(v[-56:],30,2 if rule=="R30" else 1)


def both(a,b,rule):
    if rule=="T":
        return np.ones((1,1))
    return joint(a[-56:],b[-56:],30,2 if rule=="R30" else 1)


def control(raw,q,rule,y,tiny):
    s=raw[16:16+len(y)]
    cut,w=law(raw,rule)
    hit=(s[:,None]>cut)@w
    return np.column_stack((q*hit,tiny*hit,(~y)*hit,y*hit))


def decide(x,y,c,r,plan):
    lo=x+r<=c
    hi=(x-r>c) if plan=="band" else np.zeros_like(lo)
    assert not (lo&hi).any()
    call=~(lo|hi)
    hit=hi|(call&(y>c))
    return lo,hi,call,hit


def policy(x,y,qx,qy,pos,tiny,rule,r,plan,fit):
    # x and y include training normals, development, G02 then 56 donor normals.
    raw=np.minimum(x+r,y)
    if plan=="band":
        raw=np.maximum(raw,x-r)
    donors=raw if fit=="refit" else y
    c,w=law(donors,rule)
    base,base_w=law(y,rule)
    sl=slice(16,16+len(pos))
    s,t=x[sl,None],y[sl,None]
    lo,hi,call,hit=decide(s,t,c,r,plan)
    assert np.array_equal(hit,raw[sl,None]>c)
    cheap=s>c
    late=t>c
    assert np.array_equal(hit,np.where(call,late,cheap))
    first=cheap&qx[:,None]
    second=late&qy[:,None]
    final=np.where(call,second,first)
    oracle=hit&qy[:,None]
    prob=hit@w
    pay=call@w
    half=final@w
    # Uniform permutation of the realized decision to continue, not of unseen scores.
    simple=call.mean(0)
    def frequency(mask):
        n=mask.sum(0)
        return (call&mask).sum(0)/np.maximum(n,1)
    balanced=np.where(cheap,frequency(cheap),frequency(~cheap))
    assert np.max(np.abs(balanced.sum(0)-call.sum(0)))<1.e-9
    def shuffle(p):
        vals=p*late+(1.-p)*cheap
        alarm=vals@w
        return (p*second+(1.-p)*first)@w,tiny*alarm,(~pos)*alarm
    unif=shuffle(simple)
    nested=shuffle(balanced)
    # Exact paired flips vs full, preserving the identity of each threshold draw.
    old=t>base
    old_alarm=old@base_w
    old_half=old_alarm*qy
    if fit=="original" or rule=="T":
        shared=((old&hit)@w)
        common=((old&final)@w)*qy
    else:
        p=both(y,donors,rule)
        linked=old@p
        shared=(linked*hit).sum(1)
        common=(linked*final).sum(1)*qy
    assert np.all(common<=np.minimum(old_half,half)+1.e-10)
    assert np.all(shared<=np.minimum(old_alarm,prob)+1.e-10)
    # 'disagree' counts no-call disagreements against the *uncapped* final at this cutoff.
    vec=(half,prob*tiny,prob*(~pos),prob*pos,pay,pay*(~pos),pay*tiny,pay*pos,lo@w,hi@w,(hi@w)*tiny,
         oracle@w,(final&~oracle)@w,(oracle&~final)@w,second@w,(late@w)*tiny,(late@w)*(~pos),first@w,
         *unif,*nested,half-common,old_half-common,prob-shared,old_alarm-shared,
         (hit!=late)@w, np.where(call,qy[:,None],qx[:,None])@w)
    assert len(vec)==len(FEATURES)
    return np.stack(vec,1)


def collect(job,same,fold,p,rows,golden):
    batch=rows[16:]
    n=len(batch)
    pos=np.array([r["label"] for r in batch],bool)
    tiny=np.array([r["tiny"] for r in batch],bool)
    ids=read(job,p+".json")
    assert ids["ids"]==read(same,p+".json")["ids"]
    assert ids["ids"][:len(rows)]==[v["id"] for v in rows]
    assert len(set(ids["refs"]+ids["rest"]))==64
    data={}
    with np.load(parent_file(job,p+".npz")) as f,np.load(parent_file(same,p+".npz")) as h:
        for key in FIXED:
            source,stem=(h,f"f{fold}.{key}.") if key.startswith("image") else (f,key+".")
            raw=source[stem+"s"]
            q=source[stem+"q"][:,1,1]
            assert len(q)==n and len(raw)==len(ids["ids"])+56 and np.isin(q,[0,1]).all()
            data[key]=(raw,q.astype(bool))
    fixed=[]
    for k,(s,q) in data.items():
        block=[]
        for rule in RULES:
            stats=control(s,q,rule,pos,tiny)
            want=golden[fold,p,k]
            np.testing.assert_allclose(stats.sum(0),[float(want[rule+"_"+v]) for v in ("half2048","micro","fp","tp")],rtol=0,atol=1.e-9)
            block.append(stats)
        fixed.append(np.stack(block))
    choices=[]
    scaled={(k,s):standard(v[0],s) for k,v in data.items() for s in SCALES}
    for (first,last),scale,r,plan,fit in OPTIONS:
        x,y=scaled[first,scale],scaled[last,scale]
        qx,qy=data[first][1],data[last][1]
        batch=np.stack([policy(x,y,qx,qy,pos,tiny,rule,r,plan,fit) for rule in RULES])
        choices.append(batch)
    return ids,np.stack(fixed),np.stack(choices)


def main():
    jobs=parents()[:8]
    cross,same=parents()[8:10]
    assert list(range(8))==[read(j)["fold"] for j in jobs]
    assert read(cross)["jobs"]==jobs==read(same)["prior"]
    golden={(int(v["fold"]),v["product"],v["arm"]):v for job in (*jobs,same) for v in load_csv(job,"by")}
    count=0
    for p in P:
        rows=groups(p)[0]
        sets=[];fixed=[];values=[]
        for f,job in enumerate(jobs):
            expired()
            meta,a,b=collect(job,same,f,p,rows,golden)
            fixed.append(a);values.append(b)
            sets.append(meta)
            print(p,f,len(rows)-16,flush=True)
        members=sum([m["refs"] for m in sets],[])
        assert len(set(members))==64
        for j,m in enumerate(sets):
            assert m["rest"]==members[:8*j]+members[8*j+8:]
        raw=np.stack(values)
        assert np.all(np.isfinite(raw))
        np.savez_compressed(OUT/(p+".npz"),controls=np.stack(fixed),panel=raw)
        save(p+".json",dict(ids=[r["id"] for r in rows[16:]],members=members))
        count+=len(rows)-16
    assert count==506
    save("summary.json",dict(jobs=jobs,cross=cross,same=same,options=OPTIONS,fixed=FIXED,rules=RULES,fields=FEATURES,
       order="fold, policy or fixed, rule, development item, metric. Controls use first four metrics.",
       note="Same donor draw. Same continuation count under random assignment, either by product or also by early sign."))


if __name__=="__main__":
    main()
