"""DINO25. Optimize a separated pair instead of anchoring it at the maximum.

The two readouts differ only if keeping the highest site excludes a better
feasible pair. Compare in the same score units and after refitting.
"""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups,mask_cells
from mapfusion.maxpair import optimize,prefix
from mapfusion.pair import source,resize
from mapfusion.suppress import block
from peakspace.peaks import select,get
from scale.score import alerts
from scorecard import read,parents,table,metric,dump_metrics
from smalltower.pairs import summarize,gate,cutoff_law


def assess(s,x,loc,f,tiny,neg,g,rows):
    stats,flag,beats,pm=summarize(s,g,rows)
    call=gate(x,stats["cut"],"r15")
    cut,mass=cutoff_law(s[neg])
    req=gate(x[tiny],cut[:,None],"r15")
    joint=mass@((s[tiny]>cut[:,None])*np.where(req,loc,f))
    at=np.where(call[tiny],loc,f)
    stats.update(calls=call[16:len(rows)].sum(),normal_calls=call[neg].sum(),hit=at.sum(),full_hit=loc.sum(),
        alert_hit=(at&flag[tiny]).sum(),m14_hit=joint.mean())
    return stats,flag,beats,pm,at,call


def analyze(job,curve,prior,p,low,high):
    rows,h,g,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    assert ids==read(job,p+".json")["ids"]==read(prior,p+".json")["ids"]
    a,x,first=source(curve,p,low,ids,refs,"g2")
    b,y,last=source(curve,p,high,ids,refs,"far32")
    tiny=g["pos"][g["tiny"][g["pos"]]]
    neg=g["neg"]
    dev=np.arange(16,len(rows))
    n=high//14
    lmask,hmask=(mask_cells([rows[i] for i in tiny],size//14) for size in (low,high))
    f=get(lmask,first[tiny]).sum(1)>0
    q=resize(a,n,"near")
    by=[]
    raw={}
    with np.load(parent_file(job,p+".npz")) as old,np.load(parent_file(prior,p+".npz")) as deleted:
        for mechanism,w in (("mean",0.),("shape25",.25),("shape50",.5)):
            d=(q*w+b*(1-w)).reshape(len(x),-1)
            orig="high" if mechanism=="mean" else mechanism
            for r in (32,64,100):
                expired()
                name=f"{mechanism}.r{r}"
                arm="far"+str(r)
                greedy=select(d,n,arm)
                opt=optimize(d,n,r)
                assert (opt.score>=greedy.score).all()
                moved=(opt.positions!=greedy.positions).any(1)
                assert (opt.positions[moved,0]!=greedy.positions[moved,0]).all()
                # With the best site known, the greedy second site gives a
                # lower bound on the best pair and an upper cutoff for losers.
                unseen=greedy.threshold
                assert (opt.threshold>=unseen-2.e-13).all()
                if r==32:
                    assert np.array_equal(greedy.positions,old[orig+".pos"])
                def form(v):
                    return np.clip(.5*(x+v) if mechanism=="mean" else v,x-1.5,x+1.5)
                for how,sel in (("greedy",greedy),("maxsum",opt)):
                    report=name+"."+how
                    z=sel.score
                    hit=get(hmask,sel.positions[tiny]).sum(1)>0
                    s=form(z)
                    if how=="greedy" and r==32:
                        check=old[mechanism+".bound.s"]
                        np.testing.assert_allclose(check,s,atol=1.e-12,rtol=0)
                        # Use bitwise original formula if standardization order differs.
                        s=check
                    summary,flag,beats,pm,found,call=assess(s,x,hit,f,tiny,neg,g,rows)
                    if how=="greedy":
                        a0,hit0,beats0,pm0=flag,found,beats,pm
                    else:
                        assert (s>=raw[name+".greedy.score"]-2.e-13).all()
                    common=alerts(beats&beats0,14)
                    raw[report+".ix"]=sel.positions
                    raw[report+".score"]=s
                    raw[report+".alarm"]=flag
                    raw[report+".call"]=call
                    log=dict(arm=report,model=mechanism,radius=r,rule=how,product=p,
                        prefix=prefix(n,r),changed=moved[dev].sum(),train=moved[:16].sum(),
                        changed_tiny=moved[tiny].sum(),changed_normal=moved[neg].sum(),
                        lift_max=(opt.score-greedy.score)[dev].max(),
                        lift=(opt.score-greedy.score)[dev].sum(),
                        micro_up=(flag[tiny]&~a0[tiny]).sum(),micro_down=(~flag[tiny]&a0[tiny]).sum(),
                        fp_up=(flag[neg]&~a0[neg]).sum(),fp_down=(~flag[neg]&a0[neg]).sum(),
                        report_up=(found&~hit0).sum(),report_down=(~found&hit0).sum(),
                        rank_up=(pm-common).sum(),rank_down=(pm0-common).sum(),**summary)
                    for label,ix in (("self",sel.positions),("first",greedy.positions)):
                        mask=block(ix,n,0)
                        du=np.where(mask,-np.inf,d)
                        rem=select(du,n,arm) if how=="greedy" else optimize(du,n,r)
                        revise=form(rem.score)
                        same=~get(mask,sel.positions).any(1)
                        np.testing.assert_allclose(revise[same],s[same],rtol=0,atol=1.e-12)
                        revise[same]=s[same]
                        if r==32 and how=="greedy":
                            cached=deleted[mechanism+"."+orig+".r0.own.score"]
                            np.testing.assert_allclose(cached,revise,rtol=0,atol=1.e-12)
                            revise=cached
                        if how=="maxsum":
                            assert (rem.score<=sel.score).all() and (revise<=s+1.e-13).all()
                        alt=np.where(call,revise,s)
                        pred=alt>summary["cut"]
                        if how=="maxsum":
                            assert not (pred&~flag).any()
                        raw[report+"."+label+".remaining"]=alt
                        log.update({label+"_raised":(alt[dev]>s[dev]+1.e-12).sum(),
                            label+"_added":(pred[dev]&~flag[dev]).sum(),
                            label+"_removed":(~pred[dev]&flag[dev]).sum(),
                            label+"_lost":(~pred[tiny]&flag[tiny]).sum(),
                            label+"_cleared":(~pred[neg]&flag[neg]).sum()})
                    renorm=form(standard(z))
                    ds,fl,*_=assess(renorm,x,hit,f,tiny,neg,g,rows)
                    log.update(std_m14=ds["m14"],std_joint=ds["m14_hit"],std_micro=ds["micro"],std_fp=ds["fp"])
                    raw[report+".normalized"]=renorm
                    by.append(log)
    save(p+".json",dict(ids=ids,tiny=tiny.tolist()))
    np.savez_compressed(OUT/(p+".npz"),**raw)
    return by


def aggregate(by):
    macro=[]
    key=("arm","model","radius","rule","prefix")
    for arm in dict.fromkeys(r["arm"] for r in by):
        a=[r for r in by if r["arm"]==arm]
        assert [r["product"] for r in a]==list(P)
        d={k:a[0][k] for k in key}
        for k in a[0]:
            if k in (*key,"product","cut"):
                continue
            v=np.array([r[k] for r in a])
            if k in ("roc05","roc05_all","auc_all","m14","m14_hit","std_m14","std_joint"):
                d[k]=v.mean()
            elif k=="lift_max":
                d[k]=v.max()
            else:
                d[k]=v.sum()
        macro.append(d)
    return macro


def main():
    prior=parents()[0]
    job=read(prior)["source"]
    info=read(job)
    curve=read(read(read(info["source"])["source"])["curve"])
    by=[r for p in P for r in analyze(job,curve,prior,p,info["low"],info["high"])]
    macro=aggregate(by)
    table("macro.csv",macro)
    table("by.csv",by)
    dump_metrics([metric("DINO25","six-dev",r["arm"],"m14_hit",r["m14_hit"],"ratio","macro.csv") for r in macro])
    save("summary.json",dict(source=job,deleted=prior,low=info["low"],high=info["high"],arms=len(macro),
         primary="r32, unaltered map units, threshold refitted on the same trainfit. Earlier gate and stop fixed on deletion.",
         check="Maximum sum is monotone for fixed scales. Delete self or original greedy pair. No pixel edits.",
         sensitivity="Radii 64,100 on same maps. std normalizes pooled high or merged score using its own 16 fit values."))


if __name__=="__main__":
    main()
