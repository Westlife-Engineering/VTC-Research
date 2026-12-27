"""DINO23c. Which high reads depend on the locations they report?

Suppress candidate distances, not RGB or hidden states. Freeze the first
score, the normal cut and the request. The second selected peak is again
constrained by the newly selected first peak.
"""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from mapfusion.pair import source,resize
from peakspace.peaks import coords,get,select
from scorecard import read,parents,table,metric,dump_metrics
from smalltower.pairs import gate,cutoff_law


def block(ix,n,radius):
    y,x=coords(n)
    d2=np.full((len(ix),n*n),2*n*n+1)
    for j in ix.T:
        d2=np.minimum(d2,(y-y[j,None])**2+(x-x[j,None])**2)
    return d2*1024**2 <= (radius*n)**2


def variants(mask,n):
    yield "own",mask
    for tag,dy,dx in (("horizontal",0,n//2),("vertical",n//2,0),("opposite",n//2,n//2)):
        b=np.roll(mask.reshape(-1,n,n),(dy,dx),axis=(1,2)).reshape(-1,n*n)
        assert np.array_equal(mask.sum(1),b.sum(1))
        yield tag,b


def examine(parent,curve,low,high,p):
    rows,h,g,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    assert ids==read(parent,p+".json")["ids"]
    n=high//14
    a,x,first=source(curve,p,low,ids,refs,"g2")
    b,y,last=source(curve,p,high,ids,refs,"far32")
    q=resize(a,n,"near")
    tiny=g["pos"][g["tiny"][g["pos"]]]
    neg=g["neg"]
    dev=np.arange(16,len(rows))
    reports=("high","shape25","shape50")
    allout=[]
    raw={}
    with np.load(parent_file(parent,p+".npz")) as prior:
        assert np.array_equal(first,prior["first"])
        assert np.array_equal(last,prior["high.pos"])
        for k,weight in (("mean",0.),("shape25",.25),("shape50",.5)):
            evidence=(q*weight+b*(1-weight)).reshape(len(x),-1)
            ref=select(evidence,n,"far32")
            def form(u):
                return np.clip((x+u)/2 if k=="mean" else u,x-1.5,x+1.5)
            matched="high" if k=="mean" else k
            assert np.array_equal(ref.positions,prior[matched+".pos"])
            s=prior[k+".bound.s"]
            np.testing.assert_allclose(form(ref.score),s,rtol=0,atol=1.e-12)
            t=max(s[:16])
            call=gate(x,t,"r15")
            alert=s>t
            assert np.array_equal(alert,prior[k+".bound.alarm"])
            assert np.array_equal(call,prior[k+".bound.call"])
            cuts,mass=cutoff_law(s[neg])
            req=gate(x[tiny],cuts[:,None],"r15")
            positive=s[tiny]>cuts[:,None]
            contested=req&positive
            baseline=alert[tiny]&call[tiny]
            initial_hit=prior["high.hit"].astype(bool)
            for report in reports:
                where,hit=prior[report+".pos"],prior[report+".hit"].astype(bool)
                for radius in (0,32,64):
                    expired()
                    for edit,mask in variants(block(where,n,radius),n):
                        masked=np.where(mask,-np.inf,evidence)
                        out=select(masked,n,"far32")
                        assert np.isfinite(out.score).all() and not get(mask,out.positions).any()
                        revised=form(out.score)
                        # If no originally selected position is affected, keep the original
                        # scalar bitwise. Standardizing before or after pooling can differ by 1 ulp.
                        touches=get(mask,ref.positions).sum(1)
                        same=touches==0
                        assert np.array_equal(out.positions[same],ref.positions[same])
                        np.testing.assert_allclose(s[same],revised[same],rtol=0,atol=1.e-12)
                        revised[same]=s[same]
                        alt=np.where(call,revised,s)
                        removed=alert & (alt<=t)
                        added=~alert & (alt>t)
                        up=(alt-s)>1.e-12
                        delta=s-alt
                        lost=contested&(revised[tiny]<=cuts[:,None])
                        gained=req&~positive&(revised[tiny]>cuts[:,None])
                        saved=baseline&hit&~initial_hit
                        arm=f"{k}.{report}.r{radius}.{edit}"
                        sample=call[dev]&alert[dev]
                        assert sample.sum()==baseline.sum()+np.sum(call[neg]&alert[neg])+np.sum(
                            call[g["pos"]]&alert[g["pos"]]&~g["tiny"][g["pos"]])
                        if edit=="own" and matched==report:
                            assert (touches==2).all()
                        raw[arm+".score"]=revised
                        raw[arm+".ix"]=out.positions
                        raw[arm+".n"]=mask.sum(1).astype(np.int16)
                        allout.append(dict(arm=arm,product=p,score=k,report=report,radius=radius,edit=edit,
                            calls=call[dev].sum(),alerts=sample.sum(),tiny=baseline.sum(),
                            fp=(alert[neg]&call[neg]).sum(),tp=(alert[g["pos"]]&call[g["pos"]]).sum(),
                            touched=(sample&(touches[dev]>0)).sum(),both=(sample&(touches[dev]==2)).sum(),
                            touched_tiny=(baseline&(touches[tiny]>0)).sum(),
                            n_mask=mask[dev][sample].sum(),hit=(baseline&hit).sum(),
                            removed=removed[dev].sum(),added=added[dev].sum(),r_fp=removed[neg].sum(),
                            r_pos=removed[g["pos"]].sum(),r_tiny=removed[tiny].sum(),
                            r_hit=(removed[tiny]&hit).sum(),r_miss=(removed[tiny]&~hit).sum(),
                            new_hit=saved.sum(),r_new_hit=(removed[tiny]&saved).sum(),
                            sum_change=delta[dev][sample].sum(),sum_tiny=delta[tiny][baseline].sum(),
                            increased=up[dev].sum(),rise_max=max(0.,-delta[dev].min()),
                            m14_called=(mass@contested).mean(),m14_called_hit=(mass@(contested&hit)).mean(),
                            m14_removed=(mass@lost).mean(),m14_added=(mass@gained).mean(),
                            m14_r_hit=(mass@(lost&hit)).mean(),
                            m14_new=(mass@(contested&hit&~initial_hit)).mean(),
                            m14_r_new=(mass@(lost&hit&~initial_hit)).mean()))
    np.savez_compressed(OUT/(p+".npz"),**raw)
    save(p+".json",dict(ids=ids,source=parent))
    return allout


def aggregate(by):
    out=[]
    keys=("arm","score","report","radius","edit")
    for arm in dict.fromkeys(a["arm"] for a in by):
        rows=[a for a in by if a["arm"]==arm]
        assert [a["product"] for a in rows]==list(P)
        d={k:rows[0][k] for k in keys}
        for k in rows[0]:
            if k in (*keys,"product"):
                continue
            v=np.array([a[k] for a in rows])
            d[k]=np.max(v) if k=="rise_max" else np.mean(v) if k.startswith("m14") else v.sum()
        d["change"]=d["sum_change"]/d["alerts"]
        d["tiny_change"]=d["sum_tiny"]/d["tiny"]
        out.append(d)
    return out


def main():
    parent=parents()[0]
    info=read(parent)
    curve=read(read(read(info["source"])["source"])["curve"])
    by=[r for p in P for r in examine(parent,curve,info["low"],info["high"],p)]
    macro=aggregate(by)
    table("by.csv",by)
    table("macro.csv",macro)
    table("own.csv",[r for r in by if r["edit"]=="own"])
    dump_metrics([metric("DINO23c","six-dev",r["arm"],"r_tiny",r["r_tiny"],"count","macro.csv") for r in macro])
    save("summary.json",dict(source=parent,low=info["low"],high=info["high"],arms=len(macro),
        intervention="Remove candidate distances at two peak centers and within original-pixel radius. Reselect peaks.",
        null="Roll the whole blocked candidate set by n/2. Count exactly matches, can wrap at boundaries.",
        fixed="Retain first score, gate, fit threshold. m14 retains the original full-score negative cuts.",
        eligible="Only requested high reads can change. Revisions also saved offline for alternate cuts.",
        caution="Post-readout deletion, not pixel replacement or a test of feature-level causality."))


if __name__=="__main__":
    main()
