"""ALIAS3b. Compare continuous row signs and sign changes, both polarities.

Each template has the same absolute pixel-by-pixel treatment at source.
All means and intervals at the top level keep the base normal as a unit.
"""
from collections import Counter
import numpy as np
from common import OUT, expired, save
from phasegrid.score import split
from samplingnull.geometry import LENGTH
from samplingnull.signed import CAPS3, KINDS, MODES3, PLANS
from samplingnull.score import P, S, VIEWS, TAP, N, HIGH, areas, datasets, evaluate
from scorecard import parents, read, table, metric, dump_metrics


def load_job(job,p):
    meta = read(job)
    assert meta["modes"]==list(MODES3) and meta["signed"]
    z,patches,log,cfg = datasets(job,p)
    fields = ("source_energy","source_l1","center_energy","signed_center","area","length","old_length",
              "center","old_center","cap_rows","changed","high_peak","high_energy","high_l1")
    data = {k:np.array([[[float(log[i,j,m][k]) for m in MODES3] for j in range(len(PLANS))]
                     for i in range(16)]) for k in fields}
    assert np.all(data["source_energy"]>0)
    assert np.all(data["source_energy"]==data["source_energy"][:,:,:1])
    assert np.array_equal(data["signed_center"][...,::2],-data["signed_center"][...,1::2])
    assert np.all(data["length"]>=data["old_length"])
    # Distinct settings can collapse to the same plan if headroom binds.
    d = patches[:,:,2]
    same = np.all(d[:,::2]==d[:,1::2],axis=(2,3))
    geo = []
    for j,(site,cap) in enumerate(PLANS):
        where = cfg["sites"][site]
        entry = dict(product=p,site=site,cap=cap,y=where[0],x=where[1],slope=where[2],
                     headroom=where[3],repeated=same[:,site].sum(),n=16)
        for f in ("center","old_center","length","old_length","cap_rows","source_energy","area"):
            entry[f] = data[f][:,j,0].mean()
        entry["fully_changed"] = (data["length"][:,j,0]==LENGTH).sum()
        entry["at_least24"] = (data["length"][:,j,0]>=24).sum()
        for t,k in enumerate(KINDS):
            entry[k+"_energy"] = data["high_energy"][:,j,2*t:2*t+2].mean()
            entry[k+"_center"] = np.abs(data["signed_center"][:,j,2*t:2*t+2]).mean()
        geo.append(entry)
    for v,kind in enumerate(VIEWS):
        mask,zone = areas(patches,kind)
        for j,tap in enumerate(TAP):
            maps = split(z[:,:,v,j].reshape(-1,N*N//4,4),HIGH).reshape(16,-1,N*N)
            for op in (("far32","g2","source32") if kind=="crop" else ("far32","g2")):
                key = f"{kind}.b{tap}.{op}"
                result = evaluate(maps,mask,zone,op,MODES3)
                for k,val in result.items():
                    data[key+"."+k] = val
    np.savez_compressed(OUT/(p+".npz"),**data)
    save(p+".json",dict(ids=cfg["ids"],sites=cfg["sites"],source=job,geometry=meta["geometry"]))
    return data,geo,cfg


def outcomes(data,key,treatment,control):
    a,b = (1+2*KINDS.index(k) for k in (treatment,control))
    field = lambda f:data[key+"."+f]
    def side(z):
        return z[...,a:a+2],z[...,b:b+2]
    x,y = side(field("hit"))
    r = dict(hit=x,hit_ctrl=y)
    src = data["high_energy"] if key.startswith("resize") else data["source_energy"]
    ea,eb = side(np.concatenate([src[...,:1],src],-1))
    r["higher_energy"] = ea>eb
    r["energy_difference"] = ea-eb
    for k in ("global","local"):
        score = field(k+"_score")
        z,w = side(score)
        u,v = side(field(k+"_p"))
        clean = score[...,0,None]
        r.update({k+"_"+n:d for n,d in dict(win=z>w,loss=z<w,triple=z>np.maximum(w,clean),
                    above=z>clean,margin=z-w,change=z-clean,p=u,ctrl=v,gain=u-v).items()})
        if k=="global":
            r.update(joint=u*x,joint_ctrl=v*y)
    return r


def summarize(items):
    rng = np.random.default_rng(174152)
    count = np.stack([rng.multinomial(16,np.full(16,1/16),size=S) for _ in P],axis=1)
    tools = [k[:-4] for k in items[0] if k.endswith(".hit")]
    dense = np.stack([r["length"][:,:,0] for r in items])
    out, by, tails, signs = [],[],[],[]
    for key in tools:
        expired()
        for tr,ctrl in [("constant","scramble"),("halves","scramble"),("constant","blocks"),("blocks","scramble")]:
            vals = [outcomes(a,key,tr,ctrl) for a in items]
            for cap in CAPS3:
                use = np.array([k==cap for j,k in PLANS])
                header = dict(arm=f"{key}.{tr}.{ctrl}.{cap}",view=key,cap=cap,treatment=tr,control=ctrl)
                z = dict(**header,n=int(use.sum()*96),bases=96)
                pieces = [dict(product=p,**header,n=int(use.sum()*16)) for p in P]
                strata = [("all",np.ones_like(dense[:,:,use],bool)),("under24",dense[:,:,use]<24),
                           ("24to31",(dense[:,:,use]>=24)&(dense[:,:,use]<32)),("all32",dense[:,:,use]==32)]
                groups = [dict(**header,coverage=name,n=int(mask.sum()),
                    bases=int(mask.any(-1).sum())) for name,mask in strata]
                polarity = [dict(**header,sign=v) for v in ("plus","minus")]
                for f in vals[0]:
                    allvals = np.stack([v[f][:,use] for v in vals])
                    centers = allvals.mean(-1)
                    average = centers.mean(-1)
                    z[f] = average.mean()
                    if f in ("global_gain","local_gain","global_win","local_win","global_margin","local_margin"):
                        boot = np.einsum("ij,kij->k",average,count)/96
                        z[f+"_lo"],z[f+"_hi"] = np.percentile(boot,[2.5,97.5])
                    for row,value in zip(pieces,average.mean(-1),strict=True):
                        row[f] = value
                    for g,(_,mask) in zip(groups,strata,strict=True):
                        g[f] = centers[mask].mean() if mask.any() else None
                    for g,v in zip(polarity,allvals.mean((0,1,2)),strict=True):
                        g[f] = v
                out.append(z)
                if key.endswith((".far32",".source32")):
                    by+=pieces
                    tails+=groups
                    signs+=polarity
    return out,by,tails,signs


def main():
    index = {read(j)["product"]:j for j in parents()[:6]}
    data,geo = [],[]
    counts = Counter()
    for p in P:
        expired()
        raw,rows,cfg = load_job(index[p],p)
        data.append(raw)
        geo+=rows
        for k in ("bytes_compared","errors","plans","variants","inactive","fully_active","old_full"):
            counts[k]+=cfg[k]
    macro,by,tails,signs = summarize(data)
    for k,r in (("macro",macro),("by",by),("coverage",tails),("polarity",signs),("geometry",geo)):
        table(k+".csv",r)
    dump_metrics([metric("ALIAS3b","six-trainfit",r["arm"],"global_gain",r["global_gain"],"difference","macro.csv") for r in macro])
    save("summary.json",dict(index=index,counts=dict(counts),modes=["clean",*MODES3],tap=TAP,views=VIEWS,
        bases=96,arms=len(macro),design=PLANS,
        comparison="Both signs of each change averaged before weighting. Window and full score separate.",
        scope="All synthetic edits on training normals. Variants correlated within one base.",
        spacing="far32 assumes 1024 pixels of content. source32 in crop is 32 of 784 actual source pixels.",
        ranks="Probability of beating random 14 of the other 15 clean bases within same product.",
        energy="Reported in RGB code values squared. Center crop keeps source energy, resize can change it.",
        intervals="4096 paired base resamples within product, conditional on the fixed clean comparisons."))


if __name__=="__main__":
    main()
