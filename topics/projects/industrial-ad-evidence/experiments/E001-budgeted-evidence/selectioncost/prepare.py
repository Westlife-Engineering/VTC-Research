"""D75a. Fixed-menu audit on six already-used products. Export counts and rank outcomes only."""
import numpy as np
import pandas as pd
from common import OUT,expired,save,parent_file
from contrast.score import P
from evidence.verify import groups
from scorecard import read,parents,table
from scale.score import alerts
from reexpand.robust import chances

BENCH="s784.b11.l3-11.n392.mean.none.aligned"
NATIVE="s672.b11"
RULES=("R30","T","R30c","M14","pure")
SHORT=("M392","N672","294-98.A","294-98.B","392-98.A","392-98.B","392-196.A",
       "392-196.B","196.B","294.A")
DESIGNS={BENCH:SHORT[0],NATIVE:SHORT[1]}
for path,width in (("294x4.98x4","294-98"),("392x4.98x4","392-98"),("392x4.196x4","392-196"),
                   ("196x8","196"),("294x8","294")):
    for title,suffix in (("10.11","A"),("11.12","B")):
        if width+"."+suffix in SHORT:
            DESIGNS["carry."+path+".map."+title]=width+"."+suffix
assert tuple(DESIGNS.values())==SHORT


def menu(job):
    times=pd.read_csv(parent_file(job,"macro.csv")).set_index("arm")
    assert times.index.is_unique and len(times)==25
    anchor=times.loc[BENCH,"mean_ms"]
    times["offset"]=times.mean_ms-anchor
    times["percentage"]=times.offset*100/anchor
    times["band"]=abs(times.offset)-.03*anchor
    times["eligible"]=times.band<=0
    assert set(times.index[times.eligible])==set(DESIGNS)
    times["name"]=[DESIGNS.get(k,"") for k in times.index]
    out=times[["name","eligible","mean_ms","p95_ms","forward_ms","reverse_ms","percentage","offset","band"]]
    out.sort_values("mean_ms").to_csv(OUT/"menu.csv")
    return times.loc[list(DESIGNS),"mean_ms"].to_numpy()


def main():
    source,timing,native=parents()[:3]
    classic=parents()[3:11]
    cfg=read(source)
    assert cfg["native"]==native and cfg["bases"]==classic
    costs=menu(timing)
    old=pd.read_csv(parent_file(source,"by.csv")).set_index(["product","arm","fold"])
    measured=pd.read_csv(parent_file(timing,"by.csv")).set_index(["product","arm"])
    assert old.index.is_unique and measured.index.is_unique
    counts=np.zeros((len(RULES),8,len(P),len(SHORT),2))
    checks=0;by=[]
    for pi,p in enumerate(P):
        expired()
        rows,h,g,ref=groups(p)
        ids=[r["id"] for r in rows+h]
        stop=len(rows)
        tiny=np.array([r["tiny"] for r in rows[16:]],bool)
        neg=np.array([not r["label"] for r in rows[16:]],bool)
        assert read(source,p+".json")["ids"]==ids==read(native,p+".json")["ids"]
        by.append(dict(product=p,n=len(neg),tiny=tiny.sum(),normal=neg.sum()))
        members=None
        # Each donor's own score as a cut. The two held reference blocks are stored as NaN.
        rates=np.full((8,len(SHORT),64,2),np.nan)
        scores=np.full((8,len(SHORT),64),np.nan)
        with np.load(parent_file(source,p+".npz")) as raw,np.load(parent_file(native,p+".npz")) as companion:
            for f,job in enumerate(classic):
                expired()
                rec=read(job,p+".json")
                assert rec["ids"]==ids
                roster=rec["rest"][:8*f]+rec["refs"]+rec["rest"][8*f:]
                if members is None:
                    members=roster
                    assert len(set(members))==64 and not set(members)&set(ids)
                assert members==roster
                keep=np.arange(64)//8!=f
                with np.load(parent_file(job,p+".npz")) as base:
                    for j,(arm,label) in enumerate(DESIGNS.items()):
                        x,prefix=(base,arm) if arm==BENCH else (companion if arm==NATIVE else raw,f"f{f}."+arm)
                        s=x[prefix+".s"]
                        q=x[prefix+".q"][:,1,1]
                        assert len(s)==len(ids)+56 and len(q)==len(neg)
                        assert not q[~tiny].any() and np.isin(q,[0,1]).all()
                        record=old.loc[p,arm,f]
                        if not f:
                            m=measured.loc[p,arm]
                            assert m.half2048==record.T_half2048 and m.fp==record.T_fp
                            checks+=2
                        v=s[16:stop];donor=s[-56:]
                        scores[f,j,keep]=donor
                        gated=v[:,None]>donor
                        rates[f,j,keep]=np.column_stack([q@gated,neg.astype(float)@gated])
                        assert len(np.unique(v[neg]))==neg.sum()
                        for ri,rule in enumerate(RULES):
                            if rule=="pure":
                                pair=(q.sum(),0.)
                                assert record.pure==pair[0]
                            elif rule=="M14":
                                a=alerts(v[tiny,None]>v[neg],14)
                                pair=(a@q[tiny],neg.sum()/15)
                                assert abs(record.m14_half*tiny.sum()-pair[0])<1.e-9
                            else:
                                a=(v>s[:16].max()).astype(float) if rule=="T" else chances(v,donor,30,2 if rule=="R30" else 1)
                                pair=(a@q,a@neg)
                                np.testing.assert_allclose(pair,[record[rule+"_half2048"],record[rule+"_fp"]],rtol=0,atol=1.e-9)
                            counts[ri,f,pi,j]=pair
                            checks+=2 if rule in ("R30","T","R30c") else 1
        np.savez_compressed(OUT/(p+".npz"),scores=scores,rates=rates)
    table("cohort.csv",by)
    np.savez_compressed(OUT/"panel.npz",counts=counts,costs=costs,
          denominators=np.array([[v["tiny"],v["normal"]] for v in by]))
    save("summary.json",dict(inputs=parents(),checks=checks,products=P,arms=SHORT,rules=RULES,
         anchor=BENCH,band=.03,n=counts.shape,metric="Expected tiny half-count and FP; M14 fixed leave-one-out FP. Pure has no alert."))


if __name__=="__main__":
    main()
