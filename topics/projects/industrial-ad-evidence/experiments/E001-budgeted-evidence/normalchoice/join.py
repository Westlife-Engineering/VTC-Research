"""DINO31c1. Post-lock linkage to D29 fixed arms and operational cutoffs."""
import csv
from math import comb
import numpy as np
from common import OUT,parent_file,sha,expired,save
from scorecard import read,parents,table
from peakspace.peaks import select
from normalchoice.project import P,SIDES,BLOCKS,index

PIN="91abad959ae6ce4a00a6ba67d7cb005cc7918c4448edb942cefc0978de0e8b2f"

def probability(s,b,k):
    # E[1(score > maximum)] given k without replacement, strict at ties.
    cnt=np.searchsorted(np.sort(b),s,side="left")
    assert k<=len(b)
    return np.array([comb(int(j),k)/comb(len(b),k) for j in cnt])

def fixed(y,tiny,flag,cov):
    hit=flag[tiny]
    assert cov.shape==hit.shape
    return dict(tp=flag[y].sum(),fp=flag[~y].sum(),fpr=flag[~y].mean(),micro=hit.sum(),
        recall=hit.mean(),joint=hit@(cov>0),half=hit@(cov>=.5),half_r=(hit*(cov>=.5)).mean(),
        cover=(hit*cov).mean(),geo=(cov>=.5).mean())

def check(d,base):
    for key in ("micro","fp","joint","half","cover"):
        assert np.isclose(d[key],float(base[key]),rtol=0,atol=1.e-12)

def join(lock,audit,time,views,p):
    assert sha(parent_file(lock,"lock.json").read_bytes())==PIN
    with np.load(parent_file(audit,p+".npz")) as f:
        ids,y,tiny,raw=[f[k] for k in ("ids","positive","tiny","raw")]
    size=len(y)
    ix=np.flatnonzero(tiny)
    log={}
    rows=[]
    for v in views:
        geom=read(v)["source"]
        meta=read(geom)
        config=read(meta["source"])
        assert config["first"]==meta["first"] and config["last"]==meta["last"]
        vh={(r["arm"],r["product"]):r for r in csv.DictReader(parent_file(v,"fixed_by.csv").open())}
        with np.load(parent_file(v,p+".npz")) as a:
            assert np.array_equal(a["tiny"],ix+16)
            sizes=a["sizes"]
            areas={k:a[k][:,1]/a["sizes"] for k in a.files if k.endswith(".VH") and k[:3] in ("lo.","hi.")}
        for key,job,side in (("lo",config["low"],meta["first"]),("hi",config["high"],meta["last"])):
            expired()
            c=read(job)["job"]
            assert read(audit)["cubes"][str(side)]==c
            src=read(c,p+".json")
            assert src["ids"][:16+size]==[*ids[:16],*ids[72:]] and src["refs"][8:]==list(ids[16:72])
            assert src["ids"]==read(geom,p+".json")["ids"]
            cube=np.load(parent_file(c,p+".npy"),mmap_mode="r",allow_pickle=False)
            with np.load(parent_file(job,p+".npz")) as f:
                assert read(job,p+".json")["ids"]==src["ids"]
                with np.load(parent_file(config["fixed"],p+".npz")) as fixed_data:
                    assert np.array_equal(fixed_data["tiny"],ix+16) and np.array_equal(fixed_data["sizes"],sizes)
                for group in BLOCKS:
                    m,j=map(int,group.split("x"))
                    base=f"block{m}.{j}."
                    bank=np.arange(j*m,(j+1)*m)
                    assert np.all(f[base+"sel"]==bank)
                    rest=np.setdiff1d(np.arange(64),bank)
                    z=f[base+"raw"][:16+size]
                    if group=="8x0":
                        np.testing.assert_array_equal(z,np.r_[raw[:16,SIDES.index(side)],raw[72:,SIDES.index(side)]])
                    s=z[16:]
                    arms={"T":(s>z[:16].max()).astype(float),"m14":probability(s,s[~y],14)}
                    if len(rest):
                        values=cube[rest[:,None],bank[None]].min(1)
                        t=select(values,side//14,"g2" if side<=392 else "far32").score
                        if group=="8x0":
                            np.testing.assert_array_equal(t,raw[16:72,SIDES.index(side)])
                        arms["B"]=probability(s,t,16)
                    arm=key+"."+group
                    for typ,cov in (("VH",areas[arm+".VH"]),("median",f[base+"area"][:,1]/sizes)):
                        for cut,flag in arms.items():
                            r=fixed(y,tiny,flag,cov)
                            if typ=="VH":
                                if cut=="T":
                                    check(r,vh[arm,p])
                                if cut=="m14":
                                    for name,k in (("m14","recall"),("m14_cover","cover"),("m14_half","half_r")):
                                        assert abs(r[k]-float(vh[arm,p][name]))<1.e-12
                            rows.append(dict(group=group,side=side,product=p,method=typ,cut=cut,n=size,
                                      neg=(~y).sum(),pos=y.sum(),tiny=tiny.sum(),**r))
                        if typ=="VH" and j==0:
                            mode="group" if side==280 else "direct" if side==392 and m==8 else "tile"
                            for k in ([mode,"hybrid"] if m==64 and side!=280 else [mode]):
                                keytime=f"s{side}.n{m}.{k}"
                                events=time[p,keytime]
                                assert [r["id"] for r in events]==list(ids[72:])
                                assert np.array_equal([int(r["alert"]) for r in events],arms["T"])
                                np.testing.assert_allclose([float(events[i]["cover2048"] or 0) for i in ix],
                                                           arms["T"][ix]*cov,rtol=0,atol=1.e-12)
                                log[keytime]=np.array([[r["forward"],r["reverse"]] for r in events],float)
    np.savez(OUT/(p+".npz"),**log,y=y,tiny=tiny)
    print(p,len(rows),flush=True)
    return rows

def main():
    from collections import defaultdict
    lock,prior,hardware,*views=parents()[:5]
    approved=read(read(lock)["project"])["sources"]
    assert [read(x)["source"] for x in views]==approved
    events=defaultdict(list)
    for v in csv.DictReader(parent_file(hardware,"all.csv").open()):
        events[v["product"],v["arm"]].append(v)
    rows=[r for p in P for r in join(lock,prior,events,views,p)]
    assert len(rows)==6*4*2*(3*10+2)
    table("arms.csv",rows)
    save("summary.json",dict(lock=lock,allocation=PIN,hardware=hardware,views=views,products=P,
          arms=len(rows),blocks=BLOCKS,sides=SIDES,ids={p:index(p) for p in P},thresholds="T max, B16 max, m14 diagnostic"))
if __name__=="__main__":
    main()
