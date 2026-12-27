"""D72c3. Numerical changes vs independent same-width controls, in item units."""
import sys
import numpy as np
from common import expired,save,OUT,parent_file
from contrast.score import P
from evidence.verify import groups
from keynumeric.archive import readout,decomp,QS,PHASES,FIELDS
from mapfusion.subpixel import SUB
from productmix.upper import load_csv
from reexpand.dense import head,centers
from reexpand.robust import quality_at
from reexpand.split_cross import draw
from reservoir.guard import targets
from reviewpath.cpu import Review
from scorecard import parents,read,table

METHODS=("next","exact","physical","order","wide")
COMPS=(("exact","next"),("physical","exact"),("physical","next"),("order","physical"),("order","exact"))
OBS=("peak","center","loc","score","threshold","added","lost","alarm_up","alarm_dn","abs_score","max_score")


def product(p,jobs,old,rng,engine,probe):
    rows,h,_,_=groups(p)
    dev=rows[16:]
    n=len(dev)
    sl=slice(16,16+n)
    truth=targets(dev)
    cache={}
    pos=np.array([r["label"] for r in dev],bool)
    tiny=np.array([r["tiny"] for r in dev],bool)
    ids=[r["id"] for r in rows+h]
    assert ids==read(old,p+".json")["ids"]
    effects=np.zeros((len(jobs),2,n,len(METHODS),len(FIELDS)))
    changes=[];out={}
    with np.load(parent_file(old,p+".npz")) as prev:
        for i,job in enumerate(jobs):
            expired()
            cfg=read(job)
            source=cfg["job"]
            assert cfg["fold"]==i and not cfg["probe"] and cfg["check_count"]==96
            assert read(job,p+".json")==read(source,p+".json") and read(source,p+".json")["ids"]==ids
            reg=head(read(source)["fit"],p)
            with np.load(parent_file(job,p+".npz")) as z,np.load(parent_file(source,p+".npz")) as b:
                np.testing.assert_array_equal(z["support"],b["q98.physical.early.support"])
                for qi,q in enumerate(QS):
                    for sign,phase in zip((1,-1),PHASES):
                        raw={};points={};peaks={}
                        for m,method in enumerate(METHODS):
                            name=f"q{q}.{method}.{phase}."
                            new=method in ("exact","order")
                            ref=z if new else b
                            s,ix,pt,near,t=[ref[name+v] for v in ("s","ix","point","near","third")]
                            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
                            check=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,reg)
                            np.testing.assert_array_equal(pt,check)
                            key=f"f{i}."+name
                            cover=quality_at(truth,pt[sl],56*SUB,tiny,engine,cache)[0]
                            if not new:
                                np.testing.assert_array_equal(cover,prev[key+"q"])
                                np.testing.assert_array_equal(s,prev[key+"s"])
                            else:
                                out[key+"q"]=cover
                                out[key+"s"]=s
                            effects[i,qi,:,m]+=sign*readout(s,cover,pos,tiny)
                            raw[method]=(s,cover)
                            peaks[method]=ix[sl]
                            points[method]=pt[sl]
                        for a,c in COMPS:
                            delta=decomp(raw[a],raw[c],n)
                            e=np.abs(raw[a][0][sl]-raw[c][0][sl])
                            peak=(peaks[a]!=peaks[c]).any(1)
                            pt=(points[a]!=points[c]).any(1)
                            changes.append(dict(product=p,q=q,phase=phase,arm=a,ref=c,fold=i,n=n,
                                **dict(zip(OBS,(peak.sum(),pt.sum(),*delta.sum(0),e.sum(),e.max()),strict=True))))
    np.savez_compressed(OUT/(p+".npz"),**out,timing=effects)
    print(p,len(changes),flush=True)
    return effects,changes,draw(rng,dev)


def report(a):
    d={k:a[:,:,:,j] for j,k in enumerate(METHODS)}
    diff={k+"_minus_"+v:d[k]-d[v] for k,v in COMPS}
    content={"content_"+k:d["wide"]-v for k,v in d.items() if k!="wide"}
    return dict(**d,**diff,**content)


def main():
    old,archive=parents()[:2]
    probe="probe" in sys.argv
    jobs=parents()[2:3 if probe else 10]
    assert len(jobs)==(1 if probe else 8)
    assert [read(k)["job"] for k in jobs]==read(old)["jobs"][:len(jobs)]
    engine=Review()
    rng=np.random.default_rng(7202)
    parts=[product(p,jobs,old,rng,engine,probe) for p in P]
    vals=np.concatenate([v[0] for v in parts],axis=2)
    changes=sum([v[1] for v in parts],[])
    u=np.concatenate([v[2] for v in parts],axis=1)
    assert u.shape==(4096,506)
    remap=dict(next="controlled",physical="repeat",wide="total",physical_minus_next="numeric",
               content_next="by_content",content_physical="matched_content")
    expected={(v["q"],v["comparison"],v["metric"]):v for v in load_csv(archive,"contrasts")}
    results=[];flips=[]
    for name,a in report(vals).items():
        for qi,q in enumerate((*QS,"difference")):
            d=a[:,qi] if qi<2 else a[:,1]-a[:,0]
            g=d.mean(0)
            by=d.sum(1)
            ci=np.quantile(u@g,[.025,.975],axis=0)
            for j,key in enumerate(FIELDS):
                delta=g[:,j].sum()
                lo,hi=ci[:,j]
                if name in remap and not probe:
                    ref=expected[str(q),remap[name],key]
                    np.testing.assert_allclose((delta,lo,hi),[float(ref[k]) for k in ("delta","lo","hi")],rtol=0,atol=1.e-9)
                results.append(dict(q=q,effect=name,metric=key,delta=delta,lo=lo,hi=hi,fold_min=by[:,j].min(),
                    fold_max=by[:,j].max(),positive_folds=(by[:,j]>1.e-9).sum(),
                    nonzero=(abs(g[:,j])>1.e-9).sum(),largest=abs(g[:,j]).max()))
    for q in QS:
        for a,b in COMPS:
            signed={}
            for phase in PHASES:
                keep=[t for t in changes if t["arm"]==a and t["ref"]==b and t["phase"]==phase and t["q"]==q]
                assert sum(v["n"] for v in keep)==len(jobs)*506
                row={k:sum(v[k] for v in keep)/len(jobs) for k in OBS}
                row["max_score"]=max(v["max_score"] for v in keep)
                row["abs_score"]/=506
                flips.append(dict(q=q,arm=a,ref=b,phase=phase,**row))
                signed[phase]=row["loc"]+row["score"]+row["threshold"]
            r,=[v for v in results if v["effect"]==a+"_minus_"+b and v["metric"]=="half" and v["q"]==q]
            np.testing.assert_allclose(r["delta"],signed["early"]-signed["late"],rtol=0,atol=1.e-9)
    for name,rows in dict(numeric_results=results,numeric_flips=flips,numeric_details=changes).items():
        table(name+".csv",rows)
    save("summary.json",dict(source=old,archive=archive,jobs=jobs,engine=engine.meta,probe=probe,
         arms=METHODS,items=506,folds=len(jobs),draws=4096,seed=7202,metrics=FIELDS,
         note="Averaged per bank. Exact = compensated differential, not FP64. Early minus late. Content = wide minus respective mean method."))


if __name__=="__main__":
    main()
