"""DINO69a. Workpiece-level effects averaged over the same eight support banks."""
import numpy as np
from accelerated.tail import bootstrap
from common import OUT,expired,save,parent_file
from contrast.score import P
from evidence.verify import groups
from lateexit.collect import OPTIONS,FIXED,FEATURES,CORE,RULES
from productmix.upper import load_csv
from scorecard import parents,read,table


def tag(i,ri):
    (first,last),scale,width,policy,fit=OPTIONS[i]
    return dict(first=first,last=last,scale=scale,r=width,policy=policy,cut=fit,rule=RULES[ri])


def gap(control,z):
    m={key:z[:,i] for i,key in enumerate(FEATURES)}
    d={k:m[k]-control[:,i] for i,k in enumerate(CORE)}
    d.update(calls=m["calls"],normal=m["normal"],tiny=m["tiny"],location=m["half"]-m["deep_half"],
          vs_shuffle=m["half"]-m["shuffled"],vs_balanced=m["half"]-m["balanced"],
          fp_vs_shuffle=m["fp"]-m["shuf_fp"],fp_vs_balanced=m["fp"]-m["bal_fp"])
    return d


def main():
    job=parents()[0]
    cfg=read(job)
    assert list(FEATURES)==cfg["fields"] and list(FIXED)==cfg["fixed"]
    rows=[];by=[];vals=[];product_rows=[];folds=[]
    sums=np.zeros((8,len(OPTIONS),len(RULES),len(FEATURES)))
    base=np.zeros((8,len(FIXED),len(RULES),len(CORE)))
    for p in P:
        expired()
        dev=groups(p)[0][16:]
        assert read(job,p+".json")["ids"]==[v["id"] for v in dev]
        rows+=dev
        with np.load(parent_file(job,p+".npz")) as f:
            z=f["panel"];ctl=f["controls"]
        by.append(ctl.mean(0));vals.append(z.mean(0))
        base+=ctl.sum(3)
        sums+=z.sum(3)
        for i,a in enumerate(z.mean(0)):
            for ri,value in enumerate(a):
                row=tag(i,ri)
                if row["rule"]=="R30" and row["scale"]=="max":
                    product_rows.append(dict(product=p,**row,**dict(zip(FEATURES,value.sum(0),strict=True))))
        print(p,len(dev),flush=True)
    u=bootstrap(rows).astype(float)
    labels=np.array([[r["product"]==p for r in rows] for p in P])
    controls=np.concatenate(by,axis=2)
    panel=np.concatenate(vals,axis=2)
    np.testing.assert_allclose(sums.mean(0),panel.sum(2),atol=1.e-8,rtol=0)
    np.testing.assert_allclose(base.mean(0),controls.sum(2),atol=1.e-8,rtol=0)
    golden={row["arm"]:row for src in (cfg["cross"],cfg["same"]) for row in load_csv(src,"all")}
    original=[{v["arm"]:v for v in load_csv(j,"macro")} for j in cfg["jobs"]]
    baselines=[]
    for i,k in enumerate(FIXED):
        for ri,r in enumerate(RULES):
            obs=controls[i,ri].sum(0)
            for a,value in zip(("half2048","micro","fp","tp"),obs,strict=True):
                field=r+"_"+a
                if field in golden[k]:
                    np.testing.assert_allclose(value,float(golden[k][field]),atol=1.e-8,rtol=0)
                else:
                    np.testing.assert_allclose(value,np.mean([float(row[k][field]) for row in original]),atol=1.e-8,rtol=0)
            baselines.append(dict(arm=k,rule=r,**dict(zip(CORE,obs,strict=True))))
    summary=[];paired=[]
    for i,opt in enumerate(OPTIONS):
        expired()
        (first,last),scale,width,policy,fit=opt
        for ri,rule in enumerate(RULES):
            key=tag(i,ri)
            control=controls[FIXED.index(last),ri]
            raw=panel[i,ri]
            current=dict(zip(FEATURES,raw.sum(0),strict=True))
            xc=controls[FIXED.index(first),ri].sum(0)
            yc=control.sum(0)
            dd=gap(control,raw)
            delta=dd["half"]
            np.testing.assert_allclose(current["half_win"]-current["half_loss"],delta.sum(),atol=1.e-8)
            assert np.isclose(current["high"]+current["low"]+current["calls"],506.)
            assert np.isclose(current["loc_gain"]-current["loc_loss"],dd["location"].sum())
            if policy=="neg":
                assert current["high"]==0 and current["loc_loss"]==current["loc_gain"]==0
            if fit=="original":
                np.testing.assert_allclose([current["full_same_cut"],current["fp_same_cut"]],[yc[0],yc[2]],atol=1.e-8)
            per=sums[:,i,ri,0]-base[:,FIXED.index(last),ri,0]
            diff={f"vs_{k}":current["half"]-controls[FIXED.index(k),ri,:,0].sum() for k in FIXED}
            summary.append(dict(**key,**current,**diff,vs_early=current["half"]-xc[0],vs_full=delta.sum(),
                   fp_vs_full=current["fp"]-yc[2],micro_vs_full=current["micro"]-yc[1],
                   recut=current["full_same_cut"]-yc[0],bound=current["deep_half"]-current["full_same_cut"],
                   location=dd["location"].sum(),vs_shuffle=dd["vs_shuffle"].sum(),vs_balanced=dd["vs_balanced"].sum(),
                   baseline_half=yc[0],baseline_fp=yc[2],early_half=xc[0],early_fp=xc[2],min_fold=per.min(),max_fold=per.max(),
                   positive_folds=(per>1.e-9).sum(),others=per[1:].mean(),positive_products=(labels@delta>1.e-9).sum(),
                   worst5=delta.sum()-(labels@delta).max(),calls1=.99*current["normal"]/231+.01*current["positive"]/275))
            if rule=="R30":
                for f in range(8):
                    folds.append(dict(**key,fold=f,**dict(zip(FEATURES,sums[f,i,ri],strict=True)),vs_full=per[f]))
                extra={f"vs_{k}":raw[:,0]-controls[FIXED.index(k),ri,:,0] for k in dict.fromkeys((first,"b11","add.11.12"))}
                dd.update(extra)
                bounds=np.percentile(u@np.column_stack(list(dd.values())),[2.5,97.5],axis=0)
                record=dict(**key)
                for j,(name,v) in enumerate(dd.items()):
                    record.update({name:v.sum(),name+"_lo":bounds[0,j],name+"_hi":bounds[1,j]})
                paired.append(record)
    for name,records in dict(fixed=baselines,summary=summary,products=product_rows,paired=paired,folds=folds).items():
        table(name+".csv",records)
    save("summary.json",dict(job=job,items=len(rows),seed=704,bootstrap=4096,
       note="Paired after averaging support and donors. Folds share 506 development items. 1 percent prior reweights observed positive and normal calls."))


if __name__=="__main__":
    main()
