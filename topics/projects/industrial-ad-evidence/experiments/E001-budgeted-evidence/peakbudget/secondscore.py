"""D66b. No site changes. Compare score aggregations, replay D43b, and pair workpieces."""
import numpy as np
import pandas as pd
from common import OUT,parent_file,save,expired
from contrast.score import P
from evidence.verify import groups
from learnallocation.audit import prob
from scale.score import alerts
from scorecard import parents,read,table


def main():
    model,*jobs=parents()
    cfg=read(model)
    names=cfg["names"]
    controls=jobs[:8]
    base=names.index("original")
    target=names.index("conditional")
    rows0=[];profile=[];products=[];origin=[]
    for p in P:
        rows,h,g,_=groups(p)
        dev=rows[16:]
        start=len(rows)
        end=start+len(h)
        tiny=np.array([bool(r["tiny"]) for r in dev])
        normal=np.array([not r["label"] for r in dev])
        kind=np.where(tiny,"tiny",np.where(normal,"normal","large"))
        origin.extend([(p,k) for k in kind])
        values={}
        for fold,job in enumerate(controls):
            expired()
            assert read(job,p+".json")["ids"]==[r["id"] for r in rows+h]
            with np.load(parent_file(model,f"{p}-{fold}.npz")) as a,np.load(parent_file(job,p+".npz")) as old:
                for name,k in cfg["routes"].items():
                    scores=a[name+".scores"]
                    np.testing.assert_array_equal(scores[:,base],old[k+".s"])
                    pos=old[k+".q"][:,1]
                    assert pos.shape[0]==len(dev) and not pos[~tiny,:3].any()
                    z=a[name+".z"]
                    w=a[name+".weights"]
                    residual=z[:,3:]-z[:,:3].clip(-3.,3.)@w
                    np.testing.assert_allclose(scores[:,target],z[:,0]+residual.mean(1),atol=1.e-12,rtol=0)
                    for category,ix in (("train",np.arange(16)),("dev_normal",np.flatnonzero(normal)+16),
                                        ("tiny",np.flatnonzero(tiny)+16),("candidate",np.arange(end,end+56))):
                        for j,channel in enumerate(("second","hood2")):
                            baseline=np.mean(z[ix,3+j]**2)
                            mse=np.mean(residual[ix,j]**2)
                            profile.append(dict(product=p,fold=fold,route=name,category=category,
                                                output=channel,mse=mse,base=baseline,ratio=mse/baseline,n=len(ix),
                                                above=np.mean(abs(z[ix,0])>3)))
                    s=scores[16:start]
                    gap=scores[g["ix"]]-scores[start:end]
                    r=np.stack([prob(x,donor,2) for x,donor in zip(s.T,scores[end:].T)],axis=1)
                    rc=np.stack([prob(x,donor,1) for x,donor in zip(s.T,scores[end:].T)],axis=1)
                    t=s>scores[:16].max(0)
                    fields=dict(micro=r*tiny[:,None],fp=r*normal[:,None],tp=r*(~normal[:,None]),
                                half=r*pos[:,1,None],hit=r*pos[:,0,None],cover=r*pos[:,2,None],
                                rc=rc*pos[:,1,None],rcfp=rc*normal[:,None],
                                temporary=t*pos[:,1,None],tfp=t*normal[:,None])
                    for col,v in fields.items():
                        values.setdefault((name,col),np.zeros_like(r))[:]+=v/8
                    for j,arm in enumerate(names):
                        m14=alerts(s[tiny,j,None]>s[normal,j],14)
                        item=fields["half"][:,j]-fields["half"][:,base]
                        rows0.append(dict(product=p,fold=fold,route=name,arm=arm,tiny=tiny.sum(),normal=normal.sum(),
                                          m14=m14.mean(),m14half=(m14*pos[tiny,1]).mean(),
                                          vis=sum(gap[:,j]>0),tie=sum(gap[:,j]==0),visible=len(h),
                                          **{col:v[:,j].sum() for col,v in fields.items()},
                                          up=item.clip(0).sum(),down=(-item).clip(0).sum()))
        products.append(values)
    df=pd.DataFrame(rows0)
    df.to_csv(OUT/"second-by.csv",index=False)
    d=df.drop(columns="product").groupby(["route","arm","fold"]).sum()
    d[["m14","m14half"]]/=6
    assert (d["visible"]==172).all() and (d.tiny==213).all() and (d.normal==231).all()
    ref=pd.read_csv(parent_file(jobs[8],"fixed-folds.csv")).set_index(["arm","fold"])
    checks=0
    for name,k in cfg["routes"].items():
        for fold in range(8):
            q=d.loc[(name,"original",fold)]
            raw=ref.loc[(k,fold)]
            for u,v in (("m14","m14"),("m14half","m14_half"),("half","R30_half2048"),("micro","R30_micro"),
                        ("fp","R30_fp"),("rc","R30c_half2048"),("temporary","T_half2048"),("vis","win")):
                np.testing.assert_allclose(q[u],raw[v],rtol=0,atol=1.e-9)
                checks+=1
    d.groupby(level=["route","arm"]).mean().reset_index().to_csv(OUT/"pairing.csv",index=False)
    diag=pd.DataFrame(profile)
    diag.to_csv(OUT/"normal-fit-full.csv",index=False)
    diag.groupby(["route","category","output"]).mean(numeric_only=True).drop(columns="fold").reset_index().to_csv(OUT/"normal-fit.csv",index=False)
    boot=np.zeros((4096,len(origin)))
    rng=np.random.default_rng(6601)
    for group in sorted(set(origin)):
        ix=[i for i,key in enumerate(origin) if key==group]
        boot[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=len(boot))
    paired=[]
    for name in cfg["routes"]:
        for j,arm in enumerate(names):
            if j==target:
                continue
            row=dict(route=name,other=arm)
            for key in ("half","micro","fp","temporary"):
                data=np.concatenate([v[name,key] for v in products])
                delta=data[:,target]-data[:,j]
                row[key]=delta.sum()
                row[key+"_lo"],row[key+"_hi"]=np.quantile(boot@delta,[.025,.975])
                if key=="half":
                    row["products_up"]=sum((v[name,key][:,target]-v[name,key][:,j]).sum()>1.e-9 for v in products)
                    row["folds_up"]=sum(d.loc[(name,"conditional",f),"half"]>d.loc[(name,arm,f),"half"]+1.e-9 for f in range(8))
            paired.append(row)
    table("pairing-diff.csv",paired)
    save("summary.json",dict(inputs=parents(),checks=checks,items=len(origin),seed=6601,arms=names))


if __name__=="__main__":
    main()
