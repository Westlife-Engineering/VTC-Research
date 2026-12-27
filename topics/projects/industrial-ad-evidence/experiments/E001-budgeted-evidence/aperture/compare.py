"""D80c. Paired stability, joint success as well as joint failure."""
import numpy as np
from common import expired,parent_file,save
from aperture.input import WINDOWS
from aperture.score import OUTCOMES,GROUPS,WHICH
from reexpand.split_cross import draw,BOOT
from scorecard import parents,read,table,metric,dump_metrics
from shiftphase.design import MODES,sources

CORE=("half","pure","micro","tp","fp","hit","flip","pure_flip","common","neither","pure_common","pixel_overlap","m14_half")
PAIR=(("overlap","native"),("overlap","padded"),("overlap","blur"),("padded","native"),("blur","native"),
      ("gap","native"),("horizontal","vertical"),("horizontal","native"),("vertical","native"))
PLANS=[(a,g,b,g) for g in GROUPS for a,b in PAIR]
PLANS+=[(a,"h7",a,"h14") for a in WINDOWS]
PLANS+=[(a,"h7",a,"v7") for a in WINDOWS]


def compute(job,p,dev):
    assert read(job,p+".json")==dict(ids=[x["id"] for x in dev])
    tiny=np.array([v["tiny"] for v in dev])
    out={}
    with np.load(parent_file(job,p+".npz")) as f:
        assert set(f.files)==set(WINDOWS)
        for a in WINDOWS:
            data=f[a]
            assert data.shape==(len(WHICH),len(dev),len(OUTCOMES))
            assert np.isfinite(data).all()
            for group,idx in GROUPS.items():
                values=data[[WHICH.index(j) for j in idx]].mean(0)
                z=dict(zip(OUTCOMES,values.T,strict=True))
                np.testing.assert_array_equal(z["half"],z["common"]+z["up"])
                np.testing.assert_array_equal(z["flip"],z["up"]+z["down"])
                np.testing.assert_array_equal(z["common"]+z["flip"]+z["neither"],tiny)
                np.testing.assert_array_equal(z["half"]-z["up"]+z["down"],out.get((a,"base"),z)["half"])
                for k in ("m14","m14_half"):
                    z[k]=100*z[k]/(6*tiny.sum())
                z["pixel_overlap"]/=213
                out[a,group]=z
    return out


def measures(by,arm,group):
    return np.stack([np.concatenate([block[arm,group][k] for block in by]) for k in CORE],1)


def boot(mode,by,draws):
    n=np.cumsum([0]+[len(b["native","base"]["half"]) for b in by])
    assert n[-1]==506 and draws.shape==(BOOT,506)
    work={k:measures(by,*k) for k in by[0]}
    out=[];did=[]
    def summarize(d):
        per=np.add.reduceat(d,n[:-1],axis=0)
        result=d.sum(0)
        lo,hi=np.quantile(draws@d,[.025,.975],axis=0)
        row={}
        for j,k in enumerate(CORE):
            row[k]=result[j]
            row[k+"_lo"]=lo[j]
            row[k+"_hi"]=hi[j]
            row[k+"_positive"]=int((per[:,j]>1.e-9).sum())
            row[k+"_worst"]=result[j]-per[:,j].max()
        return row
    for a,g,b,h in PLANS:
        d=work[a,g]-work[b,h]
        out.append(dict(mode=mode,arm=a,view=g,ref=b,other=h,**summarize(d)))
    for a,b in PAIR:
        for c in ("h14","v7"):
            d=work[a,"h7"]-work[b,"h7"]-work[a,c]+work[b,c]
            did.append(dict(mode=mode,arm=a,ref=b,view="h7",other=c,**summarize(d)))
    return out,did


def main():
    jobs=parents()[:3]
    assert [read(j)["mode"] for j in jobs]==list(MODES)
    assert len({read(j)["source"] for j in jobs})==1
    groups=sources(read(jobs[0])["source"])
    rng=np.random.default_rng(8003)
    draws=np.concatenate([draw(rng,rows[16:]) for rows,_ in groups.values()],axis=1)
    products=[];macro=[];changes=[];interactions=[]
    for mode,job in zip(MODES,jobs,strict=True):
        cfg=read(job)
        assert cfg["labels"]==list(OUTCOMES) and cfg["which"]==list(WHICH)
        by=[]
        for p,(rows,refs) in groups.items():
            expired()
            u=compute(job,p,rows[16:])
            for (arm,view),v in u.items():
                row={k:x.sum() for k,x in v.items()}
                row["pixel_overlap"]*=213/sum(x["tiny"] for x in rows[16:])
                row["m14"]*=6
                row["m14_half"]*=6
                products.append(dict(mode=mode,arm=arm,view=view,product=p,**row))
            by.append(u)
        for k in by[0]:
            sums={field:sum(b[k][field].sum() for b in by) for field in OUTCOMES}
            macro.append(dict(mode=mode,arm=k[0],view=k[1],**sums))
        delta,did=boot(mode,by,draws)
        changes+=delta
        interactions+=did
    table("profiles.csv",macro)
    table("by.csv",products)
    table("paired.csv",changes)
    table("primary.csv",[r for r in changes if r["view"]=="h7" and r["other"]=="h7"])
    table("interaction.csv",interactions)
    dump_metrics([metric("DINO80c","six-dev",r["mode"]+"."+r["arm"],"h7_common_half",r["common"],
                  "items","profiles.csv") for r in macro if r["view"]=="h7"])
    save("summary.json",dict(jobs=jobs,seed=8003,draws=BOOT,totals=len(macro),paired=len(changes),interactions=len(interactions),
        design="213 tiny, 231 normal, 275 positive. Average signed perturbations per unit. "
               "Fixed original support. m14 and m14_half macro percentage points. Pixel overlap fraction among tiny. "
               "Each comparison subtracts the second profile. Interactions are horizontal 7 difference minus other."))


if __name__=="__main__":
    main()
