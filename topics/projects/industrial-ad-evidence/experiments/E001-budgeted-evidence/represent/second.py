"""DINO63f. Alarm with the query's own bank. Reuse that query for localization."""
import numpy as np
from accelerated.tail import bootstrap
from common import OUT,expired,save,parent_file
from contrast.score import P
from evidence.verify import groups
from reexpand.robust import chances
from represent.asymmetric import BASE,ANGLED,choices
from represent.geometry import route
from represent.score import FIELDS,RULES
from scorecard import parents,read,table

CONTROL={"m196":route(196,"mean"),"p196":route(196),"m392":route(392,"mean")}
COLUMNS=("half","original","gain","loss","pure","alert","extra","fp","micro")
STATS=("half","fp","micro","pure")


def load(job,old,p,rows):
    assert read(job,p+".json")==read(old,p+".json")
    assert read(job,p+".json")["ids"][16:16+len(rows)]==[r["id"] for r in rows]
    index={k:i for i,k in enumerate(FIELDS)}
    y=np.array([r["label"] for r in rows],bool)
    tiny=np.array([r["tiny"] for r in rows],bool)
    result={};base={}
    with np.load(parent_file(job,p+".npz")) as f:
        for q,keys in choices().items():
            for ri,rule in enumerate(RULES):
                own=f[q+".self.events"][ri]
                alarm=own[:,index["fp"]]+own[:,index["tp"]]
                initial=own[:,index["pure"]]
                np.testing.assert_allclose(alarm*initial,own[:,index["half"]],atol=1.e-12,rtol=0)
                for key in keys:
                    bank="self" if q==key else key
                    loc=f[f"{q}.{bank}.events"][ri]
                    good=loc[:,index["pure"]]
                    original=alarm*initial
                    final=alarm*good
                    paid=alarm if q!=key else np.zeros_like(alarm)
                    result[q,bank,rule]=np.column_stack((final,original,alarm*good*(1-initial),original*(1-good),good,
                                  alarm,paid,alarm*(~y),alarm*tiny))
    for b in ("self",)+BASE+("a98",):
        for rule in RULES:
            result["p98",b,rule]=np.mean([result[q,b,rule] for q in ANGLED],0)
    with np.load(parent_file(old,p+".npz")) as f:
        for name,r in CONTROL.items():
            s=f[r.name+".s"]
            point=f[r.name+".q"][:,1,1]
            score=s[16:16+len(rows)]
            for rule in RULES:
                alarm=(score>s[:16].max()).astype(float) if rule=="T16" else chances(score,s[-56:],30,2 if rule=="R30" else 1)
                base[name,rule]=np.column_stack((alarm*point,alarm*(~y),alarm*tiny,point))
                if name=="m392":
                    np.testing.assert_allclose(base[name,rule],result[name,"self",rule][:,[COLUMNS.index(v) for v in STATS]],atol=1.e-12,rtol=0)
    return result,base


def main():
    job,old=parents()[:2]
    assert read(read(job)["job"])["source"]==read(old)["job"] and read(old)["fold"]==0
    rows=[];batches=[];anchors=[]
    for p in P:
        expired()
        batch=groups(p)[0][16:]
        block,controls=load(job,old,p,batch)
        batches.append(block);anchors.append(controls)
        rows.extend(batch)
    u=bootstrap(rows).astype(float)
    flags=np.array([[r["product"]==p for r in rows] for p in P])
    panel={k:np.concatenate([z[k] for z in batches]) for k in batches[0]}
    fixed={k:np.concatenate([z[k] for z in anchors]) for k in anchors[0]}
    np.savez_compressed(OUT/"second.npz",**{".".join(k):a for k,a in panel.items()})
    summary=[];comparison=[];by=[]
    for (q,b,rule),a in panel.items():
        default=panel[q,"self",rule]
        ix=[COLUMNS.index(v) for v in STATS]
        tag=dict(query=q,bank=b,rule=rule)
        row=dict(**tag,**dict(zip(COLUMNS,a.sum(0),strict=True)))
        lift=a[:,0]-a[:,1]
        np.testing.assert_allclose(a[:,2]-a[:,3],lift,atol=1.e-12,rtol=0)
        np.testing.assert_array_equal(a[:,[1,5,7,8]],default[:,[1,5,7,8]])
        lo,hi=np.percentile(u@lift,[2.5,97.5])
        row.update(delta=lift.sum(),lo=lo,hi=hi,lookups=506+row["extra"],products=(flags@lift>1.e-9).sum(),
                   worst5=lift.sum()-(flags@lift).max())
        summary.append(row)
        for p,keep in zip(P,flags,strict=True):
            by.append(dict(product=p,**tag,**dict(zip(COLUMNS,a[keep].sum(0),strict=True))))
        for name in CONTROL:
            target=fixed[name,rule]
            gap=a[:,ix]-target
            bounds=np.percentile(u@gap,[2.5,97.5],axis=0)
            pair=dict(**tag,baseline=name)
            for j,k in enumerate(STATS):
                pair[k]=gap[:,j].sum()
                pair[k+"_baseline"]=target[:,j].sum()
                pair[k+"_lo"],pair[k+"_hi"]=bounds[:,j]
            comparison.append(pair)
    table("second.csv",summary)
    table("vsfixed.csv",comparison)
    table("second_products.csv",by)
    save("summary.json",dict(job=job,old=old,cols=COLUMNS,controls={k:r.name for k,r in CONTROL.items()},
       note="Extra bank only on alarms. Same query representation. Conditional expected calls on observed 506, no measured time."))


if __name__=="__main__":
    main()
