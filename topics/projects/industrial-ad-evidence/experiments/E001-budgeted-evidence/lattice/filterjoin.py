"""DINO59c. Clean/filtered contrasts with fixed grid, layout donors, and readout."""
import numpy as np
from accelerated.tail import bootstrap
from common import expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from lattice.filterscore import FIELDS
from lattice.crosscheck import regression
from nativerange.events import RULES,RAWS
from productmix.upper import load_csv
from scorecard import parents,read,table


def panel(job,rows):
    cfg=read(job)
    arms=cfg["options"]+(["anchor"] if cfg["name"]=="native" else [])
    assert list(FIELDS)==cfg["fields"] and list(RULES)==cfg["rules"]
    pieces={k:[] for k in arms}
    for p in P:
        assert read(job,p+".json")["ids"]==[r["id"] for r in rows if r["product"]==p]
        with np.load(parent_file(job,p+".npz")) as f:
            for k in arms:
                pieces[k].append(f[k+".items"])
    return {k:np.concatenate(v,axis=2) for k,v in pieces.items()},load_csv(cfg["job"],"selection")


def summarize(name,layer,rule,mode,x,weights,flags):
    mu=x.mean(0)
    group=dict(route=name,layer=layer,rule=rule,mode=mode)
    row=dict(**group,**dict(zip(FIELDS,mu.sum(0),strict=True)))
    r=x.sum(1)
    by=[dict(**group,product=p,**dict(zip(FIELDS,mu[mask].sum(0),strict=True)))
        for p,mask in zip(P,flags,strict=True)]
    row.update(positive=sum(v["half"]>1.e-9 for v in by),negative=sum(v["half"]< -1.e-9 for v in by),
               half_min=r[:,3].min(),half_max=r[:,3].max())
    if weights is not None:
        use=("half","micro","fp","m14","pure","tp","cover","m14_half","macro_half")
        draws=weights@mu[:,[FIELDS.index(k) for k in use]]
        for key,(lo,hi) in zip(use,np.percentile(draws,[2.5,97.5],axis=0).T,strict=True):
            row.update({key+"_lo":lo,key+"_hi":hi})
        for a in row.copy():
            if a in FIELDS and a not in RAWS+("wins",):
                row.pop(a)
        for v in by:
            for a in v.copy():
                if a in FIELDS and a not in RAWS+("wins",):
                    v.pop(a)
    return row,by


def main():
    jobs=parents()[:3]
    rows=[r for p in P for r in groups(p)[0][16:]]
    flags=np.array([[v["product"]==p for v in rows] for p in P])
    u=bootstrap(rows).astype(float)
    arms={};selection=[]
    for job in jobs:
        name=read(job)["name"]
        arms[name],sel=panel(job,rows)
        selection.extend(dict(route=name,**v) for v in sel)
    assert list(arms)==["native","mean","phase"]
    assert [{a:t for a,t in v.items() if a!="route"} for v in selection[6:12]]==[{a:t for a,t in v.items() if a!="route"} for v in selection[12:]]
    checks=regression(jobs,arms)
    anchor=arms["native"].pop("anchor")
    records=[];diff=[];by=[]
    for j,rule in enumerate(RULES):
        row,panelrows=summarize("anchor","all",rule,"raw",anchor[:,j],None,flags)
        records.append(row);by+=panelrows
        for layer,idx in (("all",slice(0,1)),("joint",slice(1,None))):
            for name,z in arms.items():
                expired()
                sub={k:v[idx,j] for k,v in z.items()}
                for k,val in sub.items():
                    row,parts=summarize(name,layer,rule,k,val,None,flags)
                    records.append(row);by+=parts
                    np.testing.assert_allclose(row["common_half"]+row["left_half"]-row["right_half"],
                        (sub["raw"]-val)[:,:,3].sum(1).mean(),rtol=0,atol=1.e-9)
                differences={
                    "resample":sub["both"]-sub["raw"],
                    "raw-anchor":sub["raw"]-anchor[:,j],
                    "both-anchor":sub["both"]-anchor[:,j],
                }
                if layer=="joint":
                    for k,v in z.items():
                        differences[k+"-thin"]=v[1:,j]-v[:1,j]
                    differences["thinXresample"]=differences["both-thin"]-differences["raw-thin"]
                if name!="native":
                    q,s,f,b=(sub[k] for k in ("support_fixed","query_fixed","fixed","both"))
                    differences.update(rgb=f-sub["raw"],select_query=q-f,select_support=s-f,
                        select_both=b-f,interaction=b-q-s+f)
                    for k in ("raw","both"):
                        differences[k+"-native"]=sub[k]-arms["native"][k][idx,j]
                if name=="phase":
                    alt=arms["mean"]
                    for k in sub:
                        differences[k+"-mean"]=sub[k]-alt[k][idx,j]
                    differences["phaseXresample"]=differences["resample"]-(alt["both"]-alt["raw"])[idx,j]
                    differences["phaseXlayout"]=differences["select_both"]-(alt["both"]-alt["fixed"])[idx,j]
                for key,v in differences.items():
                    row,parts=summarize(name,layer,rule,key,v,u,flags)
                    diff.append(row);by+=parts
    table("resample.csv",records)
    table("effects.csv",diff)
    table("filter_by.csv",by)
    table("layouts.csv",selection)
    save("summary.json",dict(jobs=jobs,rules=RULES,bootstrap=4096,checks=checks,
      note="RGB is 672 upsample minus direct. select_query/support change donor alone with pixels held fixed. Joint is simultaneous final deletion."))


if __name__=="__main__":
    main()
