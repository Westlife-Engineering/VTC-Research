"""DINO40b1. Visibility decomposition. The hidden member is never a clean control."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from ensemblebank.field import aggregate
from evidence.policy import standard
from evidence.verify import mask_pixels,mask_cells
from frontier.quality import median
from mapfusion.area import covered
from mapfusion.subpixel import SUB
from peakspace.peaks import select
from reservoir.screen import panel
from scale.score import alerts
from scorecard import parents,read,table
from smalltower.pairs import summarize

def summary(data):
    # Counts within products summed, rates product-balanced before averaging repeated splits.
    out=[]
    for arm in dict.fromkeys(r["arm"] for r in data):
        q=[r for r in data if r["arm"]==arm and r["draw"]]
        assert len(q)==32
        for k in q[0]:
            if k in ("arm","draw","product"):continue
            a=np.array([r[k] for r in q])
            out.append(dict(arm=arm,metric=k,mean=a.mean(),lo=np.quantile(a,.05),hi=np.quantile(a,.95),
                           above=(a>1e-12).sum(),below=(a<-1e-12).sum()))
    return out

def worker(pair):
    job,p=pair
    cfg=read(job)
    old=cfg["parent"]
    rows,h,g,meta,cube=panel(cfg["sources"][-1],p)
    assert meta["side"]==784
    order=np.load(parent_file(job,p+".784.npy"))
    n=56
    pos,neg=g["pos"],g["neg"]
    tiny=pos[g["tiny"][pos]]
    visible,other=g["ix"],np.arange(len(rows),len(rows)+len(h))
    item=rows+h
    raw=cube[64:]
    assert [item[i]["id"] for i in visible]==[v["matched_id"] for v in h]
    controls=[]
    masks=[]
    counts=mask_cells([rows[i] for i in tiny],n)
    for i in tiny:
        y,x=mask_pixels(rows[i]["mask_path"],rows[i]["mask_sha256"])
        masks.append(y*1024+x)
    sizes=np.array([len(m) for m in masks])
    cache={}
    saved=dict(ids=meta["ids"],tiny=tiny,visible=visible,other=other,order=order,sizes=sizes)
    with np.load(parent_file(old,p+".784.npz")) as f:
        np.testing.assert_array_equal(f["refs"],meta["refs"])
        np.testing.assert_array_equal(f["ids"],meta["ids"])
        prior={k:f[k] for k in f.files if k.startswith(("64.min.","64.map32."))}
    def score_map(field):
        v=select(field,n,"far32")
        z=standard(v.score)
        loc=median((field.astype(float)-v.score[:16].mean())/v.score[:16].std(),v.positions,n)
        area=[]
        for j,pt in enumerate(loc[tiny]):
            key=(j,*pt)
            if key not in cache:
                cache[key]=covered(pt,n*SUB,masks[j],(2048,))[0]
            area.append(cache[key])
        area=np.array(area)
        hit=(counts[:,v.positions[tiny]].sum(-1)>0)
        own=np.diag(hit).astype(float)
        null=(hit.sum(1)-own)/(len(tiny)-1)
        s,flag,beats,m=summarize(z,g,rows)
        return dict(raw=v.score,score=z,ix=v.positions,center=loc,area=area,own=own,null=null,
                    pairwin=z[visible]>z[other],flag=flag,m=m,beats=beats,**s)
    base=score_map(raw.min(1))
    for k in ("raw","ix","center","score","area"):
        saved["base."+k]=base[k]
    def compare(r,k):
        sc=r["score"]
        b=base["score"]
        wt=r["m"]
        wb=base["m"]
        s=r["area"]/sizes
        t=base["area"]/sizes
        v=r["flag"][tiny]
        f=base["flag"][tiny]
        win=r["pairwin"]
        q=base["pairwin"]
        common=alerts(r["beats"]&base["beats"],14)
        row=dict(product=p,draw=k,arm="map32",win=win.sum(),tied=r["tie"],gain=(win&~q).sum(),
                 loss=(~win&q).sum(),base_win=q.sum(),pairs=len(win),fp=r["fp"],micro=r["micro"],
                 m14=r["m14"],roc05=r["roc05"],m14_diff=(wt-wb).mean(),
                 up14=(wt-common).sum(),down14=(wb-common).sum(),hit=(s>0).sum(),
                 half=(s>=.5).sum(),joint=(v&(s>0)).sum(),both=(v&(s>=.5)).sum(),
                 hit_change=((s>0).sum()-(t>0).sum()),half_change=((s>=.5).sum()-(t>=.5).sum()),
                 joint_change=(v&(s>0)).sum()-(f&(t>0)).sum(),
                 both_change=(v&(s>=.5)).sum()-(f&(t>=.5)).sum(),
                 macro_cell=r["own"].mean(),macro_null=r["null"].mean(),
                 macro_cell_change=(r["own"]-base["own"]).mean(),
                 macro_null_change=(r["null"]-base["null"]).mean(),
                 macro_cover=s.mean(),macro_cover_change=(s-t).mean(),
                 m14_both=(wt*(s>=.5)).mean(),m14_hit=(wt*(s>0)).mean(),
                 m14_cover=(wt*s).mean(),m14_both_change=(wt*(s>=.5)-wb*(t>=.5)).mean(),
                 m14_cover_change=(wt*s-wb*t).mean(),
                 m14_location=(wb*(s-t)).mean(),m14_alarm=((wt-wb)*t).mean(),
                 m14_joint=((wt-wb)*(s-t)).mean(),
                 m14_location_half=(wb*((s>=.5).astype(float)-(t>=.5))).mean(),
                 m14_alarm_half=((wt-wb)*(t>=.5)).mean())
        def pct(u,ix):
            return (u[ix,None]>u[neg]).mean(1)
        for name,ix in (("visible",visible),("hidden",other),("normal",neg),("tiny",tiny)):
            adv=sc[ix]-b[ix]
            row["mean_z_"+name]=adv.mean()
            row["mean_raw_"+name]=(r["raw"][ix]-base["raw"][ix]).mean()
            if name=="normal":continue
            row["mean_pct_"+name]=(pct(sc,ix)-pct(b,ix)).mean()
            wa=alerts(sc[ix,None]>sc[neg],14)
            w0=alerts(b[ix,None]>b[neg],14)
            row["m14_"+name+"_delta"]=(wa-w0).mean()
            row[name+"_alarm"]=r["flag"][ix].sum()
            row[name+"_alarm_change"]=r["flag"][ix].sum()-base["flag"][ix].sum()
            row[name+"_base"]=base["flag"][ix].sum()
        lost=q&~win
        for name,ix in (("visible",visible),("hidden",other)):
            row["lost_up_"+name]=((sc[ix]>b[ix])&lost).sum()
            row["lost_pct_up_"+name]=((pct(sc,ix)>pct(b,ix))&lost).sum()
        controls.append(row)
    for k,ids in enumerate(order):
        expired()
        a,b=[raw[:,part].min(1) for part in np.split(ids,2)]
        r=score_map((a.astype(float)+b)*.5)
        if k==0:
            for name,s in (("min",base),("map32",r)):
                for key in ("raw","ix","center","score","area"):
                    oldv=prior[f"64.{name}.{key}"]
                    np.testing.assert_array_equal(s[key],oldv[:,1] if key=="area" else oldv)
        for key in ("raw","score","ix","center","area"):
            saved[f"{k}."+key]=r[key]
        for j,part in enumerate((a,b)):
            saved[f"{k}.raw{j}"]=select(part,n,"far32").score
        compare(r,k)
    np.savez_compressed(OUT/(p+".npz"),**saved)
    print(p,len(controls),flush=True)
    return controls

def main():
    import csv
    job=parents()[0]
    with ProcessPoolExecutor(max_workers=4) as pool:
        by=sum(pool.map(worker,[(job,p) for p in P]),[])
    total=aggregate(by,("arm","draw"))
    with parent_file(job,"trials.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["side"]=="784" and r["bank"]=="64" and r["arm"]=="map32"]
    assert len(rows)==len(total)==33
    for d,r in zip(total,rows,strict=True):
        for k in ("m14","win","roc05","micro","fp","draw"):
            np.testing.assert_allclose(d[k],float(r[k]),atol=1.e-13,rtol=0)
        np.testing.assert_allclose(d["m14_location"]+d["m14_alarm"]+d["m14_joint"],d["m14_cover_change"],atol=1.e-13)
    table("by.csv",by);table("totals.csv",total);table("visible.csv",summary(total))
    table("products.csv",[dict(product=p,**x) for p in P for x in summary([r for r in by if r["product"]==p])])
    save("summary.json",dict(parent=job,products=P,draws=32,check="a3 all 33 map32 draws; a1 centers on original order.",
        scope="784; draw=0 excluded. null permutes tiny GT within product. G02 not a clean control."))
if __name__=="__main__":main()
