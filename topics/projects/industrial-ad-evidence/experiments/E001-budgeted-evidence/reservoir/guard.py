"""DINO29f5. Does a small peak separation in *score* warrant preserving a distant location?

Replay each cohort using its own raw distances, certifying escalation, alarm,
positions and calibrated rolling-threshold outcomes. Shapes, areas and
additional high reads are separate interventions.
"""
import csv,sys
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from dose.regions import components,split,caps
from evidence.verify import groups,mask_pixels
from mapfusion.subpixel import SUB
from peakspace.peaks import distance
from reservoir.scale_area import BLOCKS
from reviewpath.cpu import Review
from scorecard import read,parents,table,metric,dump_metrics
from smalltower.pairs import gate,cutoff_law
from subpatch.fixed import BUDGET
from subpatch.stratify import signed_law

RULES=("circle","axis","high","inverse","physical")
MODES=("fixed","first","need","wide","positive","mix","guardVH","guardWide","farWide","reverse")
ENDPOINTS=("hit","half","cover","all_half","two_hit","two_half","ends_hit","ends_half","ends_cover")
DIST=2*np.sqrt(2048/(2*np.pi))


def targets(rows):
    info={}
    for i,r in enumerate(rows):
        if not r["label"]:
            continue
        y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
        mask=y*1024+x
        assert len(mask)==r["mask_pixels"] and np.all(np.diff(mask)>0)
        limit=max(16,(len(mask)+19)//20)
        main=split(mask,components(mask,2)[0],limit)
        tip=caps(main[0],limit).get("ends",[]) if len(main)==1 else []
        info[i]=mask,main[:2] if len(main)>=2 else [],tip
    return info


def scores(ids,truth,tiny):
    def fraction(m):
        return np.isin(ids,m,assume_unique=True).cumsum()[np.array(BUDGET)-1]/len(m)
    def both(parts):
        return np.minimum(fraction(parts[0]),fraction(parts[1])) if parts else np.zeros(len(BUDGET))
    total=fraction(truth[0])
    two=both(truth[1])
    ends=both(truth[2])
    return np.stack(((total>0)&tiny,(total>=.5)&tiny,total*tiny,total>=.5,
                     two>0,two>=.5,ends>0,ends>=.5,ends),axis=-1)


def view(p,job,block,engine,panel):
    rows,g,info,ids,report=panel
    dev=rows[16:]
    sel=slice(16,len(rows))
    pos=np.array([r["label"] for r in dev],bool)
    tiny=np.array([r["tiny"] for r in dev],bool)&pos
    cfg=read(job)
    assert cfg["first"] in (280,392) and cfg["last"] in (588,784)
    m=cfg["first"]//14
    raw=cfg["source"]
    assert read(job,p+".json")["ids"]==ids==read(raw,p+".json")["ids"]
    key="lo."+block
    end=block+"_"+block
    with np.load(parent_file(raw,p+".npz")) as d,np.load(parent_file(job,p+".npz")) as loc:
        x=d[key+".score"][:len(rows)]
        y=d["hi."+block+".score"][:len(rows)]
        s=d[end+".score"][:len(rows)]
        z=d[key+".z"][:len(rows),:,4]
        np.testing.assert_allclose(x,z.mean(1),rtol=0,atol=1.e-12)
        sep=distance(d[key+".ix"][sel],m)
        gap=np.abs(z[sel,0]-z[sel,1])
        far=sep>100
        near=gap<=1
        pts=np.stack((loc[key+".VH"][sel],np.where(far[:,None],loc[key+".ray"][sel],loc[key+".top"][sel]),
                      loc[end+".VH"][sel],loc["hi."+block+".VH"][sel]),axis=1)
    grids=np.array([m,m,cfg["last"]//14,cfg["last"]//14])*SUB
    yy,xx=np.divmod(pts,grids[None,:,None])
    dist=np.hypot(yy[:,:,0]-yy[:,:,1],xx[:,:,0]-xx[:,:,1])*1024/grids
    separated=dist>DIST
    # Caller never observes a mask. Compute outcomes only once per distinct report.
    vals=np.zeros((len(dev),4,2,len(BUDGET),len(ENDPOINTS)))
    for i,truth in info.items():
        expired()
        seen={}
        for j,n in enumerate(grids):
            k=(n,*pts[i,j])
            if k not in seen:
                seen[k]=np.stack([scores(engine(pts[i,j],n,shape,2048),truth,bool(tiny[i])) for shape in ("circle","axis")])
            vals[i,j]=seen[k]
    main=s[sel]>s[:16].max()
    required=gate(x[sel],s[:16].max(),"r15")
    early=x[sel]-1.5>s[:16].max()
    assert np.array_equal(early,main&~required)
    den=dict(n=len(dev),ntiny=tiny.sum(),normal=(~pos).sum(),anomaly=pos.sum(),
             separated=sum(bool(a[1]) for a in info.values()),long=sum(bool(a[2]) for a in info.values()),
             early=early.sum(),far=(early&far).sum(),keep=(early&far&near).sum(),
             far_tiny=(early&far&tiny).sum(),keep_tiny=(early&far&tiny&near).sum())
    data=dict(vals=vals,centers=pts,gap=gap,dist=dist,sep=sep,x=x,y=y,s=s,main=main,required=required,
              early=early,tiny=tiny,positive=pos,long=np.array([i in info and bool(info[i][2]) for i in range(len(dev))]))
    np.savez_compressed(OUT/(p+"."+block+".npz"),**data)
    result=[];laws={}
    idx=np.arange(len(dev))
    for rule in RULES:
        axis={"axis":np.ones_like(separated),"circle":np.zeros_like(separated),
              "high":np.broadcast_to(np.array([False,False,True,True]),separated.shape),
              "inverse":separated,"physical":~separated}[rule]
        v=vals[idx[:,None],np.arange(4),axis.astype(int)]
        for mode in MODES:
            fixed=mode in ("fixed","first")
            q=y if mode=="fixed" else x if mode=="first" else s
            thresholds,mass=cutoff_law(q[g["neg"]])
            threshold=np.r_[q[:16].max(),thresholds][:,None]
            flag=q[sel]>threshold
            call=np.zeros_like(flag)
            if fixed:
                choose=np.full_like(flag,3 if mode=="fixed" else 0,dtype=int)
            else:
                need=gate(x[sel],threshold,"r15")
                certain=x[sel]-1.5>threshold
                assert np.array_equal(certain,flag&~need)
                extra={"positive":True,"wide":far,"farWide":far,
                       "guardWide":far&near,"reverse":far&~near}.get(mode,False)
                call=need|(certain&extra)
                low=np.full(len(dev),int(mode in ("mix","guardWide","guardVH","farWide","reverse")))
                if mode=="guardVH":
                    low[far&near]=0
                choose=np.where(call,2,low)
                assert np.array_equal(flag[0],main)
            value=v[idx,choose]*flag[:,:,None,None]
            actual=value[0].sum(0)
            weighted=(mass@value[1:].sum(1).reshape(len(mass),-1)).reshape(len(BUDGET),-1)
            for i,bgt in enumerate(BUDGET):
                rec=dict(arm=f"{block}.{mode}.{rule}.{bgt}",block=block,mode=mode,shape=rule,budget=bgt,
                    last=cfg["last"],product=p,**den,micro=flag[0,tiny].sum(),fp=flag[0,~pos].sum(),
                    tp=flag[0,pos].sum(),calls=call[0].sum(),m14=mass@flag[1:,tiny].mean(1),
                    calls_m14=mass@call[1:].sum(1))
                for j,name in enumerate(ENDPOINTS):
                    rec[name]=actual[i,j]
                    if j<=2:
                        rec["m14_"+name]=weighted[i,j]/tiny.sum()
                if mode in ("guardWide","guardVH"):
                    delta=(v[:,2 if mode=="guardWide" else 0,i]-v[:,1,i])
                    pool=early&far
                    pick=pool&near
                    for j in (1,6):
                        name=ENDPOINTS[j]
                        k=int(pick.sum())
                        change=delta[:,j]
                        obs=int(change[pick].sum())
                        law=signed_law(change[pool],k)
                        rec[name+"_gain"]=(change[pick]>0).sum()
                        rec[name+"_loss"]=(change[pick]<0).sum()
                        rec[name+"_observed"]=obs
                        rec[name+"_random"]=change[pool].sum()*k/max(pool.sum(),1)
                        laws[rec["arm"],name]=law
                if rule=="circle" and mode in ("need","mix","wide","positive"):
                    name=end+"."+("rayTop" if mode=="mix" else mode)
                    old=report[name]
                    for k in ("micro","fp","calls","half","m14_half","m14_cover","m14"):
                        field=k+(str(bgt) if k in ("half","m14_half","m14_cover") else "")
                        assert np.isclose(rec[k],float(old[field])),(p,k,field,rec[k],old[field])
                result.append(rec)
    return result,laws


def summarize(rows,laws):
    records=[]
    for a in dict.fromkeys(v["arm"] for v in rows):
        obs=[v for v in rows if v["arm"]==a]
        assert [v["product"] for v in obs]==list(P)
        item={}
        for k,z in obs[0].items():
            if k in ("mode","arm","shape","budget","block","last"):
                item[k]=z
            elif k!="product":
                val=[r[k] for r in obs]
                item[k]=np.mean(val) if k.startswith("m14") else sum(val)
        assert item["n"]==506 and item["ntiny"]==213 and item["long"]==96 and item["separated"]==17
        for name in ("half","ends_hit"):
            if name+"_random" not in item:
                continue
            pmf=np.ones(1)
            for law in laws:
                pmf=np.convolve(pmf,law[a,name])
            m=len(pmf)//2
            assert np.isclose(pmf.sum(),1.) and np.isclose(pmf@np.arange(-m,m+1),item[name+"_random"])
            item[name+"_tail"]=pmf[m+item[name+"_observed"]:].sum()
        records.append(item)
    return records


def main():
    parent,check=parents()[:2]
    info=read(parent)
    job=info["source"]
    blocks=sys.argv[1:]
    assert all(k in BLOCKS for k in blocks) and blocks
    engine=Review()
    assert engine.meta["source"]==read(check)["compiler"]["source"]
    panels={}
    for p in P:
        rows,h,g,_=groups(p)
        with parent_file(parent,"by.csv").open() as f:
            reported={r["arm"]:r for r in csv.DictReader(f) if r["product"]==p}
        panels[p]=(rows,g,targets(rows[16:]),[r["id"] for r in rows+h],reported)
    records=[];by=[]
    for b in blocks:
        rows=[];laws=[]
        for p in P:
            rec,pmfs=view(p,job,b,engine,panels[p])
            rows+=rec;laws.append(pmfs)
        output=summarize(rows,laws)
        if b=="8x0" and read(job)["last"]==784 and read(job)["first"]==280:
            known={"circle":dict(need=98,mix=111,guardWide=114,farWide=115),
                   "axis":dict(need=105,mix=118,guardWide=121,farWide=123),
                   "inverse":dict(mix=117,guardWide=120,farWide=121)}
            for r in output:
                if r["budget"]==2048 and r["mode"] in known.get(r["shape"],{}):
                    assert r["half"]==known[r["shape"]][r["mode"]],r
        print(b,len(rows),len(output),flush=True)
        by+=rows;records+=output
    table("by.csv",by)
    table("macro.csv",records)
    task="DINO29f5" if read(job)["first"]==280 else "DINO34d"
    dump_metrics([metric(task,"six-dev",r["arm"],"m14_half",r["m14_half"],"ratio","macro.csv")
                  for r in records if r["budget"]==2048 and r["shape"] in ("circle","axis","inverse")])
    save("summary.json",dict(source=parent,job=job,first=read(job)["first"],last=read(job)["last"],blocks=blocks,methods=MODES,shapes=RULES,
        compiler=engine.meta,diameter=DIST,budget=BUDGET,endpoints=ENDPOINTS,check=check,
        note="Two views have independent fitted thresholds. Additional calls use only early positive events. Exact far-group random reassignment."))


if __name__=="__main__":
    main()
