"""DINO29d3. Reference perturbation and local alternatives to high readout."""
from collections import defaultdict
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups,mask_pixels
from mapfusion.area import covered
from mapfusion.subpixel import SUB
from peakspace.peaks import distance
from reservoir.fusion import BLOCKS,design
from scorecard import read,parents,table,metric,dump_metrics
from smalltower.pairs import gate,cutoff_law
from subpatch.fixed import BUDGET

METHODS=("need","positive","wide","top","ray","rayWide","awayWide","rayTop","singleWide")


def areas(coords,tiny,rows,m,n):
    truth=[]
    for i in tiny:
        r=rows[i]
        y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
        truth.append(y*1024+x)
    sizes=np.array(list(map(len,truth)))
    cache={}
    result={}
    for name,allpts in coords.items():
        expired()
        side=m if name.startswith("lo.") else n
        c=[]
        for j,pos in enumerate(allpts[tiny]):
            t=(side,j,*pos)
            if t not in cache:
                cache[t]=covered(pos,side*SUB,truth[j],BUDGET)
            c.append(cache[t])
        result[name]=np.stack(c)
    return result,sizes


def evaluate(run,p):
    cfg=read(run)
    src=cfg["source"]
    m,n=cfg["first"]//14,cfg["last"]//14
    rows,h,g,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    assert ids==read(run,p+".json")["ids"]==read(src,p+".json")["ids"]
    tiny=g["pos"][g["tiny"][g["pos"]]]
    dev=np.arange(16,len(rows))
    with np.load(parent_file(src,p+".npz")) as f:
        data={k:f[k] for k in f.files if k.endswith((".score",".ix"))}
    with np.load(parent_file(run,p+".npz")) as f:
        selection={k:f[k] for k in f.files}
    for a in BLOCKS:
        v=selection["lo."+a+".VH"][:,:1]
        selection["lo."+a+".single"]=np.repeat(v,2,axis=1)
    area,sizes=areas(selection,tiny,rows,m,n)
    np.savez_compressed(OUT/(p+".npz"),**area,tiny=tiny,sizes=sizes)
    result=[]
    fixed=[]
    for prefix in ("lo.","hi."):
        for k in BLOCKS:
            s=data[prefix+k+".score"]
            cut=max(s[:16])
            v,w=cutoff_law(s[g["neg"]])
            flag=s[tiny]>cut
            mass=w@(s[tiny]>v[:,None])
            z=area[prefix+k+".VH"][:,1]/sizes
            fixed.append(dict(arm=prefix+k,product=p,side=(m if prefix=="lo." else n)*14,micro=flag.sum(),
                  fp=(s[g["neg"]]>cut).sum(),joint=((z>0)&flag).sum(),half=((z>=.5)&flag).sum(),
                  hit=(z>0).sum(),cover=(flag*z).mean(),m14=mass.mean(),
                  m14_cover=(mass*z).mean(),m14_half=(mass*(z>=.5)).mean()))
    for a,b in design():
        expired()
        lo="lo."+a
        name=a+"_"+b
        x=data[lo+".score"]
        s=data[name+".score"]
        values,mass=cutoff_law(s[g["neg"]])
        t=np.r_[max(s[:16]),values]
        flag=s[tiny]>t[:,None]
        need=gate(x,t[:,None],"r15")
        early=x-1.5>t[:,None]
        wide=distance(data[lo+".ix"],m)>100.
        original=area[lo+".VH"]
        target=area[name+".VH"]
        close=area[lo+".top"]
        ray=area[lo+".ray"]
        far=wide[tiny,None]
        choices=dict(need=original,positive=target,wide=np.where(far,target,original),top=close,ray=ray,
            rayWide=np.where(far,ray,original),awayWide=np.where(far,area[lo+".away"],original),
            rayTop=np.where(far,ray,close),singleWide=np.where(far,area[lo+".single"],original))
        assert tuple(choices)==METHODS
        reference=np.where(need[:,tiny,None],target,original)
        accepted=flag[:,:,None]
        base=accepted&(2*reference>=sizes[:,None])
        oracle=accepted&(2*target>=sizes[:,None])
        for mode in METHODS:
            value=np.where(need[:,tiny,None],target,choices[mode])
            fraction=value/sizes[:,None]
            hit=accepted&(value>0)
            half=accepted&(fraction>=.5)
            call=need[0]|(early[0]&((mode=="positive")|((mode=="wide")&wide)))
            assert np.array_equal(flag&~need[:,tiny],early[:,tiny])
            u=dict(arm=name+"."+mode,product=p,mode=mode,low=a,high=b,first=14*m,last=14*n,ntiny=len(tiny),
                fp=(s[g["neg"]]>t[0]).sum(),micro=flag[0].sum(),need=need[0,dev].sum(),calls=call[dev].sum(),
                wide=(early[0,dev]&wide[dev]).sum(),wide_tiny=(early[0,tiny]&wide[tiny]).sum(),early=early[0,dev].sum(),
                m14=(mass@flag[1:]).mean())
            for i,budget in enumerate(BUDGET):
                z={key+str(budget):v for key,v in dict(
                    joint=hit[0,:,i].sum(),half=half[0,:,i].sum(),cover=(flag[0]*fraction[0,:,i]).mean(),
                    gain=(half[0,:,i]&~base[0,:,i]).sum(),loss=(base[0,:,i]&~half[0,:,i]).sum(),
                    better=(half[0,:,i]&~oracle[0,:,i]).sum(),worse=(oracle[0,:,i]&~half[0,:,i]).sum(),
                    m14_hit=(mass@hit[1:,:,i]).mean(),m14_half=(mass@half[1:,:,i]).mean(),
                    m14_cover=(mass@(flag[1:]*fraction[1:,:,i])).mean(),
                    m14_delta=(mass@(flag[1:]*(value[1:,:,i]-reference[1:,:,i])/sizes)).mean()).items()}
                u.update(z)
            result.append(u)
    print(p,len(result),flush=True)
    return result,fixed


def aggregate(rows,constant):
    index=defaultdict(list)
    for r in rows:
        index[r["arm"]].append(r)
    output=[]
    for k,records in index.items():
        assert [r["product"] for r in records]==list(P)
        d={name:records[0][name] for name in constant}
        for key in records[0]:
            if key in (*constant,"product"):
                continue
            v=np.array([r[key] for r in records])
            d[key]=v.mean() if key.startswith(("cover","m14")) else v.sum()
            if key=="m14_delta2048":
                d["delta_min5"]=(v.sum()-v.max())/5
                d["delta_plus"]=(v>1.e-10).sum()
        output.append(d)
    return output


def pool(macro):
    group={"prior":lambda a,b:a==b=="8x0",
           "other8":lambda a,b:a==b and a.startswith("8x") and a!="8x0",
           "cross8":lambda a,b:a!=b and a.startswith("8x") and b.startswith("8x"),
           "all16":lambda a,b:a==b and a.startswith("16x"),
           "all32":lambda a,b:a==b and a.startswith("32x"),
           "all64":lambda a,b:a==b=="64x0",
           "low8high64":lambda a,b:a.startswith("8x") and b=="64x0",
           "low64high8":lambda a,b:b.startswith("8x") and a=="64x0"}
    stats=[]
    for family,accept in group.items():
        for mode in METHODS:
            group_rows=[r for r in macro if r["mode"]==mode and accept(r["low"],r["high"])]
            v=np.array([r["gain2048"]-r["loss2048"] for r in group_rows])
            d=dict(family=family,mode=mode,groups=len(group_rows),diff=v.mean(),lowest=v.min(),highest=v.max(),
                   positive=(v>0).sum(),negative=(v<0).sum())
            for k in group_rows[0]:
                if k in ("arm","mode","high","low"):
                    continue
                d[k]=np.mean([r[k] for r in group_rows])
            stats.append(d)
    return stats


def main():
    run=parents()[0]
    rows=[];fixed=[]
    for p in P:
        a,b=evaluate(run,p)
        rows+=a;fixed+=b
    macro=aggregate(rows,("arm","mode","low","high","first","last"))
    singles=aggregate(fixed,("arm","side"))
    pool_rows=pool(macro)
    lookup={r["arm"]:r for r in macro}
    if (read(run)["first"],read(run)["last"])==(280,784):
        for k,v in dict(need=98,wide=112,positive=112,rayWide=108).items():
            assert lookup["8x0_8x0."+k]["half2048"]==v
    table("by.csv",rows)
    table("fixed_by.csv",fixed)
    table("fixed.csv",singles)
    table("macro.csv",macro)
    table("diagonal.csv",[r for r in macro if r["low"]==r["high"]])
    table("pool.csv",pool_rows)
    dump_metrics([metric("DINO29d3","six-dev",r["arm"],"m14_cover2048",r["m14_cover2048"],"ratio","macro.csv")
        for r in macro if r["low"]==r["high"]])
    save("summary.json",dict(source=run,pairs=len(design()),modes=METHODS,arms=len(macro),
          scope="Reference sensitivity, fixed T16. Only certain positives get local replacement. All m14 actions re-evaluated per threshold.",
          wide="Additional call iff distance exceeds 100/1024. rayTop uses ray on these only, top neighboring VH elsewhere."))


if __name__=="__main__":
    main()
