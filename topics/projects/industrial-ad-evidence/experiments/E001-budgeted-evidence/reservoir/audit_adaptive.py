"""DINO29f4. Verify all causal calls, neighborhoods, positive coordinates and request counts."""
import csv
import numpy as np
from accelerated.verify import exclusive
from common import expired,save,parent_file,read_jsonl
from contrast.score import P
from evidence.verify import groups,mask_pixels
from mapfusion.area import covered
from mapfusion.subpixel import SUB
from peakspace.peaks import distance
from reservoir.adaptive import variants,validate_dual,dense
from reservoir.audit_live import evidence,records,check_work,logentry,results
from reservoir.distances import extension
from reservoir.live import STEP,COUNTS,truth,validate,sources
from scorecard import parents,read,table
from smalltower.pairs import summarize,gate,cutoff_law
from subpatch.fixed import BUDGET


def account(v,high,size):
    n=(high//14)**2
    work,full,ldots=0,False,0
    if v["called"]:
        m=2 if v["tail"] is not None else 1
        work,full={1:(64*m,False),2:(320*m,False),3:(320*m+n,True)}[v["rounds"]]
        ldots=n*size*4*STEP[high]**2
    else:
        assert not v["rounds"]
    assert v["work"]==work and v["size"]==size
    work+=18*int(v["called"] and v["flag"])
    return dict(patches=400+int(v["called"])*n,dots=400*400*size+ldots+work*n*size,
        local_dots=ldots,fp16_queries=0,full_queries=400+work,full=int(full),fallback_full=int(full),recovered=0)


def quality(p,report,opts,oracle,g,rows,side):
    idx=g["pos"][g["tiny"][g["pos"]]]
    masks=[]
    for i in idx:
        y,x=mask_pixels(rows[i]["mask_path"],rows[i]["mask_sha256"])
        masks.append(1024*y+x)
    sizes=np.array(list(map(len,masks)))
    stats={};ratios={}
    with parent_file(report,"by.csv").open() as f:
        reference={r["arm"]:r for r in csv.DictReader(f) if r["product"]==p}
    for size,d in oracle.items():
        x,s=d["x"],d["s"]
        base,flag,_,m14=summarize(s,g,rows)
        t,mass=cutoff_law(s[g["neg"]])
        threshold=np.r_[s[:16].max(),t][:,None]
        keep=s[idx]>threshold
        np.testing.assert_allclose(mass@keep[1:],m14)
        call=gate(x[idx],threshold,"r15")
        far=distance(d["first"][idx],20)>100
        choice={}
        for key in ("base","ray","top","end"):
            n=(side//14 if key=="end" else 20)*SUB
            choice[key]=np.stack([covered(pair,n,mask,BUDGET) for pair,mask in zip(d[key][idx],masks,strict=True)])
        for k,(fix,n,mode) in opts.items():
            if fix or size!=n:
                continue
            low=choice["base"]
            if mode=="rayTop":
                low=np.where(far[:,None],choice["ray"],choice["top"])
            extra=(mode in ("all","positive"))|((mode=="wide")&far)
            score=np.where((call|extra)[:,:,None],choice["end"],low)/sizes[:,None]
            fractions=score*keep[:,:,None]
            ratios[k]={int(i)-16:f for i,f in zip(idx,fractions[0],strict=True)}
            stats[k]=dict(base)
            alias="positive" if mode=="all" else mode
            old=reference[f"{size}x0_{size}x0.{alias}"]
            for j,b in enumerate(BUDGET):
                z=fractions[:,:,j]
                for suffix,u in (("cover",z),("hit",z>0),("half",z>=.5)):
                    name=f"m14_{suffix}{b}"
                    value=mass@u[1:].mean(1)
                    assert np.isclose(value,float(old[name]))
                    stats[k][name]=value
                stats[k]["joint"+str(b)]=(z[0]>0).sum()
                stats[k]["half"+str(b)]=(z[0]>=.5).sum()
                stats[k]["capture"+str(b)]=z[0].mean()
                for name in ("joint"+str(b),"half"+str(b),"micro","fp"):
                    assert stats[k][name]==int(old[name])
    return stats,ratios


def main():
    run=parents()[0]
    uuid,nobs=exclusive(run)
    info=read(run)
    high=info["high"]
    opts=variants(high)
    keys=tuple(opts)
    assert not info["probe"] and list(keys)==info["keys"] and info["batch"]==1 and info["warm"]==10
    assert {k:list(v) for k,v in opts.items()}==info["options"]
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["events"]==len(keys)*1072
    items=[];logs=[];hardware=[];measures={}
    off=0
    index=sources(info["source"])
    for p in P:
        expired()
        rows,h,g,old=groups(p)
        refs=old+extension(info["pool"],p)
        dev=rows[16:]
        meta=read(run,p+".json")
        ids=[r["id"] for r in rows+h]
        assert meta["ids"]==ids[16:len(rows)] and meta["refs"]==[r["id"] for r in refs] and meta["train"]==ids[:16]
        target=truth(index,p,ids,meta["refs"])
        oracle=dense(info["dual"],p,ids)
        for (side,size),u in target.items():
            if side in (280,588,high):
                np.testing.assert_array_equal(meta["setup"][f"{side}.{size}"],u[0][:16])
                np.testing.assert_array_equal(meta["setup"][f"combined.{size}"],oracle[size]["s"][:16])
        hw=dict(product=p,resident_mib=meta["resident_mib"],fit_ms=1000*meta["fit"]["seconds"],
             build_ms=1000*meta["build"]["seconds"],**{"pack_"+k:t for k,t in meta["packs"].items()})
        hw.update(score_error=0.,high_error=0.,shape_error=0.)
        def verify(k,v,i):
            side,size,mode=opts[k]
            if side:
                validate(v,target,i+16)
                return check_work(v,opts[k])
            d=oracle[size]
            j=i+16
            validate_dual(v,d,j,mode,high)
            if v["tail"] is not None:
                hw["score_error"]=max(hw["score_error"],abs(v["score"]-d["s"][j]))
                hw["high_error"]=max(hw["high_error"],abs(v["tail"][0]-d["y"][j]))
            if v["called"]:
                hw["shape_error"]=max(hw["shape_error"],abs(v["shape"]-d["shape"][j]))
            return account(v,high,size)
        off,data=records(events,off,dev,keys,p,verify)
        hardware.append(hw)
        items+=dev
        stats,ratios=evidence(target,rows,g)
        more,q=quality(p,info["report"],opts,oracle,g,rows,high)
        measures[p]={k:stats[v[:2]] if v[0] else more[k] for k,v in opts.items()}
        for i,r in enumerate(dev):
            for k,v in opts.items():
                values=ratios[v[:2]] if v[0] else q[k]
                logs.append(logentry(p,r,k,data[k,i],values.get(i)))
        print(p,off,flush=True)
    assert off==len(events)
    refs=("s588.n8.tile","s588.n32.tile","s588.n64.hybrid",*(f"d{high}.n{size}.rayTop" for size in COUNTS))
    results("DINO29f4",run,info,uuid,nobs,items,logs,hardware,measures,refs)


if __name__=="__main__":
    main()
