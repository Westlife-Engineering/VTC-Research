"""C16a. Freeze review reports and all actions before looking at areas."""
import json
import numpy as np
from common import OUT,save,expired,parent_file,read_jsonl,sha
from evidence.verify import groups
from semanticpair.cert_plan import P,original
from semanticpair.review import VIEWS,AREAS,proposal
from mapfusion.pair import resize
from mapfusion.subpixel import SUB,move
from peakspace.peaks import select
from scorecard import read,parents
from smalltower.pairs import gate


def fields(curve,p):
    maps={};raw={};scores={}
    order=None
    for s,rule,name in ((280,"g2",VIEWS[0]),(784,"far32",VIEWS[2])):
        rows,_,x,_,_=original(curve,p,s)
        if order is not None:
            assert order==[r["id"] for r in rows]
        order=[r["id"] for r in rows]
        sel=select(x.reshape(len(x),-1),s//14,rule)
        raw[name]=x
        mu=sel.score[:16].mean()
        std=sel.score[:16].std()
        scores[name]=(sel.score-mu)/std
        maps[name]=(x.astype(float)-mu)/std
        if s==280:
            low=resize(maps[name],56,"near")
            origin=-mu/std
        else:
            maps["shape50"]=(low+maps[name])/2
            # Distance zero under the same image-score normalization.
            raw["shape50"]=maps["shape50"]-(origin-mu/std)/2
    return rows,maps,raw,scores


def main():
    source,curve_id,boxes=parents()[:3]
    job=read(source)["job"]
    fixed=read(job)["fixed"]
    curve=read(curve_id)
    ref={q["id"]:q["arms"]["100"]["D784"]["rect"]["AD"] for q in read_jsonl(parent_file(boxes,"predictions.jsonl"))}
    counts=np.zeros(5,int)
    with (OUT/"predictions.jsonl").open("x") as log:
        for p in P:
            expired()
            rows,maps,raw,scores=fields(curve,p)
            ids=[r["id"] for r in rows+groups(p)[1]]
            meta=read(source,p+".json")
            assert meta["ids"]==read(job,p+".json")["ids"]==read(fixed,p+".json")["ids"]==ids
            with np.load(parent_file(source,p+".npz")) as f:
                early=f["early"][0]
                extra=f["actions"][meta["strategies"].index("far__100.0"),0]
                sep=f["far"][16:len(rows)]
                need=f["required"][0]
            with np.load(parent_file(fixed,p+".npz")) as f:
                x=f["280b12.score"][:len(rows)]
                end=f["mean.score"][:len(rows)]
            assert np.allclose(x,scores["280b12"],rtol=0,atol=1.e-12)
            cut=max(end[:16])
            alarm=end[16:]>cut
            assert np.array_equal(need,gate(x[16:],cut,"r15")) and np.array_equal(early,alarm&~need)
            assert np.array_equal(extra,early&(sep>100))
            with np.load(parent_file(job,p+".loc.npz")) as f:
                loc={}
                for tag in VIEWS:
                    z=maps[tag];n=z.shape[-1]
                    pair=select(z.reshape(len(z),-1),n,"g2" if n==20 else "far32").positions
                    if n==20:
                        y,c=np.divmod(pair[16:],n)
                        assert np.allclose(np.hypot(y[:,0]-y[:,1],c[:,0]-c[:,1])*1024/n,sep)
                    loc[tag]={k:f[tag+"."+k+".ix"][:len(rows)] for k in ("zero","VH")}
                    assert np.array_equal(move(pair,n,np.zeros((*pair.shape,2),int)),loc[tag]["zero"])
            for j,r in enumerate(rows[16:]):
                expired()
                uid=r["id"]
                target=ref.pop(uid)
                counts+=np.array([1,need[j],early[j],extra[j],alarm[j]])
                output={}
                if alarm[j]:
                    for tag in VIEWS:
                        d=raw[tag][j+16]
                        center={k:v[j+16].tolist() for k,v in loc[tag].items()}
                        rec,pix=proposal(d,center,len(d)*SUB)
                        rec["sha"]={k:sha(v.tobytes()) for k,v in pix.items()}
                        if tag=="784b12f":
                            assert rec["report"][10000]["rects"]["median"]==target
                        output[tag]=rec
                print(json.dumps(dict(id=uid,product=p,early=bool(early[j]),far=bool(extra[j]),distance=float(sep[j]),
                          alert=bool(alarm[j]),required=bool(need[j]),output=output),allow_nan=False),file=log)
            print(p,counts,flush=True)
    assert not ref and counts[:4].tolist()==[506,156,168,53]
    save("summary.json",dict(source=source,curve=curve_id,boxes=boxes,job=job,counts=counts.tolist(),views=VIEWS,areas=AREAS))
if __name__=="__main__":
    main()
