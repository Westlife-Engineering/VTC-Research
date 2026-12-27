"""DINO48c. Two disjoint half-pools with identical donors across all matched comparisons."""
import csv
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups
from reexpand.allocation import labels
from reexpand.large_score import measures
from reexpand.robust import chances
from reexpand.sensitivity import aggregate,joint_delta
from scorecard import parents,read,table,metric,dump_metrics

TAGS=("native","m11","m12","p98","p196","p392")
SCORES=("m14","m14_half","m14_cover","roc05","roc05_half","win","pure","T_micro","T_fp","T_half",
        "R_micro","R_fp","R_half","R_fpr","R_ratio","Rc_half","Rc_fp","R_cover","R_hit","R_ends","R_all_half")
AVERAGE=("m14","m14_half","m14_cover","roc05","roc05_half","R_fpr","R_ratio")
LEVELS=(8,32,64)
BOOT=4096


def code(key,front,late):
    return f"{key}.f{front}.l{late}"


def get(p,jobs,offset):
    d={};train={};align={}
    rows,h,g,_=groups(p)
    ids=[r["id"] for r in rows+h]
    for key,job in zip(TAGS,jobs,strict=True):
        assert read(job,p+".json")["ids"]==ids[16:]
        with np.load(parent_file(job,p+".npz")) as f:
            for name in read(job,p+".json")["arms"]:
                k,x,y,z=name.split(".")
                a,b=int(x[1:]),int(y[1:])
                if int(z[1:])!=offset or (offset and max(a,b)==64):
                    continue
                d[code(k,a,b)]=tuple(f[name+"."+field] for field in ("s","cal","q","t"))
        if key=="native":
            base=read(job)["base"][0]
            src=read(base)["source"]
            proj=read(base)["projection"]
            loc=read(read(proj)["sources"][0])["source"]
            last=read(loc)["source"]
            assert read(src,p+".json")["ids"]==read(last,p+".json")["ids"]==ids
            refs=read(src,p+".json")["refs"]
            with np.load(parent_file(src,p+".npz")) as m,np.load(parent_file(last,p+".npz")) as t:
                for b in LEVELS:
                    if b==64 and offset:
                        continue
                    group=f"{b}x{offset//b}"
                    train[code("s784b11",0,b)]=standard(m[group+".score"])
                    train[code("s784b12",0,b)]=t["hi."+group+".score"]
        elif key in ("m11","m12"):
            for raw in read(job)["jobs"]:
                info=read(raw)
                if info["offset"]!=offset:
                    continue
                r=read(raw,p+".json")
                assert r["refs"]==refs[offset:]+refs[:offset] and r["ids"]==ids
                assert r["donors"]==(r["refs"][32:] if info["size"]<64 else [])
                with np.load(parent_file(raw,p+".npz")) as f:
                    a=info["size"]
                    if key=="m11":
                        align[a]=[f[field] for field in ("aligned","selected","support")]
                    else:
                        for field,val in zip(("aligned","selected","support"),align[a],strict=True):
                            np.testing.assert_array_equal(val,f[field])
                    for b in LEVELS:
                        if offset and b==64:
                            continue
                        rawscore=standard(f[str(b)+".s"])
                        k=code(key,a,b)
                        np.testing.assert_array_equal(rawscore[len(ids):],d[k][1])
                        train[k]=rawscore[:len(ids)]
    added={}
    for k,u in train.items():
        np.testing.assert_array_equal(u[16:],d[k][0])
        assert u[:16].max()==d[k][3] and np.isclose(u[:16].std(),1.)
        if "11." not in k:
            continue
        other=k.replace("11.","12.")
        v=train[other]
        m=.5*(u+v)
        a,b=d[k],d[other]
        tag=k.replace("11.","avg.")
        added[tag]=(m[16:],.5*(a[1]+b[1]),a[2],m[:16].max())
    d.update(added)
    assert len(d)==(66 if offset==0 else 32),len(d)
    return rows[16:],g,d


def pairs():
    for r in ("p98","p196","p392","m11","m12","mavg"):
        def k(f,l):
            return code(r,f,l)
        yield "front8",k(32,8),k(8,8)
        yield "front32",k(32,32),k(8,32)
        yield "late8",k(8,32),k(8,8)
        yield "late32",k(32,32),k(32,8)
        yield "both",k(32,32),k(8,8)
        for n in (8,32):
            yield "native11",k(n,n),code("s784b11",0,n)
            yield "native12",k(n,n),code("s784b12",0,n)
            yield "nativeAvg",k(n,n),code("s784bavg",0,n)
            yield "small",k(n,n),code("s588",0,n)
    for n in (8,32):
        for a,b in (("mavg","m11"),("mavg","m12"),("m11","m12"),("m11","p98"),("m11","p392")):
            yield "heads",code(a,n,n),code(b,n,n)
        yield "fullheads",code("s784bavg",0,n),code("s784b11",0,n)
    for k in ("s784b11","s784b12","s784bavg","s588"):
        yield "nativeSupport",code(k,0,32),code(k,0,8)


def reduce(items,keys,avg=()):
    out=[]
    for vals,rows in aggregate(items,keys).items():
        row=dict(zip(keys,vals,strict=True))
        assert len(rows)==6
        for k in rows[0]:
            if k=="product" or k in keys:
                continue
            row[k]=(np.mean if k in avg else np.sum)([v[k] for v in rows])
        out.append(row)
    return out


def pair_rows(p,dev,d,reports,offset,cache):
    pos,tiny=labels(dev)
    n=len(dev)
    def raw(k):
        x,c,q,t=d[k]
        return x[:n],c,q[:,1]
    def prob(k):
        x,c,v=raw(k)
        w=chances(x,c,30,2)
        return np.column_stack([w*v[:,1],w*tiny,w*(~pos)])
    for title,a,b in pairs():
        res=joint_delta(pos,tiny,raw(a),raw(b))
        for key in ("micro","fp","half"):
            np.testing.assert_allclose(res[key],reports[a]["R_"+key]-reports[b]["R_"+key],atol=1.e-10)
        z=prob(a)-prob(b)
        np.testing.assert_allclose(z.sum(0),[res[k] for k in ("half","micro","fp")],atol=1.e-10)
        cache.setdefault((a,b),[]).append(z)
        res.update(sole=res["half_only_plus"]-res["half_only_minus"])
        for k in ("T_micro","T_fp","T_half","pure","m14_half","m14","win","Rc_half"):
            res[k]=reports[a][k]-reports[b][k]
        yield dict(product=p,contrast=title,arm=a,ref=b,offset=offset,**res)


def intervals(contrasts,cache,blocks):
    res=[]
    counts=np.concatenate(blocks,axis=1)
    for (title,a,b),rows in aggregate(contrasts,("contrast","arm","ref")).items():
        assert len(rows)==12 and [r["offset"] for r in rows]==[0,32]*6
        z=np.concatenate(cache[a,b])
        assert z.shape==(1012,3)
        by=np.asarray([r["half"] for r in rows]).reshape(6,2)
        row=dict(contrast=title,arm=a,ref=b,half_o0=by[:,0].sum(),half_o32=by[:,1].sum(),
                 positive_products=(by.mean(1)>1.e-9).sum(),drop_best=by.sum()/2-by.mean(1).max())
        for k in rows[0]:
            if k not in ("product","arm","ref","offset","contrast"):
                row[k]=np.mean([r[k] for r in rows])*(1 if k in (*AVERAGE,"half_ratio") else 6)
        sim=(counts@z)/2
        for i,k in enumerate(("half","micro","fp")):
            assert np.isclose(z[:,i].sum()/2,row[k])
            row[k+"_lo"],row[k+"_hi"]=np.quantile(sim[:,i],[.025,.975])
        res.append(row)
    return res


def main():
    jobs=parents()[:len(TAGS)]
    assert [read(job)["key"] for job in jobs]==list(TAGS)
    by=[];contrasts=[];cache={};blocks=[]
    rng=np.random.default_rng(4803)
    for p in P:
        expired()
        raw={}
        for job in jobs:
            with parent_file(job,"by.csv").open() as f:
                raw.update({r["arm"]:r for r in csv.DictReader(f) if r["product"]==p})
        packed={}
        for offset in (0,32):
            dev,g,d=get(p,jobs,offset)
            if not offset:
                pos,tiny=labels(dev)
                block=np.zeros((BOOT,len(dev)),np.int16)
                for valid in (tiny,pos&~tiny,~pos):
                    n=int(valid.sum())
                    if n:
                        block[:,valid]=rng.multinomial(n,np.full(n,1/n),size=BOOT)
                blocks.extend([block,block])
            reports={}
            for k,(s,c,q,t) in d.items():
                rep=measures(dev,g,s,t,q,c)
                tag=f"{k}.o{offset}"
                if tag in raw:
                    for field,v in rep.items():
                        assert np.isclose(float(raw[tag][field]),v,atol=1.e-10,rtol=0)
                else:
                    assert "avg" in k
                    packed.update({tag+"."+field:arr for field,arr in dict(s=s,cal=c,q=q,t=t).items()})
                reports[k]=rep
                by.append(dict(product=p,arm=k,offset=offset,**{j:rep[j] for j in SCORES if j in rep}))
            contrasts.extend(pair_rows(p,dev,d,reports,offset,cache))
        np.savez_compressed(OUT/(p+".npz"),**packed)
        print(p,len(by),len(contrasts),flush=True)
    macro=reduce(by,("arm","offset"),AVERAGE)
    report=[]
    for (k,),vals in aggregate(macro,("arm",)).items():
        row=dict(arm=k,offsets=len(vals))
        assert len(vals)==(1 if "64" in k else 2)
        for field in SCORES:
            if field in vals[0]:
                x=[v[field] for v in vals]
                row[field]=np.mean(x)
                if field in ("R_half","R_fp","R_micro"):
                    row[field+"_o0"],row[field+"_o32"]=x
        report.append(row)
    out=intervals(contrasts,cache,blocks)
    table("by.csv",by)
    table("macro.csv",macro)
    table("averaged.csv",report)
    table("products.csv",contrasts)
    table("paired.csv",out)
    save("summary.json",dict(inputs=jobs,arms=len(report),pairs=len(out),draws=BOOT,seed=4803,
        design="Average within workpiece over two swaps. R30 on the same remaining 32. 64-containing cells offset 0 and no R.",
        boot="Within product x (tiny, other defect, normal) resample dev workpieces, keep offsets paired. Banks and T16 fixed.",
        score="Average two T16 z scores; max of 16 averaged values for T. Read locations from layer 11."))
    dump_metrics([metric("DINO48c","six-dev",r["arm"],"m14_half",r["m14_half"],"ratio","averaged.csv") for r in report])


if __name__=="__main__":
    main()
