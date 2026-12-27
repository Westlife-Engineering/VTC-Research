"""D76c. Diagnostic on pre-existing evidence only. Classifications after scoring."""
from collections import defaultdict
import csv
import numpy as np
from allocationtest.design import ARMS,data,split
from common import expired,parent_file,save
from contrast.score import P
from evidence.verify import mask_cells
from mapfusion.subpixel import move,SUB
from reexpand.dense import head,centers
from reexpand.rank import cell
from reservoir.guard import targets,scores
from reviewpath.cpu import Review
from reviewpath.live import style
from scorecard import parents,read,table,dump_metrics,metric
from validationcost.law import ranklaw,joint

N=56*SUB

def matrix(s,t,dev):
    draws=[]
    for a in (s,t):
        rank,w=ranklaw(a[-56:],30,2)
        v=a[dev,None]>rank
        draws.append((v,v@w))
    (x,px),(y,py)=draws
    both=((x@joint(s[-56:],t[-56:],30,2))*y).sum(1)
    assert np.all(both<=np.minimum(px,py)+1.e-10)
    return px,py,both


def get_scores(pt,indices,engine,truth,cache):
    out=[]
    for a,i in zip(pt,indices,strict=True):
        key=i,tuple(a)
        if key not in cache:
            points=engine(a,N,style(a,N,"inverse"))
            cache[key]=scores(points,truth[i],True)[1,1:3]
        out.append(cache[key])
    return np.array(out).T


def identify(arm,keep,anchor,touch,a,b):
    hit=(keep|~touch).all(1)
    orig=(anchor|~touch).all(1)
    both=hit&orig
    am=(a==b)
    bm=(a==b[:,::-1])
    matched=am.sum(1)+bm.sum(1)
    exact=am.all(1)
    swap=bm.all(1)
    assert ((matched==2)==(exact|swap)).all()
    changed=matched<2
    shared=np.take_along_axis(keep&anchor,cell(a),axis=1).all(1)
    yield "all",np.ones(len(a),bool)
    yield "all.gt",both
    yield "all.only_AA",orig&~hit
    yield "all.only_arm",hit&~orig
    yield "all.neither",~(orig|hit)
    yield "all.same",~changed
    yield "all.new",changed
    yield "gt.same",both&~changed
    yield "gt.new",both&changed
    yield "gt.ordered",both&exact
    yield "gt.swapped",both&swap
    yield "gt.one",both&(matched==1)
    yield "gt.neither",both&(matched==0)
    yield "gt.new.both_AA_peaks",both&changed&shared
    yield "gt.new.not_both_AA_peaks",both&changed&~shared
    yield "gt.new.first_same",both&changed&am[:,0]
    yield "gt.new.first_changed",both&changed&~am[:,0]


def analyze(p,job,part,model,k,expected,cache,engine,truth,hit):
    first,hidden,support=part
    stem=p+"."+str(k)
    meta=read(job,stem+".json")
    assert split(*part,k,read(job)["jobs"][k],p)[2]==meta
    tiny=np.flatnonzero([r["tiny"] for r in first[16:]])
    dev=tiny+16
    assert len(tiny)==len(hit)
    def summarize(pt):
        return get_scores(pt,tiny,engine,truth,cache)
    result=[]
    with np.load(parent_file(job,stem+".npz")) as z:
        anchor=np.unpackbits(z["A.mask"],axis=1)[8+dev].astype(bool)
        ix0=z["AA.ix"][dev]
        s0=z["AA.s"]
        tr0=z["AA.third"][dev]
        pt0=z["AA.point"][dev]
        q0,v0=summarize(pt0)
        direct0=summarize(move(ix0,56,np.zeros((*ix0.shape,2),int)))[0]
        for key in ARMS[1:]:
            expired()
            keep=np.unpackbits(z[key[0]+".mask"],axis=1)[8+dev].astype(bool)
            s=z[key+".s"]
            x,y,both=matrix(s,s0,dev)
            ix=z[key+".ix"][dev]
            third=z[key+".third"][dev]
            near=z[key+".near"][dev].astype(float)
            for j in range(2):
                for l in range(2):
                    same=ix[:,j]==ix0[:,l]
                    np.testing.assert_array_equal(tr0[same,l],third[same,j])
            def point(value):
                return centers((near-value[:16].mean())/value[:16].std(),ix,third,56,model)
            pt=point(s)
            np.testing.assert_array_equal(pt,z[key+".point"][dev])
            q,v=summarize(pt)
            direct=summarize(move(ix,56,np.zeros((*ix.shape,2),int)))[0]
            held=point(s0)
            fixed=summarize(held)[0]
            ordered=(ix0==ix).all(1)
            unflip=np.where(ordered[:,None],pt,pt[:,::-1])
            moved=(unflip!=pt0).any(1)
            same_set=np.all(np.sort(ix,axis=1)==np.sort(ix0,axis=1),axis=1)
            pos=both*np.maximum(q-q0,0.)
            neg=both*np.maximum(q0-q,0.)
            vals=dict(count=np.ones(len(q)),common=both,pure=q-q0,cover=v-v0,half=x*q-y*q0,shared=pos-neg,
                      up=pos,down=neg,left=(x-both)*q,right=(y-both)*q0,shared_cover=both*(v-v0),
                      no_head=both*(direct-direct0),std_AA=both*(fixed-q0),scale=both*(q-fixed),
                      std_AA_shift=(held!=pt).any(1),same_set_shift=same_set&moved,
                      order_only=same_set&~moved&(q!=q0))
            rec=expected[p,k,key]
            for name,idx in (("half","half"),("shared","half_common"),("left","half_only_plus"),
                             ("right","half_only_minus"),("pure","pure")):
                np.testing.assert_allclose(vals[name].sum(),float(rec[idx]),rtol=0,atol=1.e-9)
            for label,mask in identify(key,keep,anchor,hit,ix0,ix):
                row=dict(arm=key,product=p,fold=k,group=label)
                row.update({name:d[mask].sum() for name,d in vals.items()})
                assert abs(row["half"]-row["shared"]-row["left"]+row["right"])<1.e-9
                result.append(row)
    return result


def totals(data,keys,folds):
    groups=defaultdict(list)
    for r in data:
        groups[tuple(r[key] for key in keys)].append(r)
    output=[]
    for a,rows in groups.items():
        num=1 if "fold" in keys else len(folds)
        assert len(rows)==num*(1 if "product" in keys else 6)
        r=dict(zip(keys,a,strict=True))
        for key in rows[0]:
            if key not in ("arm","product","fold","group"):
                r[key]=sum(x[key] for x in rows)/num
        output.append(r)
    return output


def main():
    pool,pre,history,source=parents()[:4]
    info=read(source)
    assert info["pool"]==pool and info["jobs"]==read(history)["jobs"][:8] and info["arms"]==list(ARMS)
    with parent_file(source,"pairwise.csv").open() as f:
        expected={(r["product"],int(r["fold"]),r["arm"]):r for r in csv.DictReader(f) if r["ref"]=="AA"}
    first=info["source"]
    folds=info["folds"]
    assert folds in ([0],list(range(8)))
    engine=Review()
    out=[]
    for p in P:
        parts=data(info["jobs"][0],pool,p)
        dev=parts[0][16:]
        hit=mask_cells([r for r in dev if r["tiny"]],28)>0
        truth=targets(dev)
        model=head(read(first)["fit"],p)
        cache={}
        for k in folds:
            job=first if k==0 else info["extra"][p]
            out.extend(analyze(p,job,parts,model,k,expected,cache,engine,truth,hit))
        print(p,len(cache),flush=True)
    table("full.csv",out)
    table("products.csv",totals(out,("arm","product","group"),folds))
    table("folds.csv",totals(out,("arm","fold","group"),folds))
    main=totals(out,("arm","group"),folds)
    table("diagnosis.csv",main)
    dump_metrics([metric("DINO76","six-dev",r["arm"],"shared_gt_new",r["shared"],"items","diagnosis.csv")
                  for r in main if r["group"]=="gt.new"])
    save("summary.json",dict(source=source,folds=folds,comparison="relative to AA among tiny dev only",
         area=2048,engine=engine.meta,labels="Post-prediction partitions. Each product count averaged across support sets."))
if __name__=="__main__":
    main()
