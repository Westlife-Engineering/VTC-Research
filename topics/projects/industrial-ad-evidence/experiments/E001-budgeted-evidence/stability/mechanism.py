"""W03. Paired exact source-label diagnostics and crossed perturbations of the 16-fit protocol."""
from collections import Counter
from math import comb
from itertools import combinations,product
import csv
import numpy as np
from common import PRODUCTS,EXPAND,parent_file,expired,save
from evidence.verify import groups
from scorecard import parents,read,table
from stability.shift import H02,refit,FIX

W02="20261226T210438Z-gpu39-ba86adf872934ce7a0f77916570054f4"
P=PRODUCTS+EXPAND


def csvdata(name):
    with parent_file(W02,name+".csv").open() as f:
        return {(r["product"],r["arm"]):r for r in csv.DictReader(f)}


def p_rank(z):
    # Twice-centred rank sums. Every 16-subset is counted once.
    z=list(map(int,z))
    d=[Counter() for _ in range(17)]
    d[0][0]=1
    for i,v in enumerate(z):
        for r in range(min(i+1,16),0,-1):
            for t,c in d[r-1].items():
                d[r][t+v]+=c
    den=comb(len(z),16)
    assert sum(d[16].values())==den and sum(z)==0
    bound=abs(sum(z[:16]))
    return sum(c for t,c in d[16].items() if abs(t)>=bound)/den


def joint(a,b):
    """Conditional null for the two dev FP counts. No ties permitted."""
    n=len(a)
    m=n-16
    assert len(set(a))==n==len(set(b))
    den=comb(n,16)
    def prefixes(x):
        v=[0]
        for i in np.argsort(-x):
            v.append(v[-1]|(1<<int(i)))
        return v[:m+2]
    pa,pb=prefixes(a),prefixes(b)
    # FP >= k iff none of the k highest normal scores were assigned to fit.
    tails=np.array([[comb(n-bin(i|j).count("1"),16) for j in pb] for i in pa],dtype=object)
    pmf=tails[:-1,:-1]-tails[:-1,1:]-tails[1:,:-1]+tails[1:,1:]
    assert pmf.min()>=0 and pmf.sum()==den
    xa=int((a[16:]>max(a[:16])).sum())
    xb=int((b[16:]>max(b[:16])).sum())
    x,y=np.indices(pmf.shape)
    assert int((pmf*x).sum())*17==int((pmf*y).sum())*17==m*den
    r=2*np.argsort(np.argsort(a))-(n-1)
    s=2*np.argsort(np.argsort(b))-(n-1)
    out=dict(n=m,assignments=den,fp392=xa,fp672=xb,expected_fp=m/17,
             fp392_ge=tails[xa,0]/den,fp672_ge=tails[0,xb]/den,
             difference_abs_ge=pmf[abs(y-x)>=abs(xb-xa)].sum()/den,
             auc392=.5-r[:16].sum()/(32*m),auc672=.5-s[:16].sum()/(32*m),
             rank392_abs_ge=p_rank(r),rank672_abs_ge=p_rank(s),rankdiff_abs_ge=p_rank(s-r))
    out["fp672_six"]=min(1,6*out["fp672_ge"])
    out["contrast_six"]=min(1,6*out["difference_abs_ge"])
    out["rankdiff_six"]=min(1,6*out["rankdiff_abs_ge"])
    return out


def factorial(p,first,last,g,prior):
    n=len(first)
    keep=np.array(list(combinations(range(16),14)))
    def z(x):
        fit=x[keep]
        return (x-fit.mean(1,keepdims=True))/fit.std(1,keepdims=True)
    xd,yd=z(first),z(last)
    x,y=np.broadcast_to(first,xd.shape),np.broadcast_to(last,xd.shape)
    old=np.abs(x-x[:,:16].max(1,keepdims=True))<=1
    new=np.abs(xd-np.take_along_axis(xd,keep,axis=1).max(1,keepdims=True))<=1
    base=np.where(old,(x+y)/2,x)
    flags=base>base[:,:16].max(1,keepdims=True)
    allfit=refit(first,last,keep)["band"]
    neg,pos=g["neg"],g["pos"]
    tiny=pos[g["tiny"][pos]]
    first_out=~(keep==np.argmax(first[:16])).any(1)
    last_out=~(keep==np.argmax(last[:16])).any(1)
    band_out=~(keep==np.argmax(base[0,:16])).any(1)
    assert first_out.sum()==last_out.sum()==band_out.sum()==15
    subsets=dict(all=np.ones(len(keep),bool),first_max_in=~first_out,first_max_out=first_out,
                 second_max_in=~last_out,second_max_out=last_out,band_max_in=~band_out,band_max_out=band_out)
    output=[]
    for route,scale,threshold in product((0,1),repeat=3):
        action=new if route else old
        a,b=(xd,yd) if scale else (x,y)
        score=np.where(action,(a+b)/2,a)
        subset=np.take_along_axis(score,keep,axis=1) if threshold else score[:,:16]
        alarm=score>subset.max(axis=1,keepdims=True)
        if route==scale==threshold==1:
            assert np.array_equal(score,allfit[0]) and np.array_equal(action,allfit[1])
        for condition,incl in subsets.items():
            data=dict(product=p,route=route,scale=scale,threshold=threshold,condition=condition,n=int(incl.sum()))
            for key,ix in (("fp",neg),("tp",pos),("micro",tiny),("calls",np.arange(16,n))):
                original,perturbed=(old,action) if key=="calls" else (flags,alarm)
                origin=original[incl][:,ix]
                val=perturbed[incl][:,ix]
                count=val.sum(1)
                data[key]=float(count.mean())
                data[key+"_up"]=float((val&~origin).sum(1).mean())
                data[key+"_down"]=float((origin&~val).sum(1).mean())
                data[key+"_flips"]=float((origin!=val).sum(1).mean())
                assert data[key+"_flips"]==float(((val&~origin)|(~val&origin)).sum(1).mean())
                if route==scale==threshold and condition=="all":
                    check=prior[key+("_14" if route else "_16")]
                    assert abs(data[key]-float(check))<1e-10
            output.append(data)
    return output


def aggregate(rows):
    out=[]
    for route,scale,threshold in product((0,1),repeat=3):
        part=[r for r in rows if (r["route"],r["scale"],r["threshold"],r["condition"])==(route,scale,threshold,"all")]
        assert len(part)==6
        out.append(dict(route=route,scale=scale,threshold=threshold,
                        **{k:sum(d[k] for d in part) for k in part[0] if k not in ("route","scale","threshold","condition","n","product")}))
    return out


def deleted(src,prev):
    results=[]
    for omit in ("none",)+P:
        q=[p for p in P if p!=omit]
        for arm in FIX:
            for pop in ("train16","train14","test14"):
                out=dict(drop=omit,arm=arm,threshold=pop)
                for key,size in (("tp","n_all"),("micro","n_tiny"),("fp","n_normal")):
                    values=[float(prev[p,arm][key+"_16"] if pop=="train16" else
                                  src[p,arm][key+"_from_"+pop[:-2]]) for p in q]
                    ns=[int(src[p,arm][size]) for p in q]
                    out[key]=sum(values)
                    out[size]=sum(ns)
                    out[key+"_macro"]=float(np.mean(np.divide(values,ns)))
                results.append(out)
    return results


def main():
    assert parents()==[W02,H02]
    src=csvdata("source")
    prev=csvdata("delete")
    results=[]
    changes=[]
    for p in P:
        expired()
        rows,h,g,_=groups(p)
        d=read(H02,p+".json")
        assert d["ids"]==[r["id"] for r in rows+h]
        a,b=[np.array(d["scores"]["b20/"+key])[:len(rows)] for key in FIX]
        ix=np.r_[np.arange(16),g["neg"]]
        r=joint(a[ix],b[ix])
        for key,arm in zip(("392","672"),FIX):
            assert abs(r["auc"+key]-float(src[p,arm]["dev_over_fit"]))<1e-10
            assert r["fp"+key]==int(prev[p,arm]["fp_16"])
        results.append(dict(product=p,**r))
        changes.extend(factorial(p,a,b,g,prev[p,"band"]))
    total=aggregate(changes)
    leave=deleted(src,prev)
    table("source-null.csv",results)
    table("cross.csv",changes)
    table("cross-total.csv",total)
    table("leave.csv",leave)
    save("summary.json",dict(exact=results,fit_perturbations=total,
         conditions="16 vs N normals within product under exchangeable labeling; descriptive post hoc checks",
         scope="W02 development readouts only. No independent calibration or reserved group scores."))


if __name__=="__main__":
    main()
