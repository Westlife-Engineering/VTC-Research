"""D78c. Native 672 controls the alarm. The alternative is a paid replacement of the location."""
import numpy as np
from common import parent_file,save,expired
from scorecard import parents,read,table
from phasetransfer.contrast78 import groups,draw,exact,expectation
from phasetransfer.prepare import RULES,CONDS,name
from shiftphase.design import SHIFTS
from shiftphase.paired import VIEWS

DEN=1260  # multiple of 30*6 and 14*6


def dist(x):
    return ((x%DEN-DEN//2)**2).sum(axis=1)


def score(pt,dy,dx):
    # Pixel centers in 15 subintervals per patch. Scale ratio 56/48=7/6.
    yx=np.stack(np.divmod(pt.astype(np.int64),720),axis=1)
    own=(2*yx+1)*(DEN//30)
    shift=np.array([dy,dx])*(DEN//14)
    uncorrected=own*7//6
    dst=(own-shift)*7//6+shift
    a,b=dist(own),dist(dst)
    scores=dict(projection=a-b,own=a,destination=-b,reverse=b-a,
                wrong=a-dist(dst+DEN//2),ignore=a-dist(uncorrected))
    return scores


def topk(z,k):
    if not k:
        return np.zeros(len(z))
    cut=np.sort(z)[-k]
    win=z>cut
    tie=z==cut
    return win.astype(float)+tie*(k-win.sum())/tie.sum()


def load(prior,p):
    result={}
    with np.load(parent_file(prior,p+".672.npz")) as src,np.load(parent_file(prior,p+".mean.npz")) as dst:
        for k in ("tiny","pos"):
            np.testing.assert_array_equal(src[k],dst[k])
        tiny=src["tiny"]
        pos=src["pos"]
        for t in RULES:
            for r in CONDS:
                for j in range(13):
                    first=name("672",t,r,j)+"."
                    tr=src[first+"tr"]
                    s=src[first+"score"]
                    alarm=s>tr.max()
                    ix=src[first+"ix"][:,0]
                    pt=src[first+"point"][:,0]
                    dy,dx=SHIFTS[j][1:] if "Q" in r else (0,0)
                    rank=score(pt,dy,dx)
                    rank["margin"]=(s-tr.max())/tr.std()
                    rank["low"]=-rank["margin"]
                    us=src[first+"half"]
                    np.testing.assert_array_equal(src[first+"micro"],alarm&tiny)
                    np.testing.assert_array_equal(src[first+"fp"],alarm&~pos)
                    yy,xx=np.divmod(pt.astype(int),720)
                    np.testing.assert_array_equal((yy//15)*48+xx//15,ix)
                    gate=(rank["projection"]>0)&alarm
                    d={k:np.zeros(len(gate)) for k in rank if k!="projection"}
                    for k in d:
                        d[k][alarm]=topk(rank[k][alarm],int(gate.sum()))
                        assert np.isclose(gate.sum(),d[k].sum()) and np.all(d[k]<=alarm)
                    # All choices are frozen before looking at the other route.
                    second=name("mean",t,r,j)+"."
                    alt=dst[second+"pure"]&alarm
                    y=alt.astype(int)-us
                    cov=alarm*(dst[second+"cover"]-src[first+"cover"])
                    d.update(gate=gate.astype(float),none=np.zeros(len(gate)),all=alarm.astype(float),
                             random=alarm*gate.sum()/max(1,alarm.sum()))
                    result[t,r,j]=dict(gates=d,alarm=alarm,tiny=tiny,pos=pos,default=us,
                                         y=y,cov=cov,own=rank["own"],standalone=dst[second+"half"])
    return result


def evaluate(rows,method):
    gate=rows["gates"][method]
    alarm,tiny,y=rows["alarm"],rows["tiny"],rows["y"]
    pos=rows["pos"]
    net=gate*y
    return dict(alarm=alarm*1,tiny_alarm=alarm&tiny,fp=alarm&~pos,baseline=rows["default"],
          standalone=rows["standalone"],paid=gate,paid_fp=gate*~pos,paid_tiny=gate*tiny,
          opportunity=y>0,risk=y<0,win=gate*(y>0),loss=gate*(y<0),net=net,
          result=rows["default"]+net,cover=gate*rows["cov"])


def main():
    prior=parents()[0]
    ps=read(prior)["products"]
    groupsby=[load(prior,p) for p in ps]
    g=np.repeat(np.arange(len(ps)),[len(a["fit","QR",0]["alarm"]) for a in groupsby])
    assert len(g)==506
    weights=draw(g,7807)
    methods=groupsby[0]["fit","QR",0]["gates"].keys()
    allrows=[];by=[];perm=[]
    for t in RULES:
        for r in CONDS:
            expired()
            for view,js in dict(zero=(0,),**VIEWS).items():
                if view=="zero" and (r!="Q" or t!="lock"):
                    continue
                label=dict(t=t,role=r,view=view)
                values={}
                for method in methods:
                    runs=[]
                    for j in js:
                        sub=[evaluate(p[t,r,j],method) for p in groupsby]
                        runs.append({k:np.concatenate([v[k] for v in sub]) for k in sub[0]})
                    values[method]={k:np.mean([v[k] for v in runs],axis=0) for k in runs[0]}
                for m,v in values.items():
                    row=dict(**label,method=m,**{k:q.sum() for k,q in v.items()})
                    if m not in ("all","none"):
                        assert np.isclose(row["paid"],values["gate"]["paid"].sum())
                    diff=values["gate"]["net"]-v["net"]
                    row["advantage"]=diff.sum()
                    row["lo"],row["hi"]=np.quantile(weights@diff,[.025,.975])
                    allrows.append(row)
                    if r=="Q" and t=="lock":
                        for i,p in enumerate(ps):
                            by.append(dict(**label,method=m,product=p,**{k:q[g==i].sum() for k,q in v.items()}))
                if r=="Q" and t=="lock" and view in ("zero","half"):
                    for j in js:
                        rows=[p[t,r,j] for p in groupsby]
                        join=lambda k:np.concatenate([a[k] for a in rows])
                        eligible=join("alarm")
                        gate=np.concatenate([a["gates"]["gate"] for a in rows])[eligible].astype(bool)
                        y=join("y")[eligible]
                        for ctrl,z in [("product",g),("own",g*DEN**2+join("own"))]:
                            info,_=exact(z[eligible],gate,2*y)
                            perm.append(dict(**label,index=j,control=ctrl,**info))
    table("projection.csv",allrows)
    table("local.csv",by)
    table("perm.csv",perm)
    save("summary.json",dict(inputs=parents(),n=len(g),seed=7807,draws=len(weights),denominator=DEN,
                             products=ps,methods=list(methods)))


if __name__=="__main__":
    main()
