"""D78a. Signed transfer, source-gated replacement and a paired assignment test."""
import numpy as np
from common import parent_file,save,expired
from scorecard import parents,read,table
from shiftphase.paired import VIEWS
from phasetransfer.prepare import RULES,CONDS,name
from phasetransfer.contrast78 import state,compare,aggregate,draw,exact,holm

OUTCOMES=("half","micro","pure")
ROUTES=(("mean","784"),("mean","672"),("784","mean"),("672","mean"))


def data(prior):
    cfg=read(prior)
    store={}
    groups=[]
    for k,p in enumerate(cfg["products"]):
        for mode in cfg["modes"]:
            with np.load(parent_file(prior,p+"."+mode+".npz")) as f:
                tiny=f["tiny"]
                if mode=="mean":
                    groups.extend([k]*int(tiny.sum()))
                    fixed=tiny
                np.testing.assert_array_equal(tiny,fixed)
                for t in RULES:
                    for r in CONDS:
                        for j in range(13):
                            a=dict()
                            for key in (*OUTCOMES,"cover","jcover","fp"):
                                v=f[name(mode,t,r,j)+"."+key]
                                a[key]=v[tiny] if key!="fp" else v.sum()
                            store.setdefault((mode,t,r,j),[]).append(a)
    g=np.array(groups)
    assert len(g)==213
    d={k:{v:(np.concatenate([a[v] for a in li]) if v!="fp" else sum(a[v] for a in li))
          for v in li[0]} for k,li in store.items()}
    return cfg["products"],g,d


def formats():
    for label,(u,v) in VIEWS.items():
        yield "center-"+label,[(0,u),(0,v)]
        yield label+"-center",[(u,0),(v,0)]
        yield label+"-opposite",[(u,v),(v,u)]
    yield "full-half",[(3,1),(4,2)]
    yield "half-full",[(1,3),(2,4)]
    yield "half-half",[(1,1),(2,2)]


def main():
    ps,g,d=data(parents()[0])
    b=draw(g)
    mainrows=[];tally=[];sides=[];by=[];test=[];pmf=[];stability=[];summ=[]
    vectors={}
    for (mode,t,r,j),a in d.items():
        if j or r=="QR":
            summ.append(dict(mode=mode,ruler=t,role=r if j else "base",view=j,
                             **{key:v.sum() for key,v in a.items()}))
    for default,other in ROUTES:
        for t in RULES:
            expired()
            for key in OUTCOMES:
                for fmt,pairs in formats():
                    roles=[(r,r) for r in CONDS] if fmt!="half-half" else [
                        ("Q","QR"),("R","QR"),("QR","R"),("QR","Q"),("R","Q"),("Q","R")]
                    for sr,tr in roles:
                        lab=dict(default_arm=default,alternative=other,ruler=t,source_role=sr,
                                 target_role=tr,endpoint=key,view=fmt)
                        vi=[];ex=[]
                        for i,j in pairs:
                            x,z=(d[mode,t,sr,i] for mode in (default,other))
                            y,a=(d[mode,t,tr,j] for mode in (default,other))
                            v,e=compare(g,x,z,y,a,key)
                            vi.append(v);ex.append(e)
                            if key=="half" and sr==tr=="QR":
                                sides.append(dict(**lab,start=i,end=j,**{k:u.sum() for k,u in v.items()},**e))
                        u=aggregate(vi)
                        row=dict(**lab,**{k:q.sum() for k,q in u.items()},**aggregate(ex))
                        row["vs_best"]=row["net"]-max(0,row["other"]-row["default"])
                        tally.append(row)
                        if t=="fit" and sr==tr=="QR" and key=="half":
                            mainrows.append(row)
                            vectors[default,other,fmt]=u
                            for k,p in enumerate(ps):
                                by.append(dict(**lab,product=p,n=sum(g==k),**{q:v[g==k].sum() for q,v in u.items()}))
                        if fmt!="center-half" or sr!=tr or sr!="QR" or t!="fit" or key!="half":
                            continue
                        stage=4*g+state(x)
                        w=vi[0]["source"]
                        assert np.array_equal(w,vi[1]["source"])
                        y1,y2=(d[default,t,tr,j] for j in (1,2))
                        outcome=sum(v["opportunity"].astype(int)-v["risk"] for v in vi)
                        for control,groups in [("product",g),("stage",stage),
                                  ("posthoc",16*stage+4*state(y1)+state(y2))]:
                            info,nz=exact(groups,w,outcome)
                            test.append(dict(**lab,control=control,**info))
                            pmf.extend(dict(**lab,control=control,**rec) for rec in nz)
                        for sign,val in [("unique",1),("both",2),("none",0)]:
                            mask=(vi[0]["rescue"].astype(int)+vi[1]["rescue"]==val)&w
                            stability.append(dict(**lab,rescue=sign,n=mask.sum(),
                                  loss_either=(mask&(vi[0]["loss"]|vi[1]["loss"])).sum(),
                                  loss_both=(mask&vi[0]["loss"]&vi[1]["loss"]).sum()))
    for control in ("product","stage"):
        compare_rows=[r for r in test if r["control"]==control and r["default_arm"]=="mean"]
        for r,p in zip(compare_rows,holm([a["p"] for a in compare_rows]),strict=True):
            r["holm"]=p
    for row in mainrows:
        v=vectors[row["default_arm"],row["alternative"],row["view"]]
        for k in ("net","jcover_net","cover_net"):
            row[k+"_lo"],row[k+"_hi"]=np.quantile(b@v[k],[.025,.975])
        lo=np.array([v["net"][g!=k].sum() for k in range(6)])
        row["drop_min"]=lo.min();row["drop_max"]=lo.max()
    for file,rows in [("main",mainrows),("views",tally),("sides",sides),("by",by),("exact",test),
                      ("pmf",pmf),("stability",stability),("arms",summ)]:
        table(file+".csv",rows)
    save("summary.json",dict(inputs=parents(),products=ps,tiny=len(g),seed=7801,draws=len(b),rows=len(tally)))


if __name__=="__main__":
    main()
