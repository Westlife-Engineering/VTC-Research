"""DINO43d. Keep folds and products paired when comparing a variable compute policy."""
from collections import defaultdict
import csv
import numpy as np
from common import expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from reexpand.allocation import margin,options,labels
from reexpand.budget import PRIMARY,policy
from reexpand.folds import design
from reexpand.router import LOW,HIGH
from reexpand.stage import Route
from scorecard import parents,read,table,metric,dump_metrics
from validationcost.law import joint,ranklaw

BENCH={
   "native588":"s588.b12","native11":"s784.b11","native12":"s784.b12",
   "phase98":LOW.name,"phase196":Route(784,12,3,12,196,"phase").name,"phase392":HIGH.name,
   "mean11":Route(784,11,3,11,392,"mean").name,"mean12":Route(784,12,3,12,392,"mean").name,
   "restored":Route(784,12,3,11,392,"mean").name}
DIAG=("selected","selected_normal","selected_positive","selected_tiny","positions","m14","m14_half","m14_cover",
    "random_m14","random_m14_half","win","T_micro","T_fp","T_half","T_gain_half","R_micro","R_fp","R_half","Rc_half",
    "R_cover","R_random_half","R_random_micro","R_random_fp","R_query_half","R_pool_half","R_gain_half","pure_half",
    "pure_gain_half","pure_cover")
FIX=("positions","m14","m14_half","m14_cover","win","T_micro","T_fp","T_half2048","R30_micro","R30_fp","R30_half2048",
      "R30c_half2048","R30_cover2048","pure","R30_fpr","R30_ratio","R30_all_half2048","R30_ends_half2048")
GROUPS=("all","others")


def aggregate(items,by):
    d=defaultdict(list)
    for a in items:
        d[tuple(a[k] for k in by)].append(a)
    return d


def load(run,fields,by=False):
    with parent_file(run,"by.csv" if by else "macro.csv").open() as f:
        return [dict(arm=r["arm"],fold=int(r["fold"]),**({"product":r["product"]} if by else {}),
                       **{name:float(r[name]) for name in fields}) for r in csv.DictReader(f)]


def avg(items,fields,group=("arm",),extremes=()):
    out=[]
    for keys,data in aggregate(items,group).items():
        assert {v["fold"] for v in data}==set(range(8)) and len(data)==8
        row=dict(zip(group,keys,strict=True))
        for scope in GROUPS:
            a=[v for v in data if scope=="all" or v["fold"]>0]
            d=dict(**row,scope=scope)
            for k in fields:
                x=np.array([v[k] for v in a])
                d[k]=x.mean()
                if k in extremes:
                    d[k+"_min"]=x.min()
                    d[k+"_max"]=x.max()
                    d[k+"_positive"]=(x>1.e-9).sum()
            out.append(d)
    return out


def joint_delta(pos,tiny,a,b):
    # Each candidate consists of dev score, support-external pool scores and quality.
    x,c,u=a
    y,d,v=b
    ax,px=ranklaw(c,30,2)
    ay,py=ranklaw(d,30,2)
    w=joint(c,d,30,2)
    fx=x[:,None]>ax
    fy=y[:,None]>ay
    ex,ey=fx@px,fy@py
    common=((fx@w)*fy).sum(1)
    assert np.all(common<=np.minimum(ex,ey)+1.e-12)
    onlyx=ex-common
    onlyy=ey-common
    assert min(onlyx.min(),onlyy.min())>=-1.e-12
    diff=ex-ey
    res=dict(fp=diff[~pos].sum(),micro=diff[tiny].sum(),tp=diff[pos].sum(),
             micro_up=onlyx[tiny].sum(),micro_down=onlyy[tiny].sum(),fp_up=onlyx[~pos].sum(),fp_down=onlyy[~pos].sum())
    for j,key in ((1,"half"),(2,"cover")):
        lhs=ex@u[:,j]
        rhs=ey@v[:,j]
        both=common@(u[:,j]-v[:,j])
        plus=onlyx@u[:,j]
        minus=onlyy@v[:,j]
        assert np.isclose(lhs-rhs,both+plus-minus)
        res[key+"_left"]=lhs
        res[key+"_right"]=rhs
        res[key]=lhs-rhs
        res[key+"_common"]=both
        res[key+"_only_plus"]=plus
        res[key+"_only_minus"]=minus
        if j==1:
            res["half_up"]=plus+common@(u[:,j]*(1-v[:,j]))
            res["half_down"]=minus+common@(v[:,j]*(1-u[:,j]))
            res["half_ratio"]=(lhs-rhs)/tiny.sum()
            assert np.isclose(res["half_up"]-res["half_down"],lhs-rhs)
    return res


def comparisons(run,fixed,p,fold):
    rows,h,g,refs=groups(p)
    meta=read(fixed,p+".json")
    assert meta["ids"]==[v["id"] for v in rows+h] and len(meta["rest"])==56
    stop=len(rows)
    sel=slice(16,stop)
    pos,tiny=labels(rows[sel])
    data={}
    with np.load(parent_file(fixed,p+".npz")) as f:
        for k,r in BENCH.items():
            v=f[r+".s"]
            data[k]=v[sel],v[-56:],f[r+".q"][:,1]
    with np.load(parent_file(run,p+".npz")) as actions:
        take=actions["maxHigh.4"]
    low=data["phase98"]
    high=data["phase392"]
    with np.load(parent_file(fixed,p+".npz")) as f:
        s=np.where(take,margin(f[HIGH.name+".s"]),margin(f[LOW.name+".s"]))
        np.testing.assert_array_equal(take,f["aligned"].max(1)>np.sort(f["aligned"][:16].max(1))[-4])
    data["primary"]=s[sel],s[-56:],np.where(take[sel,None],high[2],low[2])
    out=[]
    for k,v in data.items():
        for other in ("primary","phase98","mean11","mean12"):
            if k==other or (other!="primary" and k not in ("native588","native11","native12","phase392","phase196")):
                continue
            z=joint_delta(pos,tiny,data[other],v)
            out.append(dict(arm=other,ref=k,fold=fold,product=p,**z))
    return out,meta


def pool(items):
    z=[k for k in items[0] if k not in ("arm","ref","product","fold")]
    out=[]
    for keys,data in aggregate(items,("arm","ref","fold")).items():
        assert [v["product"] for v in data]==list(P)
        d=dict(zip(("arm","ref","fold"),keys,strict=True))
        for k in z:
            x=np.array([v[k] for v in data])
            d[k]=x.mean() if k=="half_ratio" else x.sum()
            if k=="half":
                d["positive_products"]=(x>1.e-9).sum()
                d["worst5"]=x.sum()-x.max()
        out.append(d)
    return out,z+["positive_products","worst5"]


def main():
    runs=parents()[:8]
    by=[];fixed=[];adaptive=[];products=[]
    group_ids=defaultdict(list)
    for fold,run in enumerate(runs):
        expired()
        cfg=read(run)
        base=cfg["fixed"]
        assert read(base)["fold"]==fold==cfg["fold"] and cfg["primary"]==PRIMARY
        fixed+=load(base,FIX)
        adaptive+=load(run,DIAG)
        products.extend(r for r in load(run,DIAG,True) if r["arm"]==PRIMARY)
        for p in P:
            rows,meta=comparisons(run,base,p,fold)
            group_ids[p].append((set(meta["refs"]),set(meta["rest"])))
            by+=rows
        print(fold,len(by),flush=True)
    for p,seq in group_ids.items():
        all_ids=set().union(*(s for s,t in seq))
        assert len(all_ids)==64
        assert all(len(s)==8 and t==all_ids-s for s,t in seq)
    pairs,fields=pool(by)
    mainrows=[r for r in adaptive if r["arm"]==PRIMARY]
    for r in pairs:
        who=r["fold"]
        right=next(v for v in fixed if v["arm"]==BENCH[r["ref"]] and v["fold"]==who)
        assert np.isclose(r["half_right"],right["R30_half2048"])
        if r["arm"]=="primary":
            a=mainrows[who]
            for key,b,z in (("half","R_half","R30_half2048"),("micro","R_micro","R30_micro"),("fp","R_fp","R30_fp")):
                assert np.isclose(r[key],a[b]-right[z])
    summary=avg(pairs,fields,("arm","ref"),("half","half_common","micro","fp","half_ratio"))
    for name,data in (("fixed",avg(fixed,FIX,extremes=("R30_half2048","R30_fp"))),("fixed-folds",fixed),
            ("adaptive",avg(adaptive,DIAG,extremes=("R_gain_half","pure_gain_half"))),
            ("adaptive-margin",[r for r in avg(adaptive,DIAG,extremes=("R_gain_half","pure_gain_half"))
                                if r["arm"].endswith("margin")]),
            ("primary",mainrows),("primary-products",avg(products,DIAG,("arm","product"),("R_gain_half",))),
            ("changes",summary),("by",by),("pairs",pairs)):
        table(name+".csv",data)
    dump_metrics([metric("DINO43d",v["scope"],v["arm"]+"-vs-"+v["ref"],"R30_delta_half",v["half"],"items","changes.csv")
                  for v in summary if v["arm"]=="primary"])
    save("summary.json",dict(sources=runs,primary=PRIMARY,bench=BENCH,
         scope="Others omits fold 0 (original 8). Same dev, T16, G02 and different overlapping pools in remaining folds.",
         conventions="Expected counts. m14, ratios and FPR product equal. Positive folds counts include strict gains >1e-9.",
         rule="Paired, rank 2 among 30 drawn without replacement from 56 disjoint donors per product."))


if __name__=="__main__":
    main()
