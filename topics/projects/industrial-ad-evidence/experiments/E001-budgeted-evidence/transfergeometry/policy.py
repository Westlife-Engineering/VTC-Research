"""DINO38f. Freeze both cutoffs. Upper bound from previous acquisition policy, now applied after displacement."""
from collections import defaultdict
import numpy as np
from common import expired,parent_file
from scorecard import table
from transfergeometry.signals import cues

def controls(z,cut):
    far=z["dist"]>cut
    mid=far&(z["dist"]<=100)
    small=z["gap"]<=1.
    direction=z["axial"]>0.
    return dict(far=far,mid=mid,long=far&~mid,small=small&far,axis=direction&far,both=far&(z["weak"]>0),
        midSmall=mid&small,midAxis=mid&direction,midLarge=mid&~small,midCross=mid&~direction)

def summarize(z,cut):
    base=z["base"];alt=z["chosen"]
    truth,alert,y=[z[key].astype(bool) for key in ("tiny","alert","y")]
    rules=controls(z,cut)
    far=rules["far"]
    assert np.array_equal(alt[~far],base[~far])
    delta=alt-base
    assert not delta[~truth,:3].any() and not delta[~y].any()
    for name,v in rules.items():
        domain=rules["mid"] if name.startswith("mid") and name!="mid" else far
        assert not np.any(v&~domain)
        a=domain&alert
        b=v&alert
        inside=delta[v].sum(0)
        joint=delta[b].sum(0)
        ref=delta[domain].sum(0)*v.sum()/max(domain.sum(),1)
        null=delta[a].sum(0)*b.sum()/max(a.sum(),1)
        d=dict(rule=name,n=truth.sum(),tp=(alert&truth).sum(),fp=(alert&~y).sum(),pool=domain.sum(),
            chosen=v.sum(),active=b.sum(),tiny=(truth&v).sum(),alert_tiny=(truth&b).sum(),
            half=base[:,1].sum(),alert_half=base[alert,1].sum(),gain=(delta[b,1]>0).sum(),loss=(delta[b,1]<0).sum(),
            cap=base[:,2].sum(),both=base[:,6].sum(),base_ends=base[alert,6].sum(),
            macro=inside[2]/truth.sum(),macro_joint=joint[2]/truth.sum(),
            macro_half=inside[1]/truth.sum(),macro_alert=joint[1]/truth.sum())
        for j,k in ((0,"hits"),(1,"half"),(2,"cov"),(6,"ends"),(7,"ends_half")):
            for x,q in (("geo",inside),("random",ref),("live",joint),("matched",null)):
                d[x+"_"+k]=q[j]
        yield d

def pooled(rows):
    blocks=defaultdict(list)
    for r in rows:
        blocks[tuple(r[k] for k in ("high","path","light","rule"))].append(r)
    results=[]
    for (high,path,light,rule),v in blocks.items():
        d=dict(high=high,path=path,light=light,rule=rule)
        for k in v[0]:
            if k in d or k=="product": continue
            a=np.array([r[k] for r in v])
            d[k]=np.mean(a) if k.startswith("macro") else np.sum(a)
            if k in ("macro","macro_joint","macro_half","macro_alert"):
                d[k+"_min"]=(a.sum()-a.max())/(len(v)-1)
                d[k+"_max"]=(a.sum()-a.min())/(len(v)-1)
        results.append(d)
    return results

def tables(by):
    rows=pooled(by)
    table("by.csv",by)
    table("policy.csv",rows)
    kept="high path light rule n tp fp chosen active tiny alert_tiny half alert_half geo_half random_half live_half matched_half gain loss geo_cov live_cov geo_ends live_ends macro macro_min macro_alert macro_alert_min".split()
    table("focus.csv",[{k:r[k] for k in kept} for r in rows if r["rule"] in ("far","mid","long","small","axis","midSmall","midAxis")])
    table("product.csv",[r for r in by if r["rule"] in ("far","mid")])
    return len(rows)

def switched(a,b,pick):
    return {k:np.where(pick.reshape((-1,)+(1,)*(a[k].ndim-1)),b[k],a[k]) for k in a}

def real(job,p):
    z={}
    keep="tiny alert y base chosen dist gap axial weak".split()
    for path in ("first","high","blend","mix"):
        with np.load(parent_file(job,f"{p}.8x0.784.{path}.npz")) as f:
            z[path]={k:f[k] for k in keep}
            if path=="first":
                need=f["need"]
                loc=f["loc"]
    # Peak gap refers to the original pair on the first map. For mix the
    # direction should also use that original pair rather than a synthetic ray.
    for key in ("gap","axial","weak"):
        z["mix"][key]=z["first"][key]
    # Recover actual grid cells, not displaced loc, for the high-acquisition decision.
    a,b=np.divmod(loc,300)
    d=np.hypot(a[:,0]//15-a[:,1]//15,b[:,0]//15-b[:,1]//15)*1024/20
    wide=d>100
    z["need"]=switched(z["first"],z["blend"],need)
    z["rayTop"]=switched(z["mix"],z["blend"],need)
    z["farWide"]=switched(z["mix"],z["blend"],need|(wide&z["first"]["alert"]))
    z["guardWide"]=switched(z["mix"],z["blend"],need|(wide&z["first"]["alert"]&(z["first"]["gap"]<=1)))
    return z
