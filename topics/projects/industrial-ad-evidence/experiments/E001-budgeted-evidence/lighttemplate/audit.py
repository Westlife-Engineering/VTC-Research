"""D60a2. Selection audit with native mask area and repeated-light scene weights."""
from collections import defaultdict
import numpy as np
from common import expired,parent_file,save
from crossdata.records import CATS,LOCK,V03,samples
from lighttemplate.selection import SIZES
from scorecard import parents,read,table,metric,dump_metrics
from shiftlight.score import load
from vten.maskaudit import masks


def truth(d,dev):
    n=len(dev)
    native=np.zeros((n,784))
    dense=np.zeros((n,3136))
    area=np.zeros(n)
    shape=np.zeros(n)
    h,w=int(d["height"]),int(d["width"])
    for i in np.flatnonzero(d["y"]):
        expired()
        m=masks(dev[i])
        assert len(m)==d["size"][i,0]
        y,x=np.divmod(m,w)
        a,b=np.ptp(y)+1,np.ptp(x)+1
        area[i]=3136*len(m)/(h*w)
        shape[i]=max(a,b)/min(a,b)
        for g,t in ((28,native),(56,dense)):
            ix=(2*y+1)*g//(2*h)*g+(2*x+1)*g//(2*w)
            t[i]=np.bincount(ix,minlength=g*g)/len(m)
    np.testing.assert_allclose(native,dense.reshape(n,28,2,28,2).sum((2,4)).reshape(n,784))
    return native,dense,area,shape


def merged(scene,summary):
    out=defaultdict(list)
    prod=defaultdict(list)
    for meta,y in scene:
        selector=["all",meta["product"]]
        if meta["product"]!="vial":
            selector.append("no_vial")
        selector.append("wide4" if meta["product"]=="sheet_metal" else "other_aspect")
        typ=meta["group"]
        groups=[typ]
        if typ=="tiny":
            groups.extend(("le1" if meta["area"]<=1 else "1to4" if meta["area"]<=4 else "gt4",
                           "elongated" if meta["ratio"]>=3 else "short"))
        for arm,z in y.items():
            name,k,cond=arm
            for scope in selector:
                for group in groups:
                    out[scope,group,name,k,cond].append(z)
            if typ=="tiny":
                for base in ("original","add","offset","shuffle"):
                    if name=="subtract":
                        alt=y[base,k,cond]
                        for scope in selector:
                            prod[scope,base,k,cond].append({key:z[key]-alt[key] for key in z})
    levels=[];details=[];paired=[]
    for (scope,group,arm,k,cond),fields in out.items():
        n=len(fields)
        row=dict(scope=scope,group=group,arm=arm,k=k,condition=cond,n=n)
        for key in fields[0]:
            val=np.array([v[key] for v in fields])
            row[key]=val.sum() if key.startswith("count_") else val.mean()
        if group=="tiny":
            levels.append(row)
        if scope=="all" and (group=="tiny" or arm in ("original","subtract")):
            details.append(row)
    for (scope,base,k,cond),x in prod.items():
        v=np.array([d["cover"] for d in x])
        row=dict(scope=scope,base=base,k=k,condition=cond,n=len(x),plus=(v>1.e-10).sum(),minus=(v< -1.e-10).sum(),
                 remaining=(v.sum()-v.max())/max(1,len(v)-1))
        for key in x[0]:
            vals=np.array([r[key] for r in x])
            row[key]=vals.sum() if key.startswith("count_") else vals.mean()
        paired.append(row)
    return levels,details,paired


def product(p,sel,geo):
    _,rows=samples(p)
    d=load(geo,p)
    assert read(sel,p+".json")["ids"]==[r["id"] for r in rows]
    reg=d["reg"]
    take=d["take"]
    dev=rows[16:]
    n=len(dev)
    assert take.shape[0]*take.shape[1]==n and np.all(take[:,0]==reg[take[:,0]])
    for f in ("tiny","y"):
        np.testing.assert_array_equal(d[f],d[f][reg])
    mask,patch,area,shape=truth(d,dev)
    ii=np.arange(n)
    other=(d["lights"][:,None]==d["lights"][None,:])&(~np.eye(n,dtype=bool))
    assert np.all(other.sum(1)==len(take)-1)
    weight=other.astype(float)/(len(take)-1)
    scenes=[]
    for j in take[:,0]:
        sub="tiny" if d["tiny"][j] else "other" if d["y"][j] else "normal"
        scenes.append((dict(product=p,id=d["ids"][j],group=sub,area=area[j],ratio=shape[j]),{}))
    records=[]
    with np.load(parent_file(sel,p+".npz")) as data:
        template=data["template"]
        assert template.shape==(784,)
        for name in data.files:
            if name in ("template","loo"):
                continue
            z=data[name][16:].astype(int)
            for k in SIZES:
                keep=z<k
                assert (keep.sum(1)==k).all()
                native=(keep*mask).sum(1)
                if name in ("original","norm","original_lock"):
                    arm="locked" if name=="original_lock" else "live"
                    np.testing.assert_array_equal(keep,d[arm+str(k)+".keep"])
                    np.testing.assert_allclose(native,d[arm+str(k)+".fine"][:,0]/np.maximum(1,d["size"][:,0]))
                borrowed=weight@keep.astype(float)
                fields=dict(cover=native,reg_truth=(keep*mask[reg]).sum(1),fixed=(keep[reg]*mask).sum(1),
                    count_half=native>=.5,count_any=native>0,borrow=(borrowed*mask).sum(1),
                    rank=(z*mask).sum(1)/783,normal_map=(keep*template).sum(1)/k,
                    scene_overlap=(keep*borrowed).sum(1)/k,retained=(keep&keep[reg]).sum(1)/k,
                    changes=(keep!=keep[reg]).sum(1)/2,hot=(keep*np.abs(d["light"]-d["light"][reg])).sum(1)/k)
                fields["paired_net"]=fields["cover"]-fields["borrow"]
                for tag in ("b11","b12"):
                    patch_ids=d[tag+".ix"]
                    cells=patch_ids//112*28+patch_ids%56//2
                    selected=keep[ii[:,None],cells]
                    good=patch[ii[:,None],patch_ids]>0
                    goodcells=mask[ii[:,None],cells]>0
                    fields.update({f"count_{tag}_"+k0:v for k0,v in dict(correct=good.sum(1),
                        protected=(selected&good).sum(1),wrong=(selected&~good).sum(1),
                        kept_cell=(selected&goodcells).sum(1),off_cell=(selected&~goodcells).sum(1),
                        both=selected.all(1),protected_any=(selected&good).any(1),
                        right_half=selected.all(1)&(2*d[tag+".pixels"][:,0,0]>=d["size"][:,0])&d["tiny"]).items()})
                for cond,ix in (("regular",take[:,:1]),("shifted",take[:,1:])):
                    for j,s in enumerate(scenes):
                        v={field:val[ix[j]].mean() for field,val in fields.items()}
                        s[1][name,k,cond]=v
                        records.append(dict(**s[0],arm=name,k=k,condition=cond,**v))
    return scenes,records


def main():
    v03,sel,geo=parents()[:3]
    assert v03==V03 and read(sel)["manifest"]==read(geo)["manifest"]==LOCK
    assert read(sel)["source"]==read(geo)["source"]
    scenes=[];records=[]
    for p in CATS:
        expired()
        a,b=product(p,sel,geo)
        scenes.extend(a);records.extend(b)
    assert len(scenes)==87 and sum(s[0]["group"]=="tiny" for s in scenes)==35
    levels,details,paired=merged(scenes,records)
    macro=[v for v in levels if v["scope"]=="all"]
    for k,rows in dict(macro=macro,scope=levels,strata=details,paired=paired,records=records).items():
        table(k+".csv",rows)
    dump_metrics([metric("DINO60a2","AD2-dev",v["arm"]+"."+str(v["k"])+"."+v["condition"],
        "mask_cover",v["cover"],"ratio","macro.csv") for v in macro])
    save("summary.json",dict(manifest=LOCK,sel=sel,geo=geo,scenes=87,tiny=35,
        control="All masks from D45. Correct peak means 56x56 original B11 or B12 patch intersects native mask."))
if __name__=="__main__":
    main()
