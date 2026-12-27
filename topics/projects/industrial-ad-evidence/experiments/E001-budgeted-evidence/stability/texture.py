"""W09. Probe direct fill, texture and coordinate dependence of already-locked W08 maps."""
import numpy as np
from scipy.stats import rankdata
from common import expired,save
from scorecard import parents,read,table
from stability.intervene import motions,population,raster
from stability.intervene_score import load_maps
from vision.analyze import reduce


def texture(row):
    rgb=raster(row)[56:728,56:728]
    x=rgb.astype(np.float32)@np.array([.299,.587,.114],np.float32)
    a=np.diff(x,axis=0,prepend=x[:1,:])**2
    b=np.diff(x,axis=1,prepend=x[:,:1])**2
    seam=np.arange(672)%14==0
    def values(z):
        return z.reshape(24,28,24,28).mean((1,3)).flatten()
    return np.stack([values(a+b),values(a*seam[:,None]+b*seam[None,:])])


def stats(top,field):
    n=len(top)
    score=(rankdata(field,axis=1,method="average")-.5)/field.shape[1]
    pair=score[:,top].mean(-1)
    return float(pair.trace()/n),float((pair.sum()-pair.trace())/(n*(n-1)))


def overlap(initial,top,d):
    # Both lists are disjoint sets of six 28x28 sites, no wrap around.
    dx,dy=d.T
    ox,oy=28*(initial%24)+dx[:,None],28*(initial//24)+dy[:,None]
    tx,ty=28*(top%24),28*(top//24)
    ix=(28-np.abs(ox[:,:,None]-tx[:,None,:])).clip(min=0)
    iy=(28-np.abs(oy[:,:,None]-ty[:,None,:])).clip(min=0)
    share=(ix*iy).sum((1,2))/(28**2*6)
    assert ((share>=0)&(share<=1)).all()
    fill=((tx<dx[:,None])|((tx+28)>672+dx[:,None])|(ty<dy[:,None])|((ty+28)>672+dy[:,None]))
    return float(share.mean()),int(fill.any(axis=1).sum()),int(fill.sum())


def main():
    evaluation,a,b,offsets=parents()
    assert read(evaluation)["products"]==["end_cap"]
    _,seq=population("end_cap")
    idx=np.flatnonzero([not r["label"] for r in seq])
    assert len(idx)==82
    raw={}
    maps={}
    common=np.arange(len(idx))>=32
    for key,run in zip(("3B","7B"),(a,b),strict=True):
        maps[key]={k:x[idx] for k,x in load_maps(run,key,"end_cap",seq).items()}
        raw[key]=reduce(maps[key]["raw"],6)
        common&=raw[key]>raw[key][:32].max()
    assert common.sum()==5
    images=[]
    for i in idx:
        expired()
        images.append(texture(seq[i]))
    energy=np.stack(images)
    grid=np.arange(576).reshape(24,24)[2:-2,2:-2].flatten()
    shifts=[motions(q) for q in read(offsets,"end_cap.json")[8:]]
    result=[];fields=[]
    index=np.arange(len(idx))
    for group,take in (("train",index[:32]),("dev",index[32:]),("shared",index[common]),
                       ("other",index[(index>=32)&~common])):
        for model,m in maps.items():
            orig=m["raw"][take]
            initial=np.argsort(-orig,axis=1,kind="stable")[:,:6]
            for j,feature in enumerate(("gradient","seam")):
                own,other=stats(initial,energy[take,j])
                fields.append(dict(group=group,n=len(take),tower=model,feature=feature,own_rank=own,
                                   mismatched_rank=other,mean_energy=float(energy[take,j].mean())))
            for arm,heat in m.items():
                v=heat[take]
                top=np.argsort(-v,axis=1,kind="stable")[:,:6]
                shift=np.asarray([shifts[i][arm] for i in idx[take]])
                moved,count,cells=overlap(initial,top,shift)
                fixed,_,_=overlap(initial,top,np.zeros_like(shift))
                if arm=="raw":
                    assert fixed==moved==1 and count==0
                uncut=reduce(v,6)-reduce(orig,6)
                center=reduce(v[:,grid],6)-reduce(orig[:,grid],6)
                result.append(dict(group=group,n=len(take),tower=model,arm=arm,fill_images=count,
                                   fill_cells=cells,moved_area=moved,fixed_area=fixed,all_delta=float(uncut.mean()),
                                   center_delta=float(center.mean()),center_down=int((center<0).sum())))
    table("texture.csv",fields)
    table("motion.csv",result)
    save("summary.json",dict(group=5,others=45,train=32,fields=fields,scope="end_cap opened normals only"))


if __name__=="__main__":
    main()
