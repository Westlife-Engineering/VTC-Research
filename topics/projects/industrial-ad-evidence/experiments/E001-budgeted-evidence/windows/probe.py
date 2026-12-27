"""Post-hoc only. Readout exchanges cannot be used as deployable inference."""
import numpy as np
from common import PRODUCTS,EXPAND,parent_file,save
from scorecard import parents,read,table
from evidence.verify import mask_cells
from vision.analyze import reduce
from windows.policies import normalize,selected
from windows.simulate import load


def hit(x,count):
    index=np.argsort(-x,axis=-1,kind="stable")[:,:6]
    return np.take_along_axis(count,index,axis=1).sum(1)>0


def spatial(x,idx,count):
    n=len(x)
    rows=np.arange(n)[:,None,None]
    chosen=x[rows,idx]
    original=reduce(x,6)
    def swap(u):
        z=x.copy()
        z[rows,idx]=u
        assert np.max(np.abs(reduce(z,6)-original))<1e-12
        return hit(z,count)
    local=[swap(np.roll(chosen.reshape(n,9,4,4),shift=(i,j),axis=(2,3)).reshape(chosen.shape))
           for i in range(4) for j in range(4) if i or j]
    shifted=[swap(np.roll(chosen,i,axis=1)) for i in range(1,9)]
    return dict(hit=hit(x,count),inside=np.mean(local,0),window=np.mean(shifted,0))


def pair_values(a,b,chosen,idx,n):
    # Stack visible with hidden, then exchange between rows in a pair.
    take=np.r_[idx,np.arange(n,len(a))]
    rev=np.roll(np.arange(len(take)),len(idx))
    assert len(take)==2*len(idx)
    a,b,p=a[take],b[take],chosen[take]
    early=reduce(a,6)
    late=reduce(b,6)
    z=lambda heat,mask=p:reduce(np.where(mask,heat,a),6)
    out=dict(early=early,late=late,own=z(b),swap_pick=z(b,p[rev]),swap_value=z(b[rev]),
             swap_gain=z(a+(b-a)[rev]),swap_both=z(b[rev],p[rev]))
    # Deterministic cyclic negative control inside each group. The donor keeps visibility.
    assert len(idx)>1
    donor=np.roll(np.arange(len(take)).reshape(2,-1),1,axis=1).flatten()
    out.update(within_pick=z(b,p[donor]),within_value=z(b[donor]),within_gain=z(a+(b-a)[donor]))
    return {key:np.subtract(*np.split(x,2)) for key,x in out.items()}


def main():
    score=parents()[0]
    record=read(score)
    sim=read(record["sim"])
    by_pair=[]; by_loc=[]; products=[]
    for p in PRODUCTS+EXPAND:
        source=sim["index"][p]
        name,rows,h,g,order,cells,full=load(source)
        assert p==name
        a=normalize(full[16]); b=normalize(full[23])
        pick=selected(order,cells,9)
        ids=read(score,p+".json")
        assert ids["ids"]==[r["id"] for r in rows+h]
        z=np.where(pick,b,a)
        assert np.max(np.abs(reduce(z,6)-ids["values"]["heat.9.23.mix"]))<1e-10
        delta=pair_values(a,b,pick,g["ix"],len(rows))
        for i,visible in enumerate(g["ix"]):
            by_pair.append(dict(product=p,vid=rows[visible]["id"],hid=h[i]["id"],close=bool(g["close"][i]),
                                **{k:float(v[i]) for k,v in delta.items()}))
        pos=g["pos"][g["tiny"][g["pos"]]]
        count=mask_cells([rows[i] for i in pos],24)
        where=cells[np.sort(order[pos,:9],axis=1)]
        local=spatial(z[pos],where,count)
        local.update(window_overlap=(pick[pos]*count).sum(1)>0,hit16=hit(a[pos],count),
                     hit23=hit(b[pos],count),late_hit=hit(z[pos],count*pick[pos]),early_hit=hit(z[pos],count*~pick[pos]))
        local_score={k:float(v.sum()) for k,v in local.items()}
        products.append(dict(product=p,tiny=len(pos),**local_score))
        for i,j in enumerate(pos):
            by_loc.append(dict(product=p,id=rows[j]["id"],**{k:float(v[i]) for k,v in local.items()}))
    assert len(by_pair)==172 and len(by_loc)==213
    table("pairs.csv",by_pair)
    table("locations.csv",by_loc)
    table("products.csv",products)
    loc={k:sum(v[k] for v in products) for k in ("tiny",*local)}
    rows=[]
    for name in delta:
        for near in [False,True]:
            vals=[r for r in by_pair if not near or r["close"]]
            x=np.sign([r[name] for r in vals])
            own=np.sign([r["own"] for r in vals])
            rows.append(dict(mode=name,near=near,n=len(x),win=int((x>0).sum()),tie=int((x==0).sum()),
                             rescue=int((x>own).sum()),loss=int((x<own).sum())))
    table("exchange.csv",rows)
    save("summary.json",dict(loc=loc,ranks=rows))
    print(loc)


if __name__=="__main__":
    main()
