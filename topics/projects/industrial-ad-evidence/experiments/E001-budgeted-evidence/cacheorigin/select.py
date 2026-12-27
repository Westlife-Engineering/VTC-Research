"""X04g. Offline selection solely inside extra8, before looking up any development scores."""
from itertools import combinations
import numpy as np
import torch
from accelerated.front import Layout
from common import expired,OUT,save,sha,product_rows
from contrast.score import P
from contrast.standalone import VisualOnly
from cacheorigin.cross import Origin,distances
from roles.data import load_rgb
from scorecard import parents,read,table
from vision.analyze import reduce
from xcontext.change import kv,collect,LAYERS

FOURS=tuple(combinations(range(8),4))


def code(ids):
    return sum(1<<i for i in ids)


class Selector(Origin):
    def query(self,images):
        patches=self.model.patches
        raw=[collect(self.layout,im) for im in images]
        mats={l:torch.stack([a[l] for a in raw]).float() for l in LAYERS}
        bank=self.model.banks[23]
        out=[];pairs=[];grid=[]
        self.c=0
        for i,im in enumerate(images):
            expired()
            use=[j for j in range(8) if j!=i]
            self.model.patches=patches[use]
            self.caches=[kv(self.layout,{l:a[use].mean(0).half() for l,a in mats.items()})]
            st=self.advance(self.start(im,"mean384"),23)
            dense=st.x.new_zeros((196,4,1280))
            dense.index_copy_(0,st.grid,st.x.view(-1,4,1280))
            near=distances(bank,dense)[st.selected]
            assert near.shape==(96,4,8)
            nonself=near.clone()
            nonself[:,:,i]=torch.inf
            out.append(nonself.cpu().numpy())
            grid.append(st.selected.cpu().numpy())
            live=self.layout.advance(self.layout.begin(im),23).raster().reshape(196,4,1280)
            pair=distances(bank,live)
            assert pair[:,:,i].abs().max()<1.e-5
            pairs.append(reduce(pair.amax(1).T.contiguous().cpu().numpy(),2))
        pairs=np.stack(pairs)
        assert np.isfinite(pairs).all()
        self.model.patches=patches
        return np.stack(out),np.stack(grid),(pairs+pairs.T)/2


def choose(p,dist,pairs):
    recipes={}
    scores={};traces=[];losses=[]
    def value(i,ids):
        assert i not in ids and len(ids)>0
        if (i,ids) not in scores:
            cell=np.take(dist[i],ids,axis=-1).min(-1).max(-1)
            scores[i,ids]=float(reduce(cell,2))
        return scores[i,ids]
    baseline=np.array([value(i,tuple(j for j in range(8) if j!=i)) for i in range(8)])
    for items in FOURS:
        mixed=[];equal=[];outside=[]
        for i in range(8):
            s=tuple(j for j in items if j!=i)
            assert len(s)==4-(i in items)
            mixed.append(value(i,s)-baseline[i])
            threes=[]
            for sub in combinations(s,3):
                d=value(i,sub)-baseline[i]
                threes.append(d)
                traces.append(dict(product=p,candidate=code(items),query=i+1,rule="equal3",
                                   usable=code(sub),size=len(sub),full7=baseline[i],loss=d))
            equal.append(np.mean(threes))
            traces.append(dict(product=p,candidate=code(items),query=i+1,rule="mixed",
                               usable=code(s),size=len(s),full7=baseline[i],loss=mixed[-1]))
            if i not in items:
                outside.append(mixed[-1])
        assert min(mixed+equal)>=-1.e-12 and len(outside)==4
        row=dict(product=p,bits=code(items))
        for key,x in (("equal3",equal),("mixed",mixed),("outside",outside)):
            row[key+"_worst"]=max(x)
            row[key+"_mean"]=float(np.mean(x))
        losses.append(row)
    for k in tuple(losses[0])[2:]:
        recipes[k]=min(losses,key=lambda r:r[k])["bits"]
    recipes["first4"]=15
    recipes["all8"]=255
    for i in range(8):
        pick=[i]
        while len(pick)<4:
            nearest=pairs[pick].min(0)
            nearest[pick]=-np.inf
            pick.append(int(nearest.argmax()))
        recipes[f"far{i+1}"]=code(pick)
    return recipes,traces,losses


@torch.inference_mode()
def main():
    layout=Layout(VisualOnly(read(parents()[0])["source"],"7B"),392)
    results={};traces=[];losses=[];refs={};checks=[]
    for p in P:
        items=product_rows(p,"extra",roles=("extra",))["extra"]
        assert len(items)==8 and all(not r["label"] and r["official_pool"]=="train" for r in items)
        refs[p]=[r["id"] for r in items]
        images=list(map(load_rgb,items))
        model=Selector(layout,images,(23,))
        dist,grid,pairs=model.query(images)
        np.savez(OUT/(p+".npz"),distance=dist,grid=grid,pairs=pairs)
        results[p],trace,loss=choose(p,dist,pairs)
        checks.append(dict(product=p,sha=sha(dist.tobytes()),grid=sha(grid.tobytes()),pairs=sha(pairs.tobytes())))
        traces.extend(trace);losses.extend(loss)
        print(p,results[p],flush=True)
        del model
    table("checks.csv",checks)
    table("capacity.csv",traces)
    table("losses.csv",losses)
    save("summary.json",dict(methods=results,refs=refs,products=P,depth=23,fields=len(traces),
        scope="Only eight extra normal images. Query i omitted from window means, hidden template and lookup."))


if __name__=="__main__":
    main()
