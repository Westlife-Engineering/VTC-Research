"""DINO44c. Compact representative-only service with raster-replicated distances."""
import numpy as np
import torch
import torch.nn.functional as F
from common import parent_file
from fastpixels import device_rgb
from mapfusion.subpixel import SUB, move
from reexpand.compact import LOOKUPS, route
from reexpand.core import apply
from reexpand.service import truth
from reexpand.stage import Route, Stage
from reviewpath.live import style
from scorecard import read
from smalltower.bounds import MARGIN
from smalltower.search import order
from smalltower.service import upload
from subpatch.features import quantize
from subpatch.online import grid, neighborhoods
from subpatch.service import local_features

BASE=Route(588,12)
LOW=route(98,12)
HIGH=route(392,11)
ORIGINAL=(BASE,LOW,HIGH)
OPTIONS={BASE.name:(BASE,"EE")}
for path in (LOW,HIGH):
    for how in ("EE","CC","bound"):
        OPTIONS[str(path.k)+"."+how]=(path,how)
KEYS=tuple(OPTIONS)


def sources(jobs):
    fixed,score,left,right=jobs
    a,b=read(left),read(right)
    assert a["prior"]==b["prior"]==score
    compact={LOW:(a["job"],left),HIGH:(b["job"],right)}
    full={BASE:fixed}
    for r,(job,_) in compact.items():
        d=read(job)
        assert not d["probe"] and Route(**d["route"])==r and d["lookups"]==list(LOOKUPS)
        full[r]=d["prior"]
    for job in list(full.values())+[a["job"],b["job"]]:
        assert (read(job)["asset"],read(job)["fit"])==(read(fixed)["asset"],read(fixed)["fit"])
    return full,compact


def expected(p,ids,refids,jobs):
    full,compact=sources(jobs)
    ee=truth(p,full,ids,refids)
    data={}
    cc={}
    for r,(job,score) in compact.items():
        for src in (job,score):
            assert read(src,p+".json")==dict(ids=ids,refs=refids)
        with np.load(parent_file(job,p+".npz")) as f,np.load(parent_file(score,p+".npz")) as z:
            for key,value in zip(("s","ix","pt"),ee[r.name][:3],strict=True):
                np.testing.assert_array_equal(z["EE.raster."+key],value)
            s,ix,pt=[z["CC.raster."+key] for key in ("s","ix","pt")]
            u=LOOKUPS.index("CC")
            np.testing.assert_array_equal(ix,f["ix"][:,u,0])
            near=f["value"][np.arange(len(ids))[:,None,None],u,neighborhoods(56)[ix]]
            np.testing.assert_array_equal(near[:,:,4].astype(float).mean(1),s)
            cc[r]=(s,ix,pt,near,f["third"][:,u,0],f["support"][:,:4*r.k])
    for name,(r,kind) in OPTIONS.items():
        data[name]=ee[r.name] if kind=="EE" else cc[r]
    return data


class Short(Stage):
    """Never unfold 384-vectors. The slot map copies only scalar responses."""
    def encode(self,image):
        t=self.tower
        net=t.network
        r=self.route
        z=apply(net,net.embeddings(t.normalize(image)),0,3)
        h=t.tap(z,784)
        u=F.normalize(h.float(),dim=-1)
        vals=torch.bmm(u,self.early.transpose(1,2)).view(784,4,8,4)
        vals.masked_fill_(self.exclude[None,None,:,None],-torch.inf)
        priority=(1-vals.amax((2,3))).amax(1)
        fine,outer,phase=self.layout.indices(priority)
        x,_=self.layout.fold(z,fine,outer,phase)
        x=net.layernorm(apply(net,x,3,r.end))[0,1:]
        slot=torch.arange(len(x),device=x.device)
        inverse=torch.empty(3136,dtype=torch.long,device=x.device)
        inverse.index_copy_(0,fine,slot[:len(fine)])
        inverse.index_copy_(0,outer.flatten(),slot[len(fine):].repeat_interleave(4))
        # For a merged cell any of its four replica positions has the same bound.
        return x,h,inverse,torch.cat((fine,outer[:,0]))


class Compact:
    def __init__(self,prog,early,refs,head,review):
        self.prog=prog
        self.route=prog.route
        self.head=head
        self.review=review
        dev=early.device
        prog.early.copy_(early)
        cells=prog.layout.cells
        groups=order(28,4,dev)
        self.tile_order=cells.index_select(0,groups).flatten()
        self.from_raster=self.tile_order.argsort()
        anchor=cells.gather(1,prog.layout.phase[:,None]).flatten()
        rows=[];kept=[];local=[]
        for i,rgb in enumerate(refs):
            prog.exclude[i]=True
            z,_,inv,pos=upload(prog,rgb)
            rows.append(z.clone())
            kept.append(pos[:4*self.route.k].clone())
            local.append(inv.index_select(0,anchor))
            prog.exclude[i]=False
        self.kept=torch.stack(kept)
        self.n=784+3*self.route.k
        self.keys=F.normalize(torch.stack(rows).view(-1,384).float(),dim=1)
        # Each tile has 16 cells, one valid compact key per reference per cell.
        loc=torch.stack(local)+torch.arange(8,device=dev)[:,None]*self.n
        loc=loc.T.index_select(0,groups).flatten()
        self.local=self.keys.index_select(0,loc).view(49,128,384).transpose(1,2)
        self.grid=grid(784)
        self.y,self.x=divmod_tensor(torch.arange(3136,device=dev),56)

    def whole(self,q):
        return 1-(q@self.keys.T).amax(1)

    def bound(self,q,inv,pos):
        slots=inv.index_select(0,self.tile_order)
        tiles=q.index_select(0,slots).view(49,64,384)
        upper=1-torch.bmm(tiles,self.local).amax(2)
        return upper.flatten().index_select(0,self.from_raster.index_select(0,pos))

    def choose(self,d,inv):
        v=d.index_select(0,inv)
        first,i=v.max(0)
        dist=(self.y-i//56).square()+(self.x-i%56).square()
        second,j=v.masked_fill(dist*1024**2<=(32*56)**2,-2.).max(0)
        return .5*(first.double()+second.double()),second,torch.stack((i,j))

    def fit(self,normal):
        values=[]
        for rgb in normal:
            z,_,inv,_=upload(self.prog,rgb)
            q=F.normalize(z.float(),dim=1)
            values.append(float(self.choose(self.whole(q),inv)[0]))
        t=np.array(values)
        assert len(t)==16 and np.isfinite(t).all() and t.std()>1.e-8
        self.norm=float(t.mean()),float(t.std()),float(t.max())
        return values

    def search(self,q,inv,pos,bounded):
        work=0
        if bounded:
            upper=self.bound(q,inv,pos)
            for turn,k in enumerate((64,256),1):
                v,ix=upper.topk(k+1)
                ix=ix[:k]
                # No assumption about top-k prefix stability under ties.
                work+=k
                d=torch.full_like(upper,-1.)
                d.scatter_(0,ix,self.whole(q.index_select(0,ix)))
                value,second,ids=self.choose(d,inv)
                if bool(second>v[-1]+MARGIN):
                    return value,ids,work,turn,None
        d=self.whole(q)
        value,_,ids=self.choose(d,inv)
        return value,ids,work+self.n,3 if bounded else 1,d

    def __call__(self,image,bounded):
        z,h,inv,pos=upload(self.prog,device_rgb(image))
        q=F.normalize(z.float(),dim=1)
        value,ids,work,rounds,d=self.search(q,inv,pos,bounded)
        score,i,j=torch.cat((value[None],ids.double())).cpu().tolist()
        mu,sd,cut=self.norm
        flag=score>cut
        point=shape=pixels=near=t=None
        if flag:
            tab,perm=self.grid
            slots=inv.index_select(0,tab.index_select(0,ids).flatten())
            if d is None:
                # For 1078 x 8624 the 18-row GEMM differs from a full pass.
                # Pad only this case, and count even the 30 unused rows.
                if self.n==1078:
                    slots=F.pad(slots,(0,30))
                near=self.whole(q.index_select(0,slots))[:18].view(2,9).cpu().numpy()
                work+=len(slots)
            else:
                near=d.index_select(0,slots).view(2,9).cpu().numpy()
            idx=perm.index_select(0,ids)
            t=F.normalize(h.view(-1,384).index_select(0,idx).float(),dim=1).half().cpu().numpy()
            x=local_features("VH",(near.astype(float)-mu)/sd,None,t.astype(float))
            delta=quantize(x@self.head[0]+self.head[1])
            point=move(np.array((int(i),int(j))),56,delta).tolist()
            n=56*SUB
            shape=style(point,n,"inverse")
            pixels=self.review(point,n,shape)
        early=3136*32
        lookup=work*8*self.n+3136*128*int(bounded)
        out=dict(flag=flag,score=score,ix=[int(i),int(j)],cut=cut,side=784,center=point,style=shape,
                 called=False,size=8,rounds=rounds,work=work,tile=4 if bounded else 0,
                 full=d is not None,dots=lookup+early,lookup=lookup,early=early,queries=self.n,
                 layer_positions=self.route.depth_cost,attention_pairs=self.route.attention_cost)
        return out,pixels,near,t


def divmod_tensor(v,n):
    return v//n,v%n
