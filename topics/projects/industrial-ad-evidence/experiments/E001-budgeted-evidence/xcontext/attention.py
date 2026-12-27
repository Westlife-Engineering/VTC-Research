"""X05. Separate attention mass on missing positions from conditional output.

In FP32, y=(1-a)*y_query + a*y_normal where the two means are softmax
averages normalized within their groups. a=sigmoid(logZ_normal-logZ_query).
Intervene on one term, with or without query dependence. Only trainfit is
used for static summaries. These computation paths are not timing claims.
"""
from dataclasses import replace
import math,sys
import numpy as np
import torch
from accelerated.front import Layout
from common import OUT,expired,save,sha
from contrast.standalone import VisualOnly
from earlywin.cached import project
from earlywin.width import Wide
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import read,parents,table
from xcontext.change import TAPS,LAYERS
from xcontext.score import load

ARMS=("native","split","none","count_mass","head_mass","image_mass","fit_content","image_content",
      "uniform_content","window_content","window_only","head_fit","one_mass")
BOTH=("native","split","none","count_mass","head_mass","image_mass","fit_content","image_content",
      "uniform_content","window_content","window_only","head_fit","one_mass")
MODES=tuple((x,"both") for x in BOTH)+tuple((x,str(layer)) for x in
       ("head_mass","image_content","uniform_content","window_only") for layer in (8,16))
LABELS=tuple(f"{x}_{j}" for x,j in MODES)


def conditional(q,k,v,bias=None):
    logits=torch.bmm(q,k.transpose(1,2))/math.sqrt(q.shape[-1])
    if bias is not None:
        logits=logits+bias
    return torch.logsumexp(logits,dim=-1,keepdim=True),torch.bmm(logits.softmax(-1),v)


def compose(alpha,live,other):
    return live+alpha*(other-live)


def centers(x,labels):
    w=(torch.arange(16,device=x.device)[:,None]==labels)
    count=w.sum(1)
    keep=count>0
    weight=w[keep].float()/count[keep,None]
    return torch.matmul(weight,x),count[keep].float().log()


class Counter(Wide):
    def bind(self,cur):
        active=torch.zeros(784,dtype=torch.bool,device=cur.x.device)
        active[cur.ix]=True
        self.missing=torch.nonzero(~active).flatten()
        assert len(self.missing)==400
        self.labels=self.model.win.labels[self.missing]
        assert torch.all(~active[self.missing])

    def kv_step(self,block,layer,x,rot,ix):
        arm=self.which if self.stage in ("both",str(layer+1)) else "split"
        if arm=="native":
            return super().kv_step(block,layer,x,rot,ix)
        q,k,v=project(block,x,rot)
        saved_key,saved_val=self.stored[layer]
        sk,sv=saved_key[self.missing],saved_val[self.missing]
        q,k,v,sk,sv=(a.float().transpose(0,1) for a in (q,k,v,sk,sv))
        lz,live=conditional(q,k,v)
        bz,background=conditional(q,sk,sv)
        alpha=torch.sigmoid(bz-lz)
        denom=alpha.sum(1,keepdim=True).clamp_min(1.e-12)
        avg=(alpha*background).sum(1,keepdim=True)/denom
        if self.learning:
            self.training[layer].append((alpha.mean(1,keepdim=True),(alpha*background).mean(1,keepdim=True)))
        if self.verify and arm=="split":
            _,dense=conditional(q,torch.cat([k,sk],1),torch.cat([v,sv],1))
            err=(compose(alpha,live,background)-dense).abs()
            self.max_error=max(self.max_error,float(err.max()))
            assert torch.allclose(compose(alpha,live,background),dense,atol=1.e-4,rtol=1.e-4)
        a=alpha;u=background
        if arm=="none":
            a=torch.zeros_like(alpha)
        elif arm=="count_mass":
            a=torch.full_like(alpha,len(self.missing)/784)
        elif arm=="one_mass":
            a=torch.ones_like(alpha)
        elif arm in ("head_mass","head_fit"):
            a=self.estimated[layer][0]
        elif arm=="image_mass":
            a=alpha.mean(1,keepdim=True)
        if arm in ("fit_content","head_fit"):
            u=self.estimated[layer][1]
        elif arm=="image_content":
            u=avg
        elif arm=="uniform_content":
            u=sv.mean(1,keepdim=True)
        elif arm in ("window_content","window_only"):
            center,bias=centers(sk,self.labels)
            values,_=centers(sv,self.labels)
            sz,u=conditional(q,center,values,bias)
            if arm=="window_only":
                a=torch.sigmoid(sz-lz)
        exact=compose(alpha,live,background)
        y=compose(a,live,u)
        # Aggregate errors independently for each head, before the projection.
        def rms(t):
            return t.square().mean((1,2)).sqrt()
        self.obs.append(torch.stack([alpha.mean((1,2)),alpha.std((1,2)),(alpha-a).abs().mean((1,2)),
                          rms(u-background),rms(y-exact),rms(exact)],-1))
        residual=x+block.attn.proj(y.transpose(0,1).contiguous().view(len(x),-1).to(x.dtype))
        return residual+block.mlp(block.norm2(residual))

    def learn(self,rows):
        self.training={layer:[] for layer in LAYERS}
        self.learning=True
        self.which="split";self.stage="both";self.verify=True
        self.max_error=0.
        assert len(rows)==16 and all(r["role"]=="trainfit" for r in rows)
        for r in rows:
            state=self.start(load_rgb(r),"mean384")
            self.bind(state);self.obs=[]
            self.advance(state,16)
        self.estimated={}
        for layer in LAYERS:
            ma,val=[torch.stack(v).mean(0) for v in zip(*self.training[layer],strict=True)]
            self.estimated[layer]=(ma,val/ma.clamp_min(1.e-12))
        self.learning=False
        return {l:[x.cpu().tolist() for x in v] for l,v in self.estimated.items()}

    def trial(self,im):
        start=self.advance(self.start(im,"mean384"),7)
        self.bind(start)
        results=[];stats=[]
        for self.which,self.stage in MODES:
            st=replace(start)
            self.obs=[]
            results.append(torch.stack([self.read_map(self.advance(st,j)) for j in TAPS]))
            if self.which!="native":
                stats.append(torch.stack(self.obs))
        return torch.stack(results).cpu().numpy(),torch.stack(stats).cpu().numpy()


@torch.inference_mode()
def main():
    m02,x01=parents()[:2]
    p,rows,h,g,old,b,ctrl=load(x01)
    assert p==sys.argv[1]
    ref=groups(p)[3]
    layout=Layout(VisualOnly(read(m02)["source"],"7B"),392)
    model=Counter(layout,list(map(load_rgb,ref)),TAPS)
    fit=model.learn(rows[:16])
    records=rows+h
    save("design.json",dict(x01=x01,product=p,ids=[r["id"] for r in records],taps=TAPS,labels=LABELS,
        moments=fit,refs=[r["id"] for r in ref],layers=LAYERS,
        features="Mass mean and SD, absolute change, conditional content RMS change, mixture RMS change, mixture RMS. Per head.",
        convention="Both alters both global blocks. Numbers specify altered block; other block uses split FP32.",
        window="Mean of post-rotary keys and projected values for each missing native window plus log count."))
    maps=[];observed=[];checks=[]
    for i,r in enumerate(records):
        expired()
        model.verify=(i in (0,16,len(rows)-1))
        a,o=model.trial(load_rgb(r))
        assert np.isfinite(a).all() and np.isfinite(o).all()
        assert np.array_equal(a[0],old[i,0])
        assert np.all((a==-10000)==(a[:1,:1]==-10000))
        maps.append(a);observed.append(o)
        checks.append(dict(id=r["id"],sha=sha(a.tobytes()),mass=sha(o.tobytes())))
        if i%20==0:
            print(p,i,len(records),model.max_error,torch.cuda.max_memory_allocated()/2**20)
    np.save(OUT/"maps.npy",np.stack(maps));np.save(OUT/"statistics.npy",np.stack(observed))
    table("checks.csv",checks)
    save("summary.json",dict(x01=x01,n=len(records),product=p,max_split_error=model.max_error,
            checks=len(records)*len(TAPS),peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
