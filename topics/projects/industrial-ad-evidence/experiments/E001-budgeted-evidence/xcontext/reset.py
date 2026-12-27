"""X03. Reset-to-normal transfer of the StreamDelta window rule.

Method source: https://arxiv.org/html/2612.28013v1#S4.SS2, sections
4.2 and 4.3. Treat the 2 replicated copies in a single-image tube as
one. Use the maximum of channel/pixel mean absolute differences of
14x14 patches within each native attention window. The frozen reset,
truncated readout, and fixed-budget controls are local adaptations.
Every image starts over; no query can affect another.
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.front import Layout
from common import OUT,expired,save,sha
from contrast.standalone import VisualOnly
from earlywin.width import Wide,Cursor,load,FILL
from earlywin.core import SIZES
from roles.data import load_rgb
from scorecard import parents,read,table
from xcontext.change import collect,kv

TAPS=(8,12,16,20,23)
PIXELS=14*14*3
DONORS=(0,7)
PLANS=tuple((s,c) for s in ("central","project","project0","peak0","mean0","nearest","tau0")
            for c in ("pool","single0"))+(("peak7","single7"),("peak7","pool"),("tau7","single7"),
                                           ("tau7","pool"),("peak0","single7"),("peak7","single0"))
LABELS=tuple(s+"."+c for s,c in PLANS)


def patch_sum(diff):
    """Integer accumulation. The native order packs 2x2 patches per merged cell."""
    n=diff.shape[0]
    assert diff.shape==(n,392,392,3)
    y=diff.reshape(n,14,2,14,14,2,14,3).transpose(0,1,4,2,5,3,6,7)
    return y.sum((5,6,7),dtype=np.int32).reshape(n,196,4)


def windows(diff,order):
    x=patch_sum(diff)[:,order,:].reshape(len(diff),-1)
    bounds=np.cumsum([0,*SIZES])[:-1]
    peak=np.maximum.reduceat(x,bounds,axis=1)
    mean=np.add.reduceat(x,bounds,axis=1)/np.array(SIZES)[None]
    return peak,mean


class Reset(Wide):
    def prepare(self,images):
        self.refs=np.stack([np.asarray(self.layout.resize(im),dtype=np.int16) for im in images])
        self.order=self.layout.order.cpu().numpy()
        self.memories=dict(pool=self.stored)
        for i in DONORS:
            self.memories[f"single{i}"]=kv(self.layout,collect(self.layout,images[i]))
        self.window_ids=tuple(torch.tensor(v,device=self.layout.e.device)
                 for v in np.split(np.arange(784),np.cumsum(SIZES)[:-1]))

    def gate(self,st,flags):
        ids=tuple(np.flatnonzero(flags).tolist())
        if not ids:
            return None
        sizes=tuple(SIZES[i] for i in ids)
        ix=torch.cat([self.window_ids[i] for i in ids])
        key="tau"+"-".join(map(str,sizes))
        if key not in self.model.win.plans:
            labels=torch.tensor(np.repeat(np.arange(len(sizes)),sizes),device=ix.device)
            self.model.win.plans[key]=(labels[None,:,None]==labels[None,None,:]).contiguous()
        if len(ix) not in self.rectangles:
            self.rectangles[len(ix)]=self.mask[:,:len(ix)].contiguous()
        return self.make(st,ix,key)

    def make(self,st,ix,key):
        x=st.x.index_select(0,ix)
        rot=tuple(v.index_select(0,ix) for v in st.rotary)
        grid=self.layout.order.index_select(0,ix[::4]//4)
        selected=torch.zeros(196,dtype=torch.bool,device=ix.device)
        selected[grid]=True
        return Cursor(x,rot,ix,grid,selected,key)

    def trial(self,im):
        rgb=self.layout.resize(im)
        self.layout.send(rgb)
        st=self.layout.state()
        diff=np.abs(self.refs-np.asarray(rgb,dtype=np.int16)[None])
        peak,mean=windows(diff,self.order)
        q=F.normalize(st.x.float(),dim=-1)
        win=self.model.win
        distance=1-(self.model.patches*q[None]).sum(-1)
        proj=distance@win.mean.T
        convert=lambda a:torch.tensor(a,device=q.device)
        values=dict(central=win.center,project=proj.amin(0),project0=proj[0],peak0=convert(peak[0]),
                    peak7=convert(peak[7]),nearest=convert(peak.min(0)),mean0=convert(mean[0]))
        maps=[]
        for s,c in PLANS:
            self.stored=self.memories[c]
            if s.startswith("tau"):
                cur=self.gate(st,peak[int(s[-1])]>8*PIXELS)
            else:
                sel=win.pick(values[s],"half")
                cur=self.make(st,sel,"half")
            if cur is None:
                result=st.x.new_full((len(TAPS),196),FILL,dtype=torch.float32)
            else:
                result=torch.stack([self.read_map(self.advance(cur,j)) for j in TAPS])
            maps.append(result)
        return torch.stack(maps).cpu().numpy(),peak


@torch.inference_mode()
def main():
    m02,k21=parents()[:2]
    p,rows,h,g,refs,ctrl=load(k21)
    assert p==sys.argv[1]
    layout=Layout(VisualOnly(read(m02)["source"],"7B"),392)
    images=[load_rgb(r) for r in refs]
    model=Reset(layout,images,TAPS)
    model.prepare(images)
    ids=[r["id"] for r in rows+h]
    save("design.json",dict(product=p,k21=k21,taps=TAPS,plans=PLANS,ids=ids,refs=[r["id"] for r in refs],
        method="https://arxiv.org/html/2612.28013v1#S4.SS2",
        scope="Single image, independent resets. All eight references available for original readout. No online memory updates or LLM.",
        pixel="uint8 sRGB after standard bicubic 392x392. Max patch mean absolute difference, strict > 8/255.",
        budget="For all non-tau arms take four complete and four half native windows. Preserve original rotary.",
        no_change="If no window refreshes, emit zero patch anomaly and no localization."))
    data=[];peaks=[];checks=[];empty=0
    for i,r in enumerate(rows+h):
        expired()
        a,x=model.trial(load_rgb(r))
        assert np.isfinite(a).all() and x.shape==(8,16) and (x>=0).all()
        for j,k in enumerate(TAPS):
            for tag,key in (("project.pool","mean384"),("central.pool","fixed384")):
                assert np.array_equal(a[LABELS.index(tag),j],ctrl[key,k][i])
        active=(a!=FILL)
        assert np.all(active==active[:,:1])
        for col,(mode,cache) in enumerate(PLANS):
            count=int(np.dot(x[int(mode[-1])]>8*PIXELS,SIZES)) if mode.startswith("tau") else 384
            assert 4*active[col,0].sum()==count
            empty+=int(count==0)
        data.append(a);peaks.append(x)
        checks.append(dict(id=r["id"],sha=sha(a.tobytes()),pixel=sha(x.tobytes())))
        if i%20==0:
            print(p,i,len(ids),empty,torch.cuda.max_memory_allocated()/2**20)
    table("checks.csv",checks)
    np.save(OUT/"maps.npy",np.stack(data))
    np.save(OUT/"pixel.npy",np.stack(peaks))
    save("summary.json",dict(product=p,n=len(ids),k21=k21,empty=empty,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
