"""S03. Same 672-square lattice. Remove detail or alter its phase and placement.

Work on the processed RGB integers before normalization. A reflected periodic
extension avoids joining the two edges of the image in the Fourier low-pass.
No query content enters a bank. This is a diagnostic, not an online speed test.
"""
import json
from functools import lru_cache
import sys
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from common import OUT,expired,save,sha
from contrast.standalone import VisualOnly
from evidence.verify import groups
from kernels import packed
from roles.data import load_rgb
from scale.factor import raster
from scale.score import load
from scorecard import parents,read
from synth.blocked import BlockBank

ORDER=("native","bicubic","cycle","phase","low","invert","shift")
TAPS=(20,23)
SIDE=672


@lru_cache(maxsize=2)
def transfer(device):
    f=torch.fft.fftfreq(2*SIDE,device=device).abs()*(2*SIDE/392)
    # Unit gain through 0.8 of the reduced-grid Nyquist. Cosine rolloff
    # to zero in the last fifth. Separable square, not a radial cutoff.
    u=.5+.5*torch.cos(torch.pi*((f-.8)*5).clamp(0,1))
    return u[:,None]*u[None,:SIDE+1]


def spectral(rgb,device):
    assert rgb.shape==(672,672,3) and rgb.dtype==np.uint8
    z=torch.from_numpy(rgb.copy()).to(device=device,dtype=torch.float32).permute(2,0,1)
    def mirror(t,axis):
        return torch.cat((t,t.flip((axis,))),dim=axis)
    twice=mirror(mirror(z,1),2)
    low=torch.fft.irfft2(torch.fft.rfft2(twice)*transfer(device),s=twice.shape[-2:])[:,:SIDE,:SIDE]
    high=z-low
    shift=high.roll((112,224),dims=(1,2))
    variants=torch.stack((low,low-high,low+shift))
    info=dict(rms=float(high.square().mean().sqrt()),dc=float(high.mean()),
              saturation=((variants<0)|(variants>255)).float().mean((1,2,3)).tolist(),
              residual_shift_cos=float(F.cosine_similarity(high.flatten(),shift.flatten(),dim=0)))
    assert abs(info["dc"])<.001
    raw=variants.round().clamp_(0,255).byte().permute(0,2,3,1).cpu().numpy()
    return [Image.fromarray(a) for a in raw],info


def cycle(rgb,offset):
    # 12 output cells correspond to seven low samples. The extra border
    # is wider than the bicubic support. Offset both axes by one high pixel
    # before resampling and reverse the shift by moving the crop.
    border=12
    v=np.pad(rgb,((border+offset,border-offset),(border+offset,border-offset),(0,0)),mode="reflect")
    n=SIDE+2*border
    lo=n*7//12
    source=Image.fromarray(v)
    img=source.resize((lo,lo),Image.Resampling.BICUBIC).resize((n,n),Image.Resampling.BICUBIC)
    j=border+offset
    return img.crop((j,j,j+SIDE,j+SIDE))


def variants(rgb,device):
    native=raster(rgb,SIDE,SIDE)
    pix=np.asarray(native)
    other,detail=spectral(pix,device)
    return dict(zip(ORDER,[native,raster(rgb,392,SIDE),cycle(pix,0),cycle(pix,1),*other],strict=True)),detail


def encode(e,im):
    st=packed.start(e,im,SIDE)
    return [packed.advance(e,st,k).raster() for k in TAPS]


@torch.inference_mode()
def main():
    model,p=sys.argv[1:3]
    root,ctrl=parents()[:2]
    s01=read(root)["index"][p][model]["672"]
    m,side,q,rows,h,g,baseline=load(s01)
    assert (m,side,q)==(model,SIDE,p)
    ref=groups(p)[3]
    e=VisualOnly(read(ctrl)["source"],model)
    stack=[variants(load_rgb(r),e.device)[0] for r in ref]
    banks={}
    for name in ORDER:
        expired()
        original=[encode(e,it[name]) for it in stack]
        banks[name]=[BlockBank(F.normalize(torch.stack(t).float(),dim=-1),4) for t in zip(*original,strict=True)]
        del original
    del stack
    save("design.json",dict(model=model,product=p,source=s01,side=SIDE,taps=TAPS,names=ORDER,
                            references=[r["id"] for r in ref],bank=["own","native"],
                            spectrum="Reflect RGB. Axis-separable cosine cutoff from 0.8 to 1 x 196 cycles/frame.",
                            residual="invert sign or roll by 112,224. Integer RGB after clipping and rounding.",
                            phase="Before bicubic 392 down-up cycle, shift by +1 high pixel each axis. Undo after."))
    stored=[]
    with (OUT/"predictions.jsonl").open("x") as f:
        for i,r in enumerate(rows+h):
            expired()
            choices,info=variants(load_rgb(r),e.device)
            values=[];digests={}
            for name,im in choices.items():
                z=encode(e,im)
                own=torch.stack([bank(x) for bank,x in zip(banks[name],z,strict=True)])
                base=own if name=="native" else torch.stack([bank(x) for bank,x in zip(banks["native"],z,strict=True)])
                digests[name]=sha(im.tobytes())
                values.append(torch.stack([own,base]))
            a=torch.stack(values).cpu().numpy()
            assert a.shape==(len(ORDER),2,2,576) and np.isfinite(a).all()
            for j in (0,1):
                for k in (0,1):
                    assert np.array_equal(a[j,k],baseline[i,1-j,1 if k else 1-j,1:,1])
            stored.append(a)
            log=dict(id=r["id"],role=r["role"],product=p,images=digests,sha=sha(a.tobytes()),**info)
            f.write(json.dumps(log,allow_nan=False)+"\n")
            f.flush()
            if i%10==0:
                print(model,p,i,len(rows+h),torch.cuda.max_memory_allocated()/2**20)
    np.save(OUT/"maps.npy",np.stack(stored))
    save("summary.json",dict(n=i+1,product=p,model=model,source=s01,native_and_bicubic_exact=True,
                             peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
