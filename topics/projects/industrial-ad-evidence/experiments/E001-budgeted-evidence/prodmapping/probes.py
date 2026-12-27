"""Local probes on public training normals. No access to product names or labels."""
from hashlib import sha256
import numpy as np
from PIL import Image

AREA=384


def layout(rgb,uid):
    seed=int(sha256(("DINO49/"+uid).encode()).hexdigest()[:16],16)
    rng=np.random.default_rng(seed)
    x=rgb.astype(np.float32)
    border=np.concatenate([x[:16].reshape(-1,3),x[-16:].reshape(-1,3),
                           x[:,:16].reshape(-1,3),x[:,-16:].reshape(-1,3)])
    bg=np.median(border,axis=0)
    candidates=rng.integers(64,960,size=(128,2))
    blocks=np.stack([x[y-20:y+20,j-20:j+20] for y,j in candidates])
    foreground=np.linalg.norm(blocks.mean((1,2))-bg,axis=1)
    contrast=blocks.std((1,2)).mean(1)
    sample=np.argsort(-foreground,kind="stable")[:64]
    ranked=sample[np.argsort(contrast[sample],kind="stable")]
    for label,slot in (("quiet",16),("busy",48)):
        i=ranked[slot]
        y,j=candidates[i]
        direction=rng.uniform(0,np.pi)
        dy,dx=np.mgrid[-48:49,-48:49]
        along=np.cos(direction)*dx+np.sin(direction)*dy
        orth=-np.sin(direction)*dx+np.cos(direction)*dy
        for shape,metric in (("spot",dy**2+dx**2),("line",along**2/10+10*orth**2)):
            a=np.argsort(metric.ravel(),kind="stable")[:AREA]
            pos=(dy.ravel()[a]+y)*1024+dx.ravel()[a]+j
            assert len(np.unique(pos))==AREA
            yield dict(site=label,shape=shape,angle=direction,texture=float(contrast[i]),
                       offset=float(foreground[i]),row=int(y),column=int(j)),pos


def changed(im,uid):
    rgb=np.asarray(im)
    assert rgb.shape==(1024,1024,3) and rgb.dtype==np.uint8
    for info,idx in layout(rgb,uid):
        x=rgb.reshape(-1,3)
        sign=1 if x[idx].mean()<=127.5 else -1
        for amplitude in (12,36):
            delta=sign*amplitude
            v=x.copy()
            v[idx]=np.clip(x[idx].astype(int)+delta,0,255)
            diff=v[idx].astype(int)-x[idx]
            ids=idx[np.any(diff!=0,axis=1)]
            assert len(ids)>=AREA//2
            yield Image.fromarray(v.reshape(rgb.shape)),ids,dict(**info,amplitude=amplitude,delta=delta,
                count=len(ids),energy=int((diff**2).sum()))
