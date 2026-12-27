"""Observable before drawing the review region. No labels or mask geometry."""
import numpy as np

def cues(pair,n,h,w,z):
    coords=(np.stack(np.divmod(pair,n),axis=-1)+.5)*[h/n,w/n]
    delta=coords[:,1]-coords[:,0]
    dist=np.linalg.norm(delta,axis=1)
    u=delta/dist[:,None]
    assert z.shape==(len(u),2,9)
    gap=abs(z[:,0,4]-z[:,1,4])
    offsets=np.stack(np.divmod(np.arange(9),3),axis=-1)-1
    keep=np.any(offsets!=0,axis=1)
    directions=offsets[keep].astype(float)*[h,w]
    directions/=np.linalg.norm(directions,axis=-1,keepdims=True)
    cos=u@directions.T
    # Orthogonal has negative weight, axial positive. Center over directions
    # to remove an isotropic level on a rectangular frame.
    wt=2*cos**2-1
    wt-=wt.mean(-1,keepdims=True)
    norm=np.maximum(np.abs(wt).sum(-1),1.e-10)
    raw=z[:,:,keep]
    centered=raw-raw.mean(2,keepdims=True)
    contrast=np.sum(centered*wt[:,None],2)/np.maximum(raw.std(2)*norm[:,None],1e-9)
    line=contrast.mean(1)
    return dict(dist=dist*1024/np.sqrt(h*w),gap=gap,axial=line,weak=contrast.min(1))
