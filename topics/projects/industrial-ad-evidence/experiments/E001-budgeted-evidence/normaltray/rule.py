"""Fixed masks derived from normal trays only. Slot indexing starts at one."""
import numpy as np
from PIL import Image

def rough(im):
    a=np.asarray(im.resize((112,112),Image.Resampling.BICUBIC),dtype=float)
    return float(sum(np.abs(np.diff(a,axis=i)).mean() for i in (0,1))/2)

def contrast(row,arm):
    z=np.array([a['scores'] for a in row[arm]['answers']])
    assert z.shape==(15,10) and np.isfinite(z).all()
    return z[:,[0,2]]-z[:,1:2]

def keep(v):
    assert np.shape(v)==(15,) and np.isfinite(v).all()
    return (1+np.argsort(-np.asarray(v),kind='stable')[:5]).tolist()

def freeze(rows):
    assert len(rows)==12 and len(set(r['ticket'] for r in rows))==12
    gain=np.stack([contrast(r,'mean4')-contrast(r,'full16') for r in rows])
    y,x=np.indices((3,5)).reshape(2,-1)
    radius=(x-2)**2+(y-1)**2
    vals=dict(edge=radius,center=-radius,texture=np.mean([r['texture'] for r in rows],0))
    for k,g in (('',gain),('_first',gain[:6]),('_last',gain[6:])):
        g=g.mean(0)
        for name,u in (('both',g.mean(1)),('empty',g[:,0]),('double',g[:,1])):
            vals[name+k]=u
            if not k:vals['anti_'+name]=-u
    return dict(values={k:v.tolist() for k,v in vals.items()},layout={k:keep(v) for k,v in vals.items()})
