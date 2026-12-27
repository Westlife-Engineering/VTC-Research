"""X04i. Use already available same-position projection scores to route donor identities."""
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.front import Layout
from common import expired,OUT,save,sha
from contrast.score import P
from contrast.standalone import VisualOnly
from cacheorigin.subsets import read_input
from earlywin.core import Windows
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import parents,read,table

MODES=("near","center","image")


def routes(layout,win,patches,image):
    q=F.normalize(layout.begin(image).x.float(),dim=-1)
    d=1-(patches*q[None]).sum(-1)
    ix=win.pick((d@win.mean.T).amin(0),"half")
    live=layout.order.index_select(0,ix[::4]//4)
    live=live.sort().values
    raster=d.view(8,196,4).mean(-1).index_select(1,layout.order.argsort())
    near=F.avg_pool2d(raster.view(8,14,14),3,1,1,count_include_pad=False).view(8,196)
    mean=raster.mean(-1,keepdim=True)
    scores=torch.stack([a.index_select(1,live) for a in (near,raster,mean.expand(8,196))])
    order=torch.argsort(scores.transpose(1,2),stable=True)
    return live.cpu().numpy(),raster.cpu().numpy(),order.byte().cpu().numpy()


@torch.inference_mode()
def main():
    m02,census=parents()[:2]
    index=read(census)["index"]
    layout=Layout(VisualOnly(read(m02)["source"],"7B"),392)
    win=Windows(layout.e.device)
    checks=[]
    for p in P:
        rows,h,_,refs=groups(p)
        _,_,_,_,keep=read_input(index[p],p)
        patches=torch.stack([F.normalize(layout.begin(load_rgb(r)).x.float(),dim=-1) for r in refs])
        assignments=[];means=[]
        for i,r in enumerate(rows+h):
            expired()
            live,raster,order=routes(layout,win,patches,load_rgb(r))
            assert np.array_equal(live,np.where(keep[i])[0])
            assert np.array_equal(np.sort(order,-1),np.broadcast_to(np.arange(8),order.shape))
            checks.append(dict(product=p,id=r["id"],sha=sha(order.tobytes()),raster=sha(raster.tobytes())))
            assignments.append(order)
            means.append(raster)
        np.savez(OUT/(p+".npz"),order=np.stack(assignments),raster=np.stack(means))
        print(p,len(assignments),flush=True)
    table("checks.csv",checks)
    save("summary.json",dict(census=census,index=index,modes=MODES,n=len(checks),width=384))


if __name__=="__main__":
    main()
