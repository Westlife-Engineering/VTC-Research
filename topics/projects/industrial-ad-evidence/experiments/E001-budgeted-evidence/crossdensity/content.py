"""NI01. Retain the original mean for copies, and pool each coarse span directly."""
import torch
from crossdensity.layout import pieces


def versions(v,layout):
    assert v.shape[0]==576 and v.isfinite().all()
    d=v.device
    raw=torch.arange(576,device=d)
    mean=v.float().reshape(12,2,12,2,-1).mean((1,3)).reshape(144,-1).half()
    yield "full",v,raw
    yield "mean",mean,raw.view(24,24)[::2,::2].reshape(-1)
    base=None
    for region in ("hot","cold"):
        spans=pieces(layout,region)
        anchors=torch.tensor([r[0] for r,k in spans],device=d)
        area=torch.tensor([len(r) for r,k in spans],device=d)
        coarse=torch.tensor([r for r,k in spans if k is None],device=d)
        same=torch.tensor([k for r,k in spans if k is not None],device=d)
        repeated=v.new_empty((144,v.shape[1]))
        repeated[area==16]=v[coarse].float().mean(1).half()
        repeated[area!=16]=mean[same]
        fine=area==1
        assert fine.sum()==48 and (area==16).sum()==12 and (area==4).sum()==84
        if base is not None:
            assert torch.equal(base,repeated[area==16])
        base=repeated[area==16]
        restored=repeated.clone()
        restored[fine]=v[anchors[fine]]
        yield region+".detail",restored,anchors
        yield region+".repeat",repeated,anchors
