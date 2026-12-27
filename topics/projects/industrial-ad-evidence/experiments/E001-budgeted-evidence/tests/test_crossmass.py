import math
import torch
from crossmass.weights import ARMS,audit_mask,bias


def test_positions_and_causality():
    pad=torch.tensor([[1]*9,[1]*7+[0]*2])
    assert len(set(ARMS))==9
    outputs={}
    for name in ("mean","post","visual","both","full"):
        w=bias(name,2,4,pad,torch.float32)
        audit_mask(w,name,2,4,pad)
        outputs[name]=w
    assert torch.equal(outputs["mean"],outputs["full"])
    assert torch.equal(outputs["both"],torch.maximum(outputs["post"],outputs["visual"]))
    for i in range(2):
        for q in range(9):
            for k in range(9):
                for mode,w in outputs.items():
                    blocked=k>q or not pad[i,k]
                    post=q>=6 and mode in ("post","both")
                    visual=2<=q<6 and mode in ("visual","both")
                    add=pad[i,q] and (post or visual) and 2<=k<6
                    expected=torch.finfo(w.dtype).min if blocked else math.log(4) if add else 0
                    assert abs(float(w[i,0,q,k])-expected)<1e-6
