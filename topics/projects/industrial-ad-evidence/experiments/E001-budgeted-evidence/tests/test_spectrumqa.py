"""Offline OP01 controls, executed in the score run."""
from itertools import product


def test_overlap():
    from spectrumqa.score import L,D,F,shared
    x=[{a:dict(hit=v) for a,v in zip((L,D,F),u)} for u in product(range(2),repeat=3)]
    tab=shared(x,L)
    assert all(v==1 for k,v in tab.items() if k not in ("anchor","n"))
    assert tab["n"]==8


def test_paired_groups():
    from spectrumqa.score import transition
    def row(a,b):
        return dict(x=dict(hit=a,resp=a),y=dict(hit=b,resp=b))
    gs=[[row(1,0),row(0,1)],[row(0,1)]]
    s=transition(gs,"x","y")
    assert (s["gain"],s["loss"],s["images_mixed"],s["images_net_up"],s["images_net_down"])==(2,1,1,1,0)


def test_dct():
    import torch
    from spectrumqa.forward import crop_checked
    from fourier_compressor.integrations.qwen_vl.helpers import compress_one_image
    class Stub:
        crop=staticmethod(compress_one_image)
    grid=torch.tensor([[1,42,42]])
    x=torch.ones((441,2048),dtype=torch.float16)
    y=crop_checked(Stub(),x,grid)
    # Orthonormal 21 -> 14 increases a constant by 21/14; no amplitude renormalization.
    assert torch.equal(y,torch.full_like(y,1.5))
    x[42,8]=float("inf")
    try:
        crop_checked(Stub(),x,grid)
    except ValueError:
        return
    raise AssertionError("nonfinite input accepted")


def test_mrope():
    import torch
    from scalespaceqa.grid import position
    ix=torch.arange(196)
    t=dict(prefix=2,n=196)
    t["pos"]=torch.cat([torch.tensor([[0,1]]*3),torch.stack([ix*0,ix//14,ix%14])+2,torch.tensor([[16,17]]*3)],1)[:,None,:]
    assert torch.equal(position(t,ix,392),t["pos"][:,0])
    t["pos"][0,0,-1]=24
    try:
        position(t,ix,392)
    except AssertionError:
        return
    raise AssertionError("moved text suffix accepted")
