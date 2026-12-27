"""MN01. Hold language inputs at 49 rows, change when within-tile detail disappears."""
from dataclasses import replace
import json
import sys
import time

from PIL import Image
import torch
import torch.nn.functional as F

from common import OUT,expired,save
from contrast.language import Sharded
from engine import Engine,tensor_hash
from multitask.panel import panel,rgb
from multitask.precision import recover,residual32
from multitask.vqa import Answer,template
from scorecard import parents,read
from vision.prefix import advance,start_pixels

CUTS = (0,8,16,24,31,32)
SIDE = 392


def tiles(device):
    return torch.arange(196,device=device).reshape(7,2,7,2).transpose(1,2).reshape(49,4)


def average(x,idx):
    assert x.shape[0]==196 and idx.shape==(49,4)
    return x[idx].float().mean(1).to(x.dtype)


def broadcast(x,idx):
    assert x.shape[0]==49
    y = x.new_empty((196,*x.shape[1:]))
    y[idx] = x[:,None]
    return y


def restored(st,x):
    rebuilt = x.index_select(0,st.inverse.argsort()).reshape(-1,1280)
    return replace(st,x=rebuilt)


def repaired_projection(merger,x):
    norm = merger.ln_q
    y = x.float()
    normalized = (y*torch.rsqrt(y.square().mean(-1,keepdim=True)+norm.variance_epsilon)).half()*norm.weight
    return merger.mlp(normalized.view(-1,merger.hidden_size))


def finish(e,st):
    """Replay a failure of the last vision down projection on exactly the current input."""
    assert st.layer<=31
    before = replace(advance(e,st,31))
    assert torch.isfinite(before.x).all()
    final = advance(e,st,32)
    if torch.isfinite(final.x).all():
        return final,None
    blk = e.vi.blocks[-1]
    tmp = {}
    def hook(name):
        def capture(module,args):
            tmp[name] = args[0].clone()
        return capture
    handles = [blk.norm2.register_forward_pre_hook(hook("skip")),
               blk.mlp.down_proj.register_forward_pre_hook(hook("gate"))]
    try:
        replica = advance(e,before,32)
    finally:
        for h in handles:
            h.remove()
    assert torch.equal(final.x,replica.x)
    proj = blk.mlp.down_proj
    wide,stats = residual32(tmp["gate"],final.x,proj.bias,proj.weight,tmp["skip"])
    return replace(final,x=wide),stats


def project(e,st):
    assert st.layer==32 and st.x.isfinite().all()
    merger = e.vi.merger
    rows = merger(st.x) if st.x.dtype==torch.half else repaired_projection(merger,st.x)
    assert rows.isfinite().all()
    return rows.index_select(0,st.inverse)


def compare(x,y):
    a,b = x.float(),y.float()
    return dict(cosine=float(F.cosine_similarity(a,b).mean()),rms=float((a-b).square().mean().sqrt()),
                norm=float(a.norm()/b.norm()))


def tower(e,p):
    idx = tiles(e.device)
    states = {}
    st = start_pixels(e,p["pixels"],p["grid"],SIDE)
    assert torch.equal(st.inverse,e.inverse(SIDE))
    order = st.inverse.argsort()
    window = torch.repeat_interleave(torch.arange(len(st.window)-1,device=e.device),st.window.diff().long()//4)
    labels = window[st.inverse][idx]
    assert torch.equal(labels,labels[:,:1].expand_as(labels))
    for k in CUTS[:-1]:
        states[k] = replace(advance(e,st,k))
        if k==16:
            assert torch.equal(st.raster(),p["blocks"][16])
    endpoint,fix = finish(e,st)
    states[32] = endpoint
    v = project(e,endpoint)
    assert torch.equal(v,p["visual"])
    reference = average(v,idx)
    yield "full",v,torch.arange(196,device=e.device),fix,{}
    yield "mean",reference,idx[:,0],None,{}
    for k in CUTS:
        current = states[k]
        x = current.raster()
        reduced = average(x,idx)
        xrep = broadcast(reduced,idx)
        edited = restored(current,xrep)
        assert torch.equal(edited.raster(),xrep)
        repair = None
        if k<32:
            edited,repair = finish(e,edited)
        v = project(e,edited)
        if k==32:
            assert torch.equal(v[idx],v[idx[:,0]][:,None].expand_as(v[idx]))
        z = average(v,idx)
        yield "b"+str(k),z,idx[:,0],repair,dict(**compare(z,reference),
            discarded=float((xrep.float()-x.float()).norm()/x.float().norm()),
            regenerated=float((broadcast(z,idx).float()-v.float()).norm()/v.float().norm()))


def single(e,reader,r,validate):
    im = rgb(r).resize((SIDE,SIDE),Image.Resampling.BICUBIC)
    p = e.prepare(im,SIDE,taps=(16,))
    fix = recover(e,p)
    ts = [template(e,p,im,q["prompt"],validate) for q in r["questions"]]
    data = dict(id=r["id"],image=r["sha256"],template=[t["template"] for t in ts],repair=fix,
                questions=[q["id"] for q in r["questions"]],arms={},geometry={},precision={})
    for name,v,ix,repair,stats in tower(e,p):
        if repair:
            data["precision"][name] = repair
        if stats:
            data["geometry"][name] = stats
        check = (0,len(ts)-1) if validate and name in ("full","mean","b16") else ()
        ans = reader.run(p,ts,v,ix,name,check)
        data["arms"][name] = dict(content=tensor_hash(v),answers=ans,selected=ix.tolist())
    return data


@torch.inference_mode()
def main():
    model,part,src = sys.argv[1:]
    assert model in ("3B","7B")
    jobs = panel(parents()[0],part,src)
    e = Engine() if model=="3B" else Sharded(read(parents()[1])["source"])
    assert len(e.vi.blocks)==32 and list(e.vi.fullatt_block_indexes)==[7,15,23,31]
    reader = Answer(e)
    n,repairs = 0,0
    begin = time.monotonic()
    with (OUT/"stage.jsonl").open("x") as f:
        for i,r in enumerate(jobs):
            expired()
            data = single(e,reader,r,i==0)
            print(json.dumps(data,separators=(",",":"),allow_nan=False),file=f,flush=True)
            n += len(r["questions"])
            repairs += len(data["precision"])
            if i%4==0:
                print(i+1,len(jobs),n,repairs,round(time.monotonic()-begin,2))
    save("summary.json",dict(inputs=parents(),model=model,panel=parents()[0],part=part,src=src,cuts=CUTS,
                             n=len(jobs),questions=n,tokens=reader.ids,checks=reader.checks,calls=reader.calls,
                             repairs=repairs,full=e.vi.fullatt_block_indexes,window=e.vi.window_size,cap=8,
                             side=SIDE,peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
