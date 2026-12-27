"""NV03. Hold the preprocessed pixels, 2D tiling and all language inputs fixed."""
import json,time
from unittest.mock import patch
import torch
from PIL import Image
from common import OUT,expired,save,parent_file,read_jsonl
from engine import tensor_hash
from fruitqa.read import setup,templates
from locofields.data import load_rgb
from scorecard import parents
from targetpoint.cells import load_panel
from targetpoint.layout import crops,PROMPT
from targetpoint.local import encode,WORDS,CAP

ARMS=('tile16','board','isolated','reset_full','reset_isolated')
GLOBAL=(7,15,23,31)

def indices(device):
    return torch.arange(240,device=device).reshape(3,4,5,4).permute(0,2,1,3).reshape(-1)

def reset_rotation(tile_rot,win):
    # Before the model's internal window permutation, merged groups are row-major.
    return tile_rot.repeat(15,1).reshape(240,4,-1)[win.argsort()].reshape(960,-1)

def delta(a,b):
    assert a.shape==b.shape and torch.isfinite(a).all()
    d=(a.float()-b.float())
    return dict(max=float(d.abs().max()),rel=float(d.norm()/b.float().norm()),equal=bool(torch.equal(a,b)))

def assemble(e,tiles,ps):
    board=Image.new('RGB',(560,336))
    for j,u in enumerate(tiles):
        board.paste(u.resize((112,112),Image.Resampling.BICUBIC),(j%5*112,j//5*112))
    data=e.processor(text=[ps[0]['prompt_text']],images=[board],return_tensors='pt')
    grid=data['image_grid_thw'].to(e.device)
    pixels=data['pixel_values'].to(e.device,torch.half)
    assert grid.tolist()==[[1,24,40]] and pixels.shape==(960,1176)
    perm=indices(e.device)
    win,cu=e.vi.get_window_index(grid)
    assert torch.equal(win.to(e.device),perm)
    assert torch.unique_consecutive(torch.tensor(cu)).tolist()==list(range(0,961,64))
    tiles_pixel=torch.cat([p['pixels'] for p in ps])
    assert torch.equal(tiles_pixel,pixels.reshape(240,4,-1)[perm].reshape(960,-1))
    return grid,pixels,perm,tiles_pixel

def variants(e,ps,tiles):
    vi=e.vi
    assert tuple(vi.fullatt_block_indexes)==GLOBAL and vi.window_size==112
    grid,pixels,perm,tiles_pixel=assemble(e,tiles,ps)
    tile_grid=ps[0]['grid'].repeat(15,1)
    rot=reset_rotation(vi.rot_pos_emb(ps[0]['grid']),perm)
    assert torch.equal(rot.reshape(240,4,-1)[perm].reshape(960,-1),vi.rot_pos_emb(tile_grid))
    assert not torch.equal(rot,vi.rot_pos_emb(grid))
    orig=vi.rot_pos_emb(grid)
    zs={'tile16':torch.stack([p['visual'] for p in ps])}
    meta=dict(pixels=tensor_hash(pixels),rotation=tensor_hash(orig),reset=tensor_hash(rot))
    trace={}
    def compute(name,reset,isolate):
        reached=[]
        def inspect(m,args,kwargs):
            reached.append(kwargs['cu_seqlens'].clone())
            if len(reached)==8:trace[name]=args[0].clone()
        handles=[b.register_forward_pre_hook(inspect,with_kwargs=True) for b in vi.blocks]
        try:
            with patch.object(vi,'fullatt_block_indexes',[] if isolate else list(GLOBAL)), \
                 patch.object(vi,'rot_pos_emb',return_value=rot if reset else orig):
                v=vi(pixels,grid_thw=grid)
        finally:
            for h in handles:h.remove()
        assert len(reached)==32
        for j,cu in enumerate(reached):
            assert cu.tolist()==([0,960] if not isolate and j in GLOBAL else list(range(0,961,64)))
        zs[name]=v[perm].reshape(15,16,-1)
    for k in ARMS[1:]:compute(k,k.startswith('reset'),k.endswith('isolated'))
    assert torch.equal(trace['board'],trace['isolated']) and torch.equal(trace['reset_full'],trace['reset_isolated'])
    assert tuple(vi.fullatt_block_indexes)==GLOBAL
    assert torch.equal(vi(pixels,grid_thw=grid)[perm].reshape(15,16,-1),zs['board'])
    native=vi(tiles_pixel,grid_thw=tile_grid).reshape(15,16,-1)
    meta['multigrid']=delta(native,zs['reset_isolated'])
    assert meta['multigrid']['equal']
    return zs,meta

def one(e,rd,r,b,first):
    assert r['ticket']==b['ticket'] and r['sha256']==b['sha256']
    tiles=list(crops(load_rgb(r)))
    ps=[encode(e,u,112) for u in tiles]
    p=ps[0]
    assert all(torch.equal(q['ids'],p['ids']) and torch.equal(q['pos'],p['pos']) for q in ps)
    t,=templates(e,p,tiles[0],[PROMPT],True,WORDS,first)
    assert torch.equal(t['ids'],p['ids']) and torch.equal(t['pos'],p['pos'])
    zs,meta=variants(e,ps,tiles)
    out={}
    for k,v in zs.items():
        label='full' if k=='tile16' and p['repair'] is None else k
        a=rd.run(p,[t]*15,v,torch.arange(16,device=v.device),label,(0,) if first else (),cap=CAP)
        out[k]=dict(content=tensor_hash(v),text=t['text'],template=t['template'],
                    delta=delta(v,zs['tile16']),answers=a)
    old=b['arms']['tile16']
    for k in ('content','text','template','answers'):
        assert old[k]==out['tile16'][k],k
    return dict(ticket=r['ticket'],sha256=r['sha256'],repairs=[p['repair'] for p in ps],arms=out,checks=meta)

@torch.inference_mode()
def main():
    ids=parents()
    rows=load_panel(ids[0])
    old=read_jsonl(parent_file(ids[2],'local.jsonl'))
    e,rd=setup('7B',ids,WORDS)
    start=time.monotonic()
    with (OUT/'board.jsonl').open('x') as f:
        for i,(r,b) in enumerate(zip(rows,old,strict=True)):
            expired()
            d=one(e,rd,r,b,i==0)
            print(json.dumps(d,allow_nan=False,separators=(',',':')),file=f,flush=True)
            print(i+1,len(rows),rd.calls,round(time.monotonic()-start,2),flush=True)
    save('summary.json',dict(inputs=ids,model='7B',n=len(rows),prompt=PROMPT,cap=CAP,words=WORDS,
         tokens=rd.ids,calls=rd.calls,checks=rd.checks,methods=ARMS,global_blocks=GLOBAL,
         peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))
if __name__=='__main__':main()
