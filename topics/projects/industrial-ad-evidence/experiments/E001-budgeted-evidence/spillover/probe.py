"""MC01. Native two-image template. Only the chosen 112 square changes."""
import json
import sys
import time
import numpy as np
import torch
from common import PRODUCTS,EXPAND,OUT,expired,parent_file,product_rows,read_jsonl,save,sha
from engine import IMAGE_TOKEN,tensor_hash
from roles.data import load_rgb
from scorecard import parents,read
from semanticpair.cards import COLOUR,QUALITY,card,crop,large,pair,render
from semanticpair.cross import Crossing

TAPS=(7,8,16,24,32)
WORDS=COLOUR+QUALITY
CODES=("LR.p.p","LR.m.p")
REGIONS=("target","across","vertical","opposite")
ARMS=("full","omit")+REGIONS
GRID=np.arange(64)
QUAD=2*(GRID//32)+(GRID%8//4)


def paints(patch,region):
    x=large(patch,224)
    y,z=divmod(region,2)
    sl=np.s_[112*y:112*(y+1),112*z:112*(z+1)]
    out=[]
    for sign in (1,-1):
        a=render(x,0)
        a[sl]=render(x,6*sign)[sl]
        out.append(a)
    d=out[0].astype(int)-out[1]
    np.testing.assert_array_equal(d[sl],np.broadcast_to([60,-12,-60],(112,112,3)))
    d[sl]=0
    assert not d.any()
    return out


def compare(x,region,block):
    z=x.reshape(2,64,-1).float()
    gap=z[0]-z[1]
    rows={}
    for k,key in enumerate(REGIONS):
        ids=torch.as_tensor(GRID[QUAD==(region^k)],device=x.device)
        part=gap[ids]
        denom=z[:,ids].norm()/(2**.5)
        rows[key]=dict(changed=int(part.ne(0).any(1).sum()),peak=float(part.abs().max()),
                       relative=float(part.norm()/denom))
        if block in ("input",7):
            assert (rows[key]["changed"]>0)==(k==0)
    return rows


class Probe(Crossing):
    def trace(self,image,region):
        v=self.e.vi
        base=self.process(image,WORDS[0],CODES[0])
        grid=base["image_grid_thw"]
        px=base["pixel_values"]
        order,bounds=v.get_window_index(grid.cpu())
        inv=order.argsort().to(px.device)
        assert sorted(order.tolist())==list(range(128))
        assert [i+1 for i in v.fullatt_block_indexes]==[8,16,24,32]
        for j,row in enumerate(order.reshape(-1,16).numpy()):
            assert set(row)==set(GRID[QUAD==j%4]+64*(j//4))
        raw={}
        def hook(i):
            def keep(module,args,value):
                raw[i]=value
            return keep
        handles=[v.blocks[i-1].register_forward_hook(hook(i)) for i in TAPS]
        try:
            visual=v(px,grid_thw=grid)
        finally:
            for h in handles:
                h.remove()
        assert visual.shape==(128,2048)
        stats={"input":compare(px,region,"input")}
        for i in TAPS:
            x=raw[i].reshape(128,4,1280).index_select(0,inv)
            stats[str(i)]=compare(x,region,i)
        stats["merger"]=compare(visual,region,"merger")
        return base,visual,stats

    def replay(self,image,region,audit=False):
        base,v,stats=self.trace(image,region)
        obs={}
        checks=[]
        for w in WORDS:
            for c in CODES:
                key=(224,w,c)
                if key not in self.cache or audit:
                    native=self.cache_text(image,w,c,base)
                x=self.cache[key]
                ids=x["input_ids"][0]
                vision=ids==IMAGE_TOKEN
                emb=x["inputs_embeds"].clone()
                emb[0,vision]=v
                for arm in ARMS:
                    a=GRID if arm=="full" else GRID[QUAD!=region] if arm=="omit" else GRID[QUAD==(region^REGIONS.index(arm))]
                    chosen=np.concatenate((a,a+64))
                    mask=~vision
                    loc=torch.where(vision)[0][torch.as_tensor(chosen,device=v.device)]
                    mask[loc]=True
                    active=torch.where(mask)[0]
                    pos=x["position_ids"].index_select(2,active)
                    store=emb.index_select(1,active)
                    assert len(active)==len(ids)-128+len(chosen)
                    assert torch.equal(pos[:,:,~vision[active]],x["position_ids"][:,:,~vision])
                    if audit:
                        seen=[]
                        def note(m,args):
                            seen.append(args[0].shape[1])
                        h=self.e.lm.layers[0].register_forward_pre_hook(note)
                    try:
                        z=self.e.model(inputs_embeds=store,position_ids=pos,
                           attention_mask=x["attention_mask"].index_select(1,active),use_cache=False).logits[0,-1]
                    finally:
                        if audit:
                            h.remove()
                    label=arm+"."+w+"."+c
                    obs[label]=self.measure(z,c)
                    if audit:
                        assert seen==[len(active)]
                        if arm=="full":
                            assert torch.equal(z,self.e.model(**native).logits[0,-1])
                        checks.append(dict(label=label,original=arm=="full",positions=tensor_hash(pos),
                            first_length=seen[0],ids=ids[active].tolist(),coords=chosen.tolist(),logits=tensor_hash(z)))
        return obs,stats,checks,base["pixel_values"],v


@torch.inference_mode()
def main():
    start=time.monotonic()
    old=parents()[0]
    part=sys.argv[1]
    assert part in ("probe","a","b") and read(old)["selection"]
    products=PRODUCTS+EXPAND
    selected=dict(probe=products[:1],a=products[:3],b=products[3:])[part]
    e=Probe()
    prev=read_jsonl(parent_file(old,"events.jsonl"))
    assert len(prev)==48
    checks=[]
    n=0
    base_matches=0
    with (OUT/"events.jsonl").open("x") as out:
        for p in selected:
            train=product_rows(p,"trainfit",("trainfit",))["trainfit"]
            for j,r in enumerate(train[:1 if part=="probe" else 4]):
                assert r["official_pool"]=="train" and not r["label"]
                before=[a for a in prev if a["id"]==r["id"]]
                assert {a["order"] for a in before}=={1,-1} and len(before)==2
                loc=before[0]["window"]
                patch=crop(load_rgb(r),loc)
                if not n:
                    for prior in before:
                        previous=card(*pair(patch,patch,6,224),prior["order"])
                        assert prior["hash"]==sha(previous.tobytes())
                        answers,_=e.observe(previous,COLOUR,CODES)
                        for k,value in answers.items():
                            assert prior["obs"][k]==value
                            base_matches+=1
                for q in range(1 if part=="probe" else 4):
                    expired()
                    left,right=paints(patch,q)
                    for order in (1,-1):
                        image=card(left,right,order)
                        obs,stats,trace,px,v=e.replay(image,q,not n)
                        checks.extend(trace)
                        if order==1:
                            old_px,old_v=px,v
                        else:
                            for a,b in ((old_px,px),(old_v,v)):
                                assert torch.equal(a.view(2,-1).flip(0),b.view(2,-1))
                        record=dict(id=r["id"],product=p,j=j,window=loc,q=q,order=order,
                            digest=sha(image.tobytes()),obs=obs,stats=stats)
                        print(json.dumps(record,allow_nan=False),file=out,flush=True)
                        n+=1
                print(p,j,n,round(time.monotonic()-start,2),flush=True)
    assert n==(2 if part=="probe" else 96)
    assert base_matches==8 and len(checks)==len(ARMS)*len(CODES)*len(WORDS)
    save("checks.json",checks)
    save("summary.json",dict(old=old,part=part,n=n,queries=len(checks)*n,matched=base_matches,
       controls=sum(t["original"] for t in checks),words=WORDS,arms=ARMS,codes=CODES,
       protocol=e.protocol(WORDS,CODES),peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
