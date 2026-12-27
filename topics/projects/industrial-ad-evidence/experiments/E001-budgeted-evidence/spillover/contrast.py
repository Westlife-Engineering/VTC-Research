"""MC02. Fixed length outer edits, counterfactual neutral and repeated interiors."""
import sys
import json
import time
import torch
from common import OUT,expired,parent_file,product_rows,read_jsonl,save,sha,PRODUCTS,EXPAND
from engine import tensor_hash,IMAGE_TOKEN
from roles.data import load_rgb
from scorecard import parents,read
from semanticpair.cards import large,render,crop,card
from spillover.probe import Probe,WORDS,CODES,paints

ARMS=("full","target","quiet","mid","flip","outer","null","repeat","tile")


def assemble(v,neutral,q):
    grid=torch.arange(64,device=v.device)
    quad=2*(grid//32)+grid%8//4
    within=grid//8%4*8+grid%4
    repeat=within+(q//2)*32+(q%2)*4
    assert torch.equal(repeat[quad==q],grid[quad==q])
    assert torch.all(torch.bincount(repeat,minlength=64)==4*(quad==q))
    coords=torch.cat((repeat,64+repeat))
    assert torch.all(v[:64].ne(v[64:]).any(1))
    assert torch.equal(neutral[:64],neutral[64:])
    flip=v.reshape(2,64,-1).flip(0).reshape(v.shape)
    average=((v.float()+flip.float())*.5).half()
    assert torch.equal(average[:64],average[64:])
    t=(quad==q).repeat(2)[:,None]
    tile=v.index_select(0,coords)
    return dict(quiet=torch.where(t,v,neutral),mid=torch.where(t,v,average),
                flip=torch.where(t,v,flip),outer=torch.where(t,neutral,v),repeat=tile,tile=tile),coords


class Contrast(Probe):
    def evaluate(self,values,coords=None,trace=None):
        obs={}
        for w in WORDS:
            for c in CODES:
                x=self.cache[224,w,c]
                ids=x["input_ids"]
                where=ids==IMAGE_TOKEN
                loc=torch.where(where[0])[0]
                pos=x["position_ids"]
                if coords is not None:
                    fresh=pos.clone()
                    fresh[:,:,loc]=pos.index_select(2,loc[coords])
                    assert torch.equal(fresh[:,:,~where[0]],pos[:,:,~where[0]])
                    assert not torch.equal(fresh,pos)
                    pos=fresh
                emb=x["inputs_embeds"].clone()
                emb[where]=values
                seen=[]
                if trace is not None:
                    def note(m,args):
                        seen.append(args[0].shape[1])
                    h=self.e.lm.layers[0].register_forward_pre_hook(note)
                try:
                    z=self.e.model(inputs_embeds=emb,position_ids=pos,
                           attention_mask=x["attention_mask"],use_cache=False).logits[0,-1]
                finally:
                    if trace is not None:
                        h.remove()
                key=w+"."+c
                obs[key]=self.measure(z,c)
                if trace is not None:
                    assert seen==[ids.shape[1]]
                    trace[key]=dict(first_length=seen[0],positions=tensor_hash(pos),
                            inputs=tensor_hash(emb),logits=tensor_hash(z))
        return obs

    def basic(self,x):
        image=card(x,x,1)
        base=self.process(image,WORDS[0],CODES[0])
        n=self.e.vi(base["pixel_values"],grid_thw=base["image_grid_thw"])
        assert torch.equal(n[:64],n[64:])
        return n,self.evaluate(n)


@torch.inference_mode()
def main():
    start=time.monotonic()
    part=sys.argv[1]
    old=parents()[0]
    cfg=read(old)
    pilot=part=="probe"
    assert cfg["part"]==("a" if pilot else part)
    assert cfg["words"]==list(WORDS) and cfg["codes"]==list(CODES)
    raw=read_jsonl(parent_file(old,"events.jsonl"))
    events={(r["product"],r["j"],r["q"],r["order"]):r for r in raw}
    assert len(events)==96
    products=PRODUCTS+EXPAND
    pick=dict(probe=products[:1],a=products[:3],b=products[3:])[part]
    tower=Contrast()
    checked=[]
    audit={}
    count=0
    n=0
    with (OUT/"events.jsonl").open("x") as out:
        for p in pick:
            rows=product_rows(p,"trainfit",("trainfit",))["trainfit"]
            for j,row in enumerate(rows[:1 if pilot else 4]):
                assert row["official_pool"]=="train" and not row["label"]
                patch=crop(load_rgb(row),events[p,j,0,1]["window"])
                for q in range(1 if pilot else 4):
                    images=paints(patch,q)
                    for order in (1,-1):
                        expired()
                        prior=events[p,j,q,order]
                        image=card(*images,order)
                        assert prior["id"]==row["id"] and prior["digest"]==sha(image.tobytes())
                        if q==0 and order==1:
                            anchor,_,trace,_,v=tower.replay(image,q,not n)
                            assert anchor==prior["obs"]
                            checked.extend(trace)
                            neutral,blank=tower.basic(render(large(patch,224),0))
                            count+=len(anchor)+len(blank)
                        else:
                            _,v,_=tower.trace(image,q)
                        if order==1:
                            first=v
                        else:
                            assert torch.equal(first.view(2,-1).flip(0),v.view(2,-1))
                        reps,coords=assemble(v,neutral,q)
                        obs={k:m for k,m in prior["obs"].items() if k.startswith(("full.","target."))}
                        obs.update({"null."+k:m for k,m in blank.items()})
                        for a,y in reps.items():
                            replay=tower.evaluate(y,coords if a=="repeat" else None,
                                         audit.setdefault(a,{}) if not n else None)
                            obs.update({a+"."+k:m for k,m in replay.items()})
                            count+=len(replay)
                        assert len(obs)==len(ARMS)*len(WORDS)*len(CODES)
                        result=dict(prior,obs=obs)
                        print(json.dumps(result,allow_nan=False),file=out,flush=True)
                        n+=1
                print(p,j,n,count,round(time.monotonic()-start,2),flush=True)
    for k,r in audit["tile"].items():
        assert r["inputs"]==audit["repeat"][k]["inputs"] and r["positions"]!=audit["repeat"][k]["positions"]
        for a in ("quiet","mid","flip","outer"):
            assert audit[a][k]["positions"]==r["positions"]
    assert n==(2 if pilot else 96)
    assert len(checked)==48
    save("checks.json",dict(anchors=checked,replay=audit))
    save("summary.json",dict(part=part,probe=pilot,old=old,n=n,queries=count,arms=ARMS,words=WORDS,codes=CODES,
         protocol=tower.protocol(WORDS,CODES),peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
