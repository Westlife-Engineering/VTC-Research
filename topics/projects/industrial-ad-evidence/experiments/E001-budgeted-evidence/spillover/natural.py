"""MC03. Symmetric proposals from G05. Leave the natural images unchanged."""
import json
import sys
import time
import numpy as np
import torch
from common import OUT,expired,parent_file,read_jsonl,save,sha
from engine import IMAGE_TOKEN,tensor_hash
from evidence.verify import load_map
from bias.exchange import propose,pair_table
from scorecard import read,parents
from semanticpair.cards import crop,pair,card
from semanticpair.design import blind_order
from spillover.probe import Probe,WORDS,CODES,GRID,QUAD
from spillover.contrast import Contrast
from roles.data import load_rgb

REG=("target","across","vertical","opposite")
ARMS=("full",*REG,"omit","mid","flip","repeat")


def assign(x,y,prior):
    a,b=np.maximum(x,y),np.maximum(y,x)
    assert np.array_equal(a,b) and a.shape==(196,)
    where=propose(x,y)[0]["hot"]
    assert where==prior["window"]==propose(y,x)[0]["hot"]
    cells=where[0]+np.array([0,1,14,15])
    assert cells.tolist()==where
    q=int(np.argmax(a[cells]))
    # Half-open geometric extents, not the support of the bicubic kernel.
    u,v=divmod(int(cells[q]),14)
    r,c=divmod(int(cells[0]),14)
    yy,xx=np.divmod(GRID,8)
    keep=(r+yy//4==u)&(c+xx//4==v)
    assert np.array_equal(keep,QUAD==q) and keep.sum()==16
    return q,a[cells].tolist()


def sliced(model,v,q,arm,trace):
    loc=GRID[QUAD!=q] if arm=="omit" else GRID[QUAD==(q^REG.index(arm))]
    ix=torch.as_tensor(np.concatenate((loc,64+loc)),device=v.device)
    seen={}
    for w in WORDS:
        for c in CODES:
            x=model.cache[224,w,c]
            vis=x["input_ids"][0]==IMAGE_TOKEN
            original=torch.where(vis)[0]
            mask=~vis
            mask[original[ix]]=True
            keep=torch.where(mask)[0]
            pos=x["position_ids"].index_select(2,keep)
            emb=x["inputs_embeds"].clone()
            emb[0,vis]=v
            assert torch.equal(pos[:,:,~vis[keep]],x["position_ids"][:,:,~vis])
            lengths=[]
            if trace is not None:
                def note(m,args):
                    lengths.append(args[0].shape[1])
                hook=model.e.lm.layers[0].register_forward_pre_hook(note)
            try:
                z=model.e.model(inputs_embeds=emb.index_select(1,keep),position_ids=pos,
                    attention_mask=x["attention_mask"].index_select(1,keep),use_cache=False).logits[0,-1]
            finally:
                if trace is not None:
                    hook.remove()
            key=arm+"."+w+"."+c
            seen[key]=model.measure(z,c)
            if trace is not None:
                assert lengths==[len(keep)] and len(keep)==len(vis)-128+len(ix)
                trace[key]=dict(first=lengths[0],pos=tensor_hash(pos),logits=tensor_hash(z),coords=ix.tolist())
    return seen


@torch.inference_mode()
def main():
    old=parents()[0]
    prior=read(old)
    src=prior["parents"][2]
    assert parents()[1]==src and not prior["smoke"]
    p,side,rows,h,g,names,heat=load_map(src)
    assert p==prior["product"] and side==392
    tab=pair_table(rows,h,g)
    records=read_jsonl(parent_file(old,"events.jsonl"))
    obs={(r["j"],r["order"]):r for r in records if r["loc"]=="hot" and r["shade"]=="rgb"}
    maps=heat[:,names.index("16.raw.eight")]
    assert len(obs)==len(tab)*2
    model=Contrast()
    assert json.loads(json.dumps(model.protocol(WORDS,CODES)))==prior["protocol"]
    start=time.monotonic()
    smoke="probe" in sys.argv
    checks={}
    pure=extra=0
    with (OUT/"events.jsonl").open("x") as out:
        for j,(kind,i,k) in enumerate(tab):
            if smoke and j not in (0,len(tab)-1):
                continue
            expired()
            a,b=(rows+h)[i],(rows+h)[k]
            ids=[a["id"],b["id"]]
            orientation=blind_order(ids)
            meta=obs[j,orientation]
            assert meta["kind"]==kind and meta["ids"]==ids
            q,s=assign(maps[i],maps[k],meta)
            patches=[crop(load_rgb(r),meta["window"]) for r in (a,b)]
            u,v=pair(*patches,None,224)
            for order in (orientation,-orientation):
                prev=obs[j,order]
                image=card(u,v,order)
                assert prev["hash"]==sha(image.tobytes()) and prev["window"]==meta["window"]
                assert prev["primary"]==(order==orientation)
                base=model.process(image,WORDS[0],CODES[0])
                x=model.e.vi(base["pixel_values"],grid_thw=base["image_grid_thw"])
                initial=not pure
                if initial:
                    for w in WORDS:
                        for c in CODES:
                            native=model.cache_text(image,w,c,base)
                            z=model.e.model(**native).logits[0,-1]
                            assert model.measure(z,c)==prev["obs"][w+"."+c]
                            checks["native."+w+"."+c]=tensor_hash(z)
                if order==orientation:
                    anchor=x
                else:
                    assert torch.equal(anchor.reshape(2,-1).flip(0),x.reshape(2,-1))
                original=model.evaluate(x,trace=checks.setdefault("full",{}) if initial else None)
                assert original==prev["obs"]
                pure+=len(original)
                if initial:
                    for key,r in checks["full"].items():
                        assert checks["native."+key]==r["logits"]
                answers={"full."+key:r for key,r in original.items()}
                for arm in (*REG,"omit"):
                    answers.update(sliced(model,x,q,arm,checks if initial else None))
                flag=torch.as_tensor(QUAD==q,device=x.device).repeat(2)[:,None]
                other=x.reshape(2,64,-1).flip(0).reshape_as(x)
                mid=((x.float()+other.float())*.5).half()
                assert torch.equal(mid[:64],mid[64:])
                for arm,external in (("mid",mid),("flip",other)):
                    mix=torch.where(flag,x,external)
                    record=model.evaluate(mix,trace=checks.setdefault(arm,{}) if initial else None)
                    answers.update({arm+"."+key:r for key,r in record.items()})
                grid=torch.arange(64,device=x.device)
                within=grid//8%4*8+grid%4
                repeat=within+(q//2)*32+(q%2)*4
                coords=torch.cat((repeat,64+repeat))
                assert torch.all(torch.bincount(repeat,minlength=64)==4*flag[:64,0])
                copies=model.evaluate(x[coords],coords,checks.setdefault("repeat",{}) if initial else None)
                answers.update({"repeat."+key:r for key,r in copies.items()})
                assert len(answers)==8*len(ARMS)
                extra+=len(answers)-len(original)
                item=dict(product=p,j=j,kind=kind,ids=ids,window=meta["window"],q=q,heat=s,
                          order=order,primary=prev["primary"],image=prev["hash"],obs=answers)
                print(json.dumps(item,allow_nan=False),file=out,flush=True)
            print(p,j,len(tab),pure,extra,round(time.monotonic()-start,2),flush=True)
    assert pure==16*(2 if smoke else len(tab)) and extra==8*pure
    save("checks.json",checks)
    save("summary.json",dict(old=old,source=src,part=p,probe=smoke,paired=pure//16,matched=pure,
         queries=pure+extra,arms=ARMS,words=WORDS,codes=CODES,protocol=model.protocol(WORDS,CODES),
         peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
