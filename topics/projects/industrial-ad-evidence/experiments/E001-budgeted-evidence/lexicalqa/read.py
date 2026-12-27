"""NG01. No offered list or answer letters. Force both literal completions, one per batch row."""
import json
import sys
import time
import torch
from PIL import Image
from common import OUT,parent_file,read_jsonl,expired,save,sha
from engine import Engine,tensor_hash
from identical.freeze import restore
from lexicalqa.freeze import fields,EOT
from multitask.panel import rgb
from multitask.precision import recover
from multitask.read import selectors
from scorecard import parents,read

ARMS=("full","mean")


def prior(frozen,inputs):
    records={}
    for part,run in zip(("pilot","rest"),inputs,strict=True):
        cfg=read(run)
        assert cfg["frozen"]==frozen and cfg["part"]==part and cfg["model"]=="3B"
        for row in read_jsonl(parent_file(run,"cases.jsonl")):
            assert row["uid"] not in records
            records[row["uid"]]=row["cases"]
    assert len(records)==129
    return records


def sequence(e,prepared,arm,record):
    p=prepared
    v=p["visual"]
    ids,tiles,grid,_,_=selectors(v.new_zeros(196))
    x,ix=(v,ids) if arm=="full" else (v[tiles].float().mean(1).half(),grid)
    assert tensor_hash(x)==record["arms"][arm]["content"] and ix.tolist()==record["arms"][arm]["selected"]
    return e.assemble(p,x,ix)


def packed(e,z,backwards,filler):
    ids=z["ids"]
    width=max(map(len,ids))
    packed=e.model.get_input_embeddings()(torch.tensor([r+[filler]*(width-len(r)) for r in ids],device=e.device))
    order=[(i,j) for i in (0,1) for j in (0,1)]
    if backwards:
        order=order[::-1]
    return width,packed,order


def read_choices(e,data,z,backwards=False):
    width,tail,order=packed(e,z,backwards,151643 if backwards else EOT)
    prefix=data[0]["position_ids"]
    assert torch.equal(data[1]["position_ids"],prefix)
    assert prefix[:,:,-1].min()==prefix[:,:,-1].max()
    length=prefix.shape[-1]
    # All filler slots lie strictly after the last hidden position used to score EOT.
    pos=torch.cat([prefix,prefix[:,:,-1:]+torch.arange(1,width+1,device=e.device)[None,None]],2)
    rows=[torch.cat((data[i]["inputs_embeds"][0],tail[j]),0) for i,j in order]
    x=torch.stack(rows)
    mask=torch.ones((4,length+width),device=e.device,dtype=torch.long)
    out=e.lm(inputs_embeds=x,position_ids=pos.expand(-1,4,-1),attention_mask=mask,use_cache=False)
    pred=out.last_hidden_state[:,length-1:].contiguous()
    logits=e.model.lm_head(pred).float()
    assert torch.isfinite(logits).all()
    assert logits.shape[:2]==(4,width+1)
    n=z["info"]["common"]
    for i in range(2):
        a,b=[order.index((i,j)) for j in (0,1)]
        assert torch.equal(logits[a,:n+1],logits[b,:n+1])
    # Compute log partition for each active position, then gather the observed token.
    lp=torch.log_softmax(logits,dim=-1,dtype=torch.float64)
    result=[[None,None],[None,None]]
    for r,(i,j) in enumerate(order):
        target=z["ids"][j]+[EOT]
        ix=torch.arange(len(target),device=e.device)
        zrow=logits[r,:len(target)]
        val=zrow[ix,target]
        result[i][j]=dict(logp=lp[r,ix,target].tolist(),score=val.tolist(),pred=zrow.argmax(-1).tolist(),
           rank=(1+(zrow>val[:,None]).sum(-1)).tolist(),digest=tensor_hash(zrow))
    return dict(paths=result,position=tensor_hash(pos),length=length,width=width)


@torch.inference_mode()
def main():
    frozen,source,pilot_run,rest_run=parents()[:4]
    previous=prior(frozen,(pilot_run,rest_run))
    cfg=read(source)
    assert cfg["panel"]==frozen and sha(parent_file(source,"inventory.jsonl").read_bytes())==cfg["digest"]
    pilot=sys.argv[1]=="pilot"
    assert sys.argv[1] in ("pilot","rest")
    jobs=restore(frozen)
    inventory=read_jsonl(parent_file(source,"inventory.jsonl"))
    start=time.monotonic()
    e=Engine()
    count=0
    repairs=0
    checked=0
    with (OUT/"records.jsonl").open("x") as f:
        for (d,rs),z in zip(jobs,inventory,strict=True):
            if z["info"]["pilot"]!=pilot:
                continue
            expired()
            assert z==fields(d,rs,e.processor)
            base=previous[d["uid"]]
            pre=[]
            for row,record in zip(rs,base,strict=True):
                im=rgb(row).resize((392,392),Image.Resampling.BICUBIC)
                p=e.prepare(im,392,taps=(16,),prompt=z["stem"])
                assert p["prompt_text"]==z["chat"] and record["image"]==row["sha256"]
                fix=recover(e,p)
                repairs+=int(fix is not None)
                assert fix==record["repair"] and tensor_hash(p["visual"])==record["visual"]
                pre.append(p)
            assert torch.equal(pre[0]["ids"],pre[1]["ids"]) and torch.equal(pre[0]["pos"],pre[1]["pos"])
            result={}
            for arm in ARMS:
                data=[sequence(e,p,arm,record) for p,record in zip(pre,base,strict=True)]
                result[arm]=read_choices(e,data,z)
                if count==0 or (pilot and z["info"]["rank"]==0):
                    assert result[arm]==read_choices(e,data,z,True)
                    checked+=1
            out=dict(uid=d["uid"],arms=result,prompt=sha(z["chat"].encode()),
                     ids=tensor_hash(pre[0]["ids"]),images=d["digests"])
            print(json.dumps(out,allow_nan=False),file=f,flush=True)
            count+=1
            if count%10==1:
                print(count,round(time.monotonic()-start,2),flush=True)
    assert count==(13 if pilot else 116)
    save("summary.json",dict(inputs=parents(),items=count,pilot=pilot,arms=ARMS,side=392,cap=None,
                  order_checks=checked,repairs=repairs,elapsed=time.monotonic()-start,model="3B"))


if __name__=="__main__":
    main()
