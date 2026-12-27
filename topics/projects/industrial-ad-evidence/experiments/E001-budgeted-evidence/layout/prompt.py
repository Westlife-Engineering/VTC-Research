"""C10. Single-token predicate swap in the exact C09 frame.

Replacing just ' defective' keeps every visual row, all positions and all
other tokens fixed. The reference intervention always uses the suspect rows.
"""
import json
import torch
from common import OUT,expired,save,paired,parent_file,read_jsonl
from engine import Engine,PROMPT
from evidence.verify import groups
from layout.area_weight import weights,run
from layout.suffix import partition
from roles.data import load_rgb
from scorecard import parents,read

WORDS=("defective","damaged","normal","flawless","red")
MODES=(0,2,4,15)


def build(e,img,base):
    text={};ident={}
    for word in WORDS:
        s=PROMPT.replace("defective",word)
        inp=e.inputs(img,392,prompt=s)
        pos,_=e.model.get_rope_index(inp["ids"],inp["grid"],attention_mask=inp["mask"])
        group=partition(e,inp,s)
        assert len(group[1])==16 and e.tokenizer.decode([group[1][5]])==" "+word
        assert torch.equal(pos,base["pos"]) and torch.equal(inp["pixels"],base["pixels"])
        change=torch.where(inp["ids"][0]!=base["ids"][0])[0].tolist()
        assert change==([] if word==WORDS[0] else [inp["prefix"]+inp["n"]+6])
        emb=e.model.get_input_embeddings()(inp["ids"])
        text[word]=dict(ids=inp["ids"],after=emb[:,inp["prefix"]+inp["n"]:].clone(),prompt_text=inp["prompt_text"])
        ident[word]=dict(prompt=s,token=group[1][5],post=group)
    return text,ident


@torch.inference_mode()
def main():
    base=parents()[0]
    config=read(base,"design.json")
    p=config["product"]
    rows,h,g,ref=groups(p)
    prev=read_jsonl(parent_file(base,"predictions.jsonl"))
    loc=read_jsonl(parent_file(config["c07"],"predictions.jsonl"))
    for q in (prev,loc):
        paired(q,rows+h)
    assert config["template"]==ref[0]["id"]
    e=Engine()
    sample=load_rgb(ref[0])
    proto=e.prepare(sample,392)
    text,ident=build(e,sample,proto)
    assert ident[WORDS[0]]["post"]==config["ids"]
    save("design.json",dict(product=p,source=base,c07=config["c07"],side=392,k=49,words=WORDS,
                            template=ref[0]["id"],versions=ident,modes=MODES,scope="C09, single adjective token at index 5",
                            changed="one language embedding. Prompt suffix groups 0 none, 2 instruction, 4 template, 15 all."))
    peak=0.
    with (OUT/"predictions.jsonl").open("x") as f:
        for j,r in enumerate(rows+h):
            expired()
            q=e.prepare(load_rgb(r),392)
            assert all(torch.equal(q[k],proto[k]) for k in ("pos","ids","before","after","grid"))
            ix,hot=loc[j]["indices"],loc[j]["hot"]
            w=weights(ix,hot,r["id"])
            alt=q["visual"].clone()
            alt[hot]=proto["visual"][hot]
            if j==0:
                # Validate reuse against one independent processor+vision read per prompt.
                for word in WORDS[1:]:
                    new=e.prepare(load_rgb(r),392,prompt=ident[word]["prompt"])
                    assert all(torch.equal(new[k],q[k]) for k in ("pos","visual","before"))
                    assert torch.equal(new["after"],text[word]["after"])
            ctrl,err=run(e,q,ix,w["roi"],"keepGroups/15/16")
            assert ctrl==prev[j]["score"]["intact.roi"][15]
            peak=max(err,peak)
            res={}
            for word in WORDS[1:]:
                info=dict(q,**text[word])
                vals={}
                for phase,mem in (("intact",q["visual"]),("replace",alt)):
                    for rule in ("roi","placebo"):
                        name=phase+"."+rule
                        v=[]
                        for s in MODES:
                            if not s and rule=="placebo":
                                v.append(vals[phase+".roi"][0])
                                continue
                            z,err=run(e,info,ix,w[rule],f"keepGroups/{s}/16",mem)
                            v.append(z)
                            peak=max(peak,err)
                        vals[name]=v
                res[word]=vals
            out=dict(id=r["id"],product=p,role=r["role"],score=res,control=ctrl)
            f.write(json.dumps(out,allow_nan=False)+"\n")
            f.flush()
            if j%5==0:
                print(p,j,len(rows+h),peak)
    save("summary.json",dict(product=p,n=len(prev),source=base,peak_log_error=peak,
                              peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
