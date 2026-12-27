"""C09. Intervene on every subset of four disjoint groups of text queries.

Change the relative weights of the same four visual keys versus a permutation.
Keep the total visual share conditional on each current query and key set.
Position IDs and answer vocabulary are fixed. No generated token is fed back.
"""
import json
import torch
from common import OUT,expired,save,paired,parent_file,read_jsonl
from engine import Engine,PROMPT
from evidence.verify import groups
from layout.area_weight import weights,run
from roles.data import load_rgb
from scorecard import parents,read

LABELS=("vision_end","instruction","template","last_input")


def partition(e,q,prompt):
    post=q["ids"][0,q["prefix"]+q["n"]:].tolist()
    words=e.tokenizer.encode(prompt,add_special_tokens=False)
    assert post[0]==151653 and post[1:1+len(words)]==words
    rest=post[len(words)+1:]
    assert e.tokenizer.decode(rest)=="<|im_end|>\n<|im_start|>assistant\n"
    assert e.tokenizer.decode(rest[-1:])=="\n" and len(rest)>1
    return [post[:1],words,rest[:-1],rest[-1:]]


@torch.inference_mode()
def main():
    prev=parents()[0]
    cfg=read(prev,"design.json")
    p=cfg["product"]
    rows,h,g,ref=groups(p)
    a=read_jsonl(parent_file(cfg["base"],"predictions.jsonl"))
    b=read_jsonl(parent_file(prev,"predictions.jsonl"))
    for z in (a,b):
        paired(z,rows+h)
    assert cfg["template"]==ref[0]["id"]
    e=Engine()
    first=e.prepare(load_rgb(ref[0]),392)
    template=first["visual"]
    parts=partition(e,first,PROMPT)
    save("design.json",dict(product=p,source=prev,c07=cfg["base"],side=392,k=49,
                            template=ref[0]["id"],prompt=PROMPT,labels=LABELS,ids=parts,
                            decoded=[e.tokenizer.decode(t) for t in parts],
                            regression="C07 intact zero, C08 replacement zero and all four suffix endpoints",
                            rule="Group i has visual weights changed at every layer iff bit i is set."))
    peak=0.
    with (OUT/"predictions.jsonl").open("x") as f:
        for j,r in enumerate(rows+h):
            expired()
            q=e.prepare(load_rgb(r),392)
            assert partition(e,q,PROMPT)==parts
            ix,hot=a[j]["indices"],a[j]["hot"]
            w=weights(ix,hot,r["id"])
            alt=q["visual"].clone()
            alt[hot]=template[hot]
            res={};errors={}
            for phase,mem in (("intact",q["visual"]),("replace",alt)):
                for rule in ("roi","placebo"):
                    name=phase+"."+rule
                    key=name+".keepSuffix"
                    vals=[]
                    for s in range(16):
                        if not s and rule=="placebo":
                            vals.append(res[phase+".roi"][0])
                            continue
                        val,err=run(e,q,ix,w[rule],f"keepGroups/{s}/{len(parts[1])}",mem)
                        vals.append(val)
                        errors[name]=max(err,errors.get(name,0.))
                    assert vals[-1]==b[j]["score"][key],(j,key,vals[-1],b[j]["score"][key])
                    assert vals[0]==(a[j]["score"]["zero.all"] if phase=="intact" else b[j]["score"]["replace.zero"])
                    res[name]=vals
            peak=max(peak,max(errors.values()))
            log=dict(product=p,id=r["id"],role=r["role"],score=res,error=errors)
            f.write(json.dumps(log,allow_nan=False)+"\n")
            f.flush()
            if j%5==0:
                print(p,j,len(a),peak)
    save("summary.json",dict(product=p,source=prev,n=len(a),peak_log_error=peak,
                             peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
