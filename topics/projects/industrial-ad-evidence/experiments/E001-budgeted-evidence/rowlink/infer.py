"""Native row-link probe. Keep the existing MB reader and collect the actual first token."""
import sys,json,time
import torch
from common import save,expired,OUT,sha,parent_file,read_jsonl
from engine import Engine,tensor_hash
from contrast.language import Sharded
from binding.reader import Reader
from binding.panel import CS,base,rows
from rowlink.marks import draw,layouts,questions
from scorecard import parents,read


@torch.inference_mode()
def main():
    model,stage,begin,end=sys.argv[1:]
    assert model in ("3","7") and stage in ("pilot","compress")
    begin,end=int(begin),int(end)
    e=Engine() if model=="3" else Sharded(read(parents()[0])["source"])
    rd=Reader(e,questions())
    layout={k:torch.as_tensor(a,device=e.device) for k,a in layouts().items()}
    if stage=="pilot":
        layout={"full":layout["full"]}
    else:
        pilot=parents()[0 if model=="3" else 1]
        old={(d["id"],d["u"],d["v"]):d for d in read_jsonl(parent_file(pilot,"events.jsonl"))}
    names=list(range(6))
    clock=time.monotonic()
    count=0
    tokens=set()
    with (OUT/"events.jsonl").open("x") as f:
        for row in rows(names,begin,end):
            rgb=base(row)
            for u,v in CS:
                expired()
                image=draw(rgb,u,v)
                p=rd.prepare(image)
                arms={}
                for tag,ix in layout.items():
                    z=rd.answer(tag,p["visual"][ix],ix,p)
                    tokens.update(z["top"])
                    arms[tag]=z
                data=dict(id=row["id"],product=row["product"],u=u,v=v,rgb=sha(image.tobytes()),
                          base=sha(rgb.tobytes()),arms=arms)
                if stage!="pilot" and (row["id"],u,v) in old:
                    prior=old.pop((row["id"],u,v))
                    assert data["rgb"]==prior["rgb"] and arms["full"]==prior["arms"]["full"]
                print(json.dumps(data,allow_nan=False),file=f,flush=True)
                count+=1
            print(model,row["product"],count,round(time.monotonic()-clock,2),flush=True)
    assert count==24*(end-begin)
    if stage!="pilot":
        assert not old
    vocab={str(t):e.tokenizer.decode([t]) for t in sorted(tokens)}
    save("summary.json",dict(inputs=parents(),model=model,stage=stage,start=begin,end=end,
         questions=rd.qs,tokens=rd.tokens,text=rd.text,vocab=vocab,calls=rd.calls,
         checks=rd.checks,rows={k:len(v) for k,v in layout.items()},n=count,
         peak=[int(torch.cuda.max_memory_allocated(i)) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
