"""MT01. Token roles are fixed by prompt text before model inference."""
import json
from transformers import AutoProcessor
from engine import WEIGHTS,verify_assets
from common import OUT,save
from multitask.panel import panel
from multitask.vqa import QUESTION
from scorecard import parents,table


def locate(tok,prompt,options):
    def encode(s):
        return tok.encode(s,add_special_tokens=False)
    def decode(ids):
        return tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    lines=[f"{chr(65+j)}. {v}\n" for j,v in enumerate(options)]
    assert prompt.endswith("".join(lines)) and prompt.startswith("Question: ")
    intro="<|vision_end|>"+QUESTION
    stop=encode(intro+prompt)
    lead=encode(intro+"Question:")
    stem=encode(intro+prompt[:-sum(map(len,lines))])
    assert len(lead)==9 and lead==stem[:len(lead)] and stem==stop[:len(stem)]
    starts=[]
    at=len(stem)
    for j,line in enumerate(lines):
        ids=encode(line)
        assert decode(ids)==line and stop[at:at+len(ids)]==ids
        decoded=[decode([v]) for v in ids]
        assert decoded[0]==chr(65+j) and decoded[1]=="." and decoded[-1].endswith("\n")
        lex=[t+at for t,value in enumerate(decoded) if t>=2 and any(c.isalnum() for c in value)]
        assert lex and lex[-1]<at+len(ids)-1
        starts.append(dict(label=at,dot=at+1,begin=lex[0],end=lex[-1],newline=at+len(ids)-1,
                       bare=decoded[-1]=="\n",adjacent=lex[-1]==at+len(ids)-2))
        at+=len(ids)
    assert at==len(stop)
    n=len(stop)-len(stem)
    x=len(stem)
    e=dict(U=9,S=x,O=at,T=at+4)
    w=[starts[0],starts[-1]]
    roles=("label","dot","begin","end","newline")
    use={r:[a[r] for a in w] for r in roles}
    use.update(lead=[7,8],stem=[x-2,x-1],template=[at+2,at+3],uniform=[x+n//4,x+3*n//4])
    return dict(ends=e,positions=use,slots=w,num=len(options))


def main():
    verify_assets()
    tok=AutoProcessor.from_pretrained(WEIGHTS,local_files_only=True,use_fast=False).tokenizer
    rows=panel(parents()[0],"pilot")
    entries=[]
    records=[]
    with (OUT/"roles.jsonl").open("x") as f:
        for i,r in enumerate(rows):
            unit=[]
            for j,q in enumerate(r["questions"]):
                rec=locate(tok,q["prompt"],q["options"])
                unit.append(rec)
                flags=rec["slots"]
                entries.append(dict(bare=sum(a["bare"] for a in flags),adjacent=sum(a["adjacent"] for a in flags),
                     single=sum(a["begin"]==a["end"] for a in flags),num=rec["num"]))
                for role,loc in rec["positions"].items():
                    assert len(set(loc))==2 and all(0<=v<rec["ends"]["T"] for v in loc)
                    records.append(dict(i=i,j=j,role=role,d1=rec["ends"]["T"]-loc[0],d2=rec["ends"]["T"]-loc[1]))
            print(json.dumps(dict(roles=unit)),file=f)
    fields=list(unit[0]["positions"])
    table("slots.csv",records)
    table("positions.csv",[dict(role=k,n=len(z),**{d:sum(x[d] for x in z)/len(z) for d in ("d1","d2")})
                            for k in fields for z in [[t for t in records if t["role"]==k]]])
    table("coverage.csv",[dict(flag=k,count=v,n=sum(t[k]==v for t in entries))
                for k in entries[0] for v in sorted(set(t[k] for t in entries))])
    assert len(rows)==24 and len(entries)==119
    save("summary.json",dict(items=len(rows),questions=len(entries),roles=fields))


if __name__=="__main__":
    main()
