"""NG01. Tokenization inventory using only MU01 panel text and locked tokenizer."""
import json
import re
from itertools import takewhile
from transformers import AutoProcessor
from common import OUT,save,sha
from engine import WEIGHTS,verify_assets
from identical.count import split
from identical.freeze import restore,LIMIT
from scorecard import parents,table

EOT=151645


def overlap(a,b):
    return len(list(takewhile(lambda z:z[0]==z[1],zip(a,b))))


def prompt(processor,text):
    return processor.apply_chat_template([dict(role="user",content=[dict(type="image"),
                dict(type="text",text=text)])],tokenize=False,add_generation_prompt=True)


def fields(d,rs,processor):
    values=[]
    for r,qid in zip(rs,d["questions"],strict=True):
        q,=[u for u in r["questions"] if u["id"]==qid]
        values.append(split(q))
    assert values[0][0]==values[1][0]
    stem=values[0][0].removeprefix("Question: ").strip()
    assert stem and len(stem.splitlines())==1
    ans=[v[2] for v in values]
    assert ans==[d["views"][0]["options"]["ABCDE".index(letter)] for letter in d["views"][0]["targets"]]
    assert ans[0]!=ans[1] and all(ans)
    chat=prompt(processor,stem)
    tok=processor.tokenizer
    enc=lambda text:tok.encode(text,add_special_tokens=False)
    controls=enc(chat)
    ids=[enc(t) for t in ans]
    for s,seq in zip(ans,ids,strict=True):
        assert enc(chat+s+"<|im_end|>")==controls+seq+[EOT]
        assert tok.decode(seq,skip_special_tokens=False,clean_up_tokenization_spaces=False)==s
        assert not set(seq)&set(tok.all_special_ids)
    n=overlap(*ids)
    info=dict(task=d["task"],source=d["source"],rank=d["rank"],raw=d["same_order"],
        first=len(ids[0]),second=len(ids[1]),common=n,equal=len(ids[0])==len(ids[1]),
        shared=n>0,nested=n==min(map(len,ids)),single=max(map(len,ids))==1,
        tail=max(map(len,ids))>n+1,period=sum(bool(re.search(r"[.!?]$",s.rstrip())) for s in ans),
        multiword=min(len(s.split()) for s in ans)>1,
        depends=bool(re.search(r"\b(following|choices?|alternatives?|options?|below|these|listed)\b",stem,re.I)),
        literal=sum(s.lower().strip(" .") in stem.lower() for s in ans),
        pilot=d["rank"]<2 or (d["task"]=="analysis" and d["rank"]==22))
    return dict(uid=d["uid"],stem=stem,chat=chat,answer=ans,ids=ids,info=info)


def main():
    verify_assets()
    proc=AutoProcessor.from_pretrained(WEIGHTS,local_files_only=True,use_fast=False)
    frozen=parents()[0]
    records=[fields(d,r,proc) for d,r in restore(frozen)]
    assert len(records)==129 and sum(z["info"]["pilot"] for z in records)==13
    with (OUT/"inventory.jsonl").open("x") as f:
        for z in records:
            print(json.dumps(z,ensure_ascii=False),file=f)
    overview=[]
    for task in ("all",*LIMIT):
        s=[z["info"] for z in records if task in ("all",z["info"]["task"])]
        overview.append(dict(task=task,n=len(s),max_len=max(max(t["first"],t["second"]) for t in s),
            tokens=sum(t["first"]+t["second"] for t in s),
            **{k:sum(t[k] for t in s) for k in ("raw","common","shared","nested","single","equal","multiword",
                                                  "period","tail","depends","literal","pilot")}))
    table("inventory.csv",overview)
    table("lengths.csv",[z["info"] for z in records])
    table("stems.csv",[dict(stem=stem,n=sum(z["stem"]==stem for z in records)) for stem in sorted({z["stem"] for z in records})])
    save("summary.json",dict(panel=frozen,n=len(records),digest=sha((OUT/"inventory.jsonl").read_bytes()),
                 eot=EOT,preflight=13,revision="3B",inputs=parents()))


if __name__=="__main__":
    main()
