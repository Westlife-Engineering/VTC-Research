"""NC01. Identify common positions and immutable pairs. Does not load model responses."""
from common import save
from engine import WEIGHTS,verify_assets
from multitask.vqa import QUESTION
from multitask.panel import panel
from scorecard import parents
from transformers import AutoProcessor

WORDS=dict(check="Size, shape, color, surface, texture, position, parts, defects.\n",
           plain="First, next, then, again, now, later, finally, done.\n")


def exact(tok):
    def encode(s):
        return tok.encode(s,add_special_tokens=False)
    marker="<|vision_end|>"
    common=encode(QUESTION+"Question:")
    tokens={}
    for k,text in WORDS.items():
        tokens[k]=encode(text)
        assert tok.decode(tokens[k],clean_up_tokenization_spaces=False)==text
        assert encode(marker+text+QUESTION+"Question:")==[151653]+tokens[k]+common
        print(k,len(tokens[k]),tokens[k],flush=True)
    assert all(len(v)==16 for v in tokens.values())
    return tokens


def pairset(panel_run):
    rows=panel(panel_run,"pilot")
    assert len(rows)==24 and sum(len(t["questions"]) for t in rows)==119
    for j in range(0,len(rows),2):
        a,b=rows[j:j+2]
        assert a["id"]!=b["id"] and a["source"]==b["source"] and a["status"]==b["status"]
        assert len({r[k] for r in (a,b) for k in ("sha256","reference_sha256")})==4
    return rows


if __name__=="__main__":
    verify_assets()
    tok=AutoProcessor.from_pretrained(WEIGHTS,local_files_only=True,use_fast=False).tokenizer
    tokens=exact(tok)
    rows=pairset(parents()[0])
    save("summary.json",dict(inputs=parents(),tokens=tokens,words=WORDS,items=len(rows),
                     groups=len(rows)//2,questions=sum(len(r["questions"]) for r in rows)))
