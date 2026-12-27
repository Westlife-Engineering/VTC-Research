"""PS02. Mark option lines on each model's actual tokenization without reference to targets."""
import json
import re
import sys

from common import OUT,save,sha


def signature(ids):
    return sha(json.dumps(ids,separators=(",",":")).encode())


def roles(tok,ids,view):
    def decode(seq):
        return tok.decode(seq,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    def flat(s):
        return re.sub(r"\s","",s)
    pieces = [decode([t]) for t in ids]
    assert all(a.count("\n")<=1 for a in pieces)
    rows = [(j,jj) for j,jj in enumerate(pieces) if "\n" in jj]
    labels,ends,bare,lex,words = [],[],[],[],[]
    last = -1
    for j,token in rows:
        start = last+1
        last = j
        if len(labels)==4:
            break
        letter = "ABCD"[len(labels)]
        want = letter+". "+view["options"][len(labels)]
        if flat(decode(ids[start:j+1]))!=flat(want):
            continue
        while not flat(pieces[start]):
            start += 1
        assert flat(pieces[start]).startswith(letter)
        found = [u for u in range(start+1,j+1) if any(c.isalnum() for c in pieces[u])]
        assert j>start+1 and found
        labels.append(start)
        ends.append(j)
        bare.append(pieces[j]=="\n")
        lex.append(found[-1])
        words.append(found)
    assert len(labels)==4,(labels,ends,view["options"],decode(ids),pieces)
    assert all(x<y for x,y in zip(labels,ends,strict=True)) and ends[-1]<len(ids)-1
    pieces = [flat(s).casefold() for s in pieces]
    count = lambda i:sum(any(pieces[j]==pieces[i] for j in seq) for seq in words)
    rare = [min(seq,key=lambda i:(count(i),-i)) for seq in words]
    return dict(n=len(ids),digest=signature(ids),labels=labels,ends=ends,bare=bare,lex=lex,
                rare=rare,first=[seq[0] for seq in words],share=[count(i) for i in lex],
                occurrence=[count(i) for i in rare])


KEYS = ("full","mean","none","F4","Fq","options","options_only","no_options","before",
        "label","newline","prev","lex","template","begin4","post4","mean_options")
RETEST = ("full","mean","none","options_only","no_options","newline","lex","first","rare","mean_lex")


def pick(c,k):
    if k in ("first","rare","mean_lex"):
        return c["lex" if k=="mean_lex" else k]
    n = c["n"]
    a,b = c["labels"][0],c["ends"][-1]+1
    out = dict(full=range(n),mean=range(n),none=[],Fq=range(n-n//4,n),F4=range(n-4,n),
        options=range(a,n),options_only=range(a,b),no_options=list(range(a))+list(range(b,n)),
        before=range(a),label=c["labels"],newline=c["ends"],prev=[j-1 for j in c["ends"]],
        lex=c["lex"],template=range(b,n),begin4=range(a,a+4),post4=range(b-4,b),mean_options=range(a,n))[k]
    assert all(0<=j<n for j in out) and list(out)==sorted(set(out))
    return list(out)


def main():
    ll = sys.argv[1]=="LLaVA7"
    if ll:
        from llavadepth.replay import ABC,ENV,PROMPT
        from otherfamily.assets import FAMILY,location,options
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(location(FAMILY),use_fast=False,local_files_only=True)
        def suffix(v):
            ids = options(tok,dict(prompt=PROMPT+v["prompt"],answers=list(ABC)))["ids"]
            return ids[ids.index(-200)+1:]
    else:
        from transformers import AutoProcessor
        from contrast.assets import directory
        from multitask.vqa import turns,IMAGE_TOKEN
        pr = AutoProcessor.from_pretrained(directory("7B"),local_files_only=True,use_fast=False)
        tok = pr.tokenizer
        def suffix(v):
            text = pr.apply_chat_template(turns(None,v["prompt"]),tokenize=False,add_generation_prompt=True,add_vision_id=False)
            ids = tok.encode(text,add_special_tokens=False)
            return ids[ids.index(IMAGE_TOKEN)+1:]
    from identical.freeze import restore
    from common import parent_file,read_jsonl
    from scorecard import parents,read
    ids = parents()
    rest = len(sys.argv)==3 and sys.argv[2]=="rest"
    keys = RETEST if rest else KEYS
    jobs = restore(ids[0],"rest" if rest else "pilot")
    prev = read_jsonl(parent_file(ids[1],"depth.jsonl" if rest else "join.jsonl"))
    assert read(ids[1])["model"]==sys.argv[1]
    path = OUT/"slots.jsonl"
    with path.open("x") as f:
        for (d,_),r in zip(jobs,prev,strict=True):
            assert d["uid"]==r["uid"]
            records = [roles(tok,suffix(v),v) for v in d["views"]]
            for c in records:
                assert c["n"]==(records[0]["n"] if rest else r["n"])
                for k in keys:
                    assert len(pick(c,k))==len(pick(records[0],k))
            print(json.dumps(dict(uid=r["uid"],records=records),separators=(",",":")),file=f)
    save("summary.json",dict(inputs=ids,n=len(jobs),model=sys.argv[1],digest=sha(path.read_bytes()),keys=keys))


if __name__=="__main__":
    main()
