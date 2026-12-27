"""NM02. Reverse the requested view, and duplicate a view to test the response to asymmetry alone."""
import json,sys,time

import torch

from common import OUT,expired,save,parent_file,read_jsonl
from contrast.language import Sharded
from engine import Engine,tensor_hash
from multitask.vqa import Answer
from pairingqa.run_pair import check,compress,decode,render
from scorecard import parents,read
from viewchoice.read import METHODS,ORDERS,image,panel,turns

QUESTIONS = ("defect","clean")
PAIRS = dict(real=(0,1),first=(0,0),other=(1,1))
ARMS = ("mean","copy0","copy1")


def ask(images,q,reverse):
    assert q in QUESTIONS
    t = turns(images,"",reverse)
    last = t[0]["content"][-1]
    assert last["text"].count("Which view shows it?")==1
    if q=="clean":
        last["text"] = last["text"].replace("Which view shows it?","Which view does not show it?")
    return t


def measure(e,rd,items,old,verify):
    cells,stats = zip(*(image(e,r) for r in items),strict=True)
    assert list(stats)==old["info"]
    records,audits = {},[]
    for setting,k in PAIRS.items():
        # A duplicated image must allow independent interventions on either copy.
        data = [dict(cells[i]) for i in k]
        assert data[0] is not data[1]
        scenes = [data[::-1 if i else 1] for i,j in ORDERS]
        record = {}
        for task in QUESTIONS:
            ts = [render(e,p,task,bool(swap),make_turns=ask) for p,(order,swap) in zip(scenes,ORDERS,strict=True)]
            signature = [t["text_hash"] for t in ts]
            assert (signature==old["templates"])==(task=="defect")
            assert all(torch.equal(ts[i]["ids"],ts[i+2]["ids"]) for i in range(2))
            answers = {}
            for arm in ARMS:
                for p,v in zip(data,METHODS[arm],strict=True):
                    p["use"] = p["choices"][v]
                batch = [compress(t,sc,"use") for t,sc in zip(ts,scenes,strict=True)]
                n = 98 if arm=="mean" else 147
                assert all(b["text"]==t["text"]+n for b,t in zip(batch,ts,strict=True))
                if setting!="real" and arm=="mean":
                    assert all(torch.equal(batch[i]["bare"],batch[i+2]["bare"]) for i in range(2))
                if setting!="real" and arm=="copy0":
                    control = [(tensor_hash(b["bare"]),tensor_hash(b["pos"])) for b in batch]
                if setting!="real" and arm=="copy1":
                    actual = [(tensor_hash(b["bare"]),tensor_hash(b["pos"])) for b in batch]
                    assert actual==control[2:]+control[:2]
                y = decode(rd,batch)
                if task=="defect":
                    assert [tensor_hash(b["pos"]) for b in batch]==old["arms"][arm]["positions"]
                    if setting=="real":
                        assert y==old["arms"][arm]["answers"]
                if verify:
                    j = 1 if task=="clean" else 2
                    audit = check(e,rd,ts[j],batch[j],y[j],False)
                    assert audit["err"]<.2
                    audits.append(dict(side=setting,task=task,arm=arm,index=j,**audit))
                answers[arm] = y
            record[task] = dict(arms=answers,templates=signature)
        records[setting] = record
    return dict(conditions=records,audits=audits)


@torch.inference_mode()
def main():
    model,part = sys.argv[1:]
    assert model in ("3B","7B")
    ids = parents()
    records = panel(ids[0],part)
    old = read(ids[1])
    assert old["model"]==model and old["panel"]==ids[0] and old["part"]==part
    answers = read_jsonl(parent_file(ids[1],"choices.jsonl"))
    e = Engine() if model=="3B" else Sharded(read(ids[2])["source"])
    rd = Answer(e)
    assert rd.ids==old["tokens"]
    begin = time.monotonic()
    with (OUT/"reverse.jsonl").open("x") as f:
        for i,(d,pair) in enumerate(zip(records,answers,strict=True)):
            expired()
            assert d["uid"]==pair["uid"]
            cases = [measure(e,rd,items,ref,not i and not j) for j,(items,ref) in
                     enumerate(zip(d["views"],pair["cases"],strict=True))]
            print(json.dumps(dict(uid=d["uid"],cases=cases),allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,len(records),rd.calls,round(time.monotonic()-begin,1))
    save("summary.json",dict(inputs=ids,panel=ids[0],part=part,model=model,methods=ARMS,
                             repeats=PAIRS,n=len(records),calls=rd.calls,cap=8,orders=ORDERS,tokens=rd.ids,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
