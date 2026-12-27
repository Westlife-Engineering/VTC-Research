"""NR02. Transfer identical prefix-compression interventions to original MMAD questions."""
import sys,time,json
import torch
from PIL import Image

from common import OUT,expired,save,parent_file,read_jsonl
from contrast.language import Sharded
from engine import Engine,tensor_hash
from kvreduce.read import run,METHODS
from kvreduce.core import discrepancy
from multitask.panel import panel,rgb
from multitask.precision import recover
from multitask.vqa import template,Answer
from scorecard import parents,read


@torch.inference_mode()
def main():
    model,part = sys.argv[1:]
    ids = parents()
    assert model in ("3B","7B")
    raw = ids[2 if model=="7B" else 1]
    h = read(raw)
    assert h["panel"]==ids[0] and h["model"]==model and h["part"]==part
    rows = panel(ids[0],part,h["sources"])
    ref = read_jsonl(parent_file(raw,"answers.jsonl"))
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    assert h["tokens"]==rd.ids
    start = time.monotonic()
    with (OUT/"answers.jsonl").open("x") as f:
        for i,(r,d) in enumerate(zip(rows,ref,strict=True)):
            expired()
            im = rgb(r).resize((392,392),Image.Resampling.BICUBIC)
            p = e.prepare(im,392,taps=(16,))
            repair = recover(e,p)
            assert r["id"]==d["id"] and r["sha256"]==d["image"]
            assert tensor_hash(p["visual"])==d["visual"]
            ts = [template(e,p,im,q["prompt"],not i) for q in r["questions"]]
            assert [t["template"] for t in ts]==d["template"]
            assert [q["id"] for q in r["questions"]]==d["questions"]
            y = run(e,rd,p,ts,h["cap"],not i)
            for k in ("full","mean"):
                z = discrepancy(y["answers"][k],d["arms"][k]["answers"])
                assert z["max_error"]<.5,z
                y["checks"]["parent."+k] = z
            print(json.dumps(dict(id=d["id"],questions=d["questions"],repair=repair,**y),
                             allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,len(rows),round(time.monotonic()-start,2))
    save("summary.json",dict(inputs=ids,panel=ids[0],part=part,raw=raw,src=h["sources"],model=model,
                             tokens=rd.ids,n=len(rows),methods=METHODS,cap=h["cap"],
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
