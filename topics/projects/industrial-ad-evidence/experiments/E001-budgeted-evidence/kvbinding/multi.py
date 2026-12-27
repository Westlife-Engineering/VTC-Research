"""Transfer the unchanged 16 arms to MF pilot, using the audited NR02 templates."""
import json,time
from PIL import Image
import torch

from common import OUT,expired,save,parent_file,read_jsonl
from contrast.language import Sharded
from engine import tensor_hash
from kvbinding.read import evaluate
from kvbinding.core import MODES,SOURCES
from multitask.panel import panel,rgb
from multitask.precision import recover
from multitask.vqa import template,Answer
from scorecard import parents,read


@torch.inference_mode()
def main(evaluator=evaluate,sources=SOURCES,modes=MODES):
    ids=parents()
    cohort,weights,raw,nr=ids[:4]
    h,g=read(raw),read(nr)
    assert g["panel"]==h["panel"]==cohort and h["model"]==g["model"]=="7B"
    assert h["part"]==g["part"]=="pilot" and g["raw"]==raw and h["cap"]==g["cap"]==8
    rows=panel(cohort,"pilot",h["sources"])
    ref,prior=(read_jsonl(parent_file(x,"answers.jsonl")) for x in (raw,nr))
    e=Sharded(read(weights)["source"])
    rd=Answer(e)
    assert h["tokens"]==g["tokens"]==rd.ids
    start=time.monotonic()
    with (OUT/"answers.jsonl").open("x") as f:
        for i,(r,d,a) in enumerate(zip(rows,ref,prior,strict=True)):
            expired()
            im=rgb(r).resize((392,392),Image.Resampling.BICUBIC)
            p=e.prepare(im,392,taps=(16,))
            assert recover(e,p)==a["repair"]
            assert r["id"]==d["id"]==a["id"] and r["sha256"]==d["image"]
            assert tensor_hash(p["visual"])==d["visual"]
            ts=[template(e,p,im,q["prompt"],not i) for q in r["questions"]]
            assert [t["template"] for t in ts]==d["template"]
            assert [q["id"] for q in r["questions"]]==d["questions"]==a["questions"]
            obs=evaluator(e,rd,p,ts,a,h["cap"])
            print(json.dumps(dict(id=d["id"],questions=d["questions"],**obs),
                             allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,len(rows),round(time.monotonic()-start,1),[v["max_error"] for v in obs["checks"].values()])
    save("summary.json",dict(inputs=ids,panel=cohort,part="pilot",model="7B",n=len(rows),sources=sources,
                             modes=modes,cap=h["cap"],tokens=rd.ids,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
