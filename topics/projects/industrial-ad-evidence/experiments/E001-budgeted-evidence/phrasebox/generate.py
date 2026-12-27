"""PK00. Describe the appearance first and then ground it with a single box."""
import json
import torch
from attentionqa.mass import representation
from batchcode.recheck import make
from common import OUT,expired,save,sha
from engine import tensor_hash
from fruitqa.read import setup
from multitask.read import prepare
from scorecard import parents
from unprompted.lock import jobs

PROMPT = ('This 392 by 392 pixel image shows a defective product. Select one visible defect. '
          'First describe its visible appearance in a short English phrase (3 to 8 words, no location). '
          'Then draw a tight bounding box around the same defect. Return a JSON array containing '
          'exactly one object, with label first, in this format: '
          '[{"label": "appearance phrase", "bbox_2d": [x1, y1, x2, y2]}]. '
          'Use integer pixel boundaries from 0 to 392. The origin is at the top left, x increases '
          'to the right and y increases downwards. Give the top left corner first and the bottom right '
          'corner second, with x1 < x2 and y1 < y2. A single JSON code block is allowed. '
          'Do not add any other text.')
CAP = 80
ARMS = ("full","mean")


@torch.inference_mode()
def main():
    ids = parents()
    rows = jobs(ids[0])
    assert len(rows)==len({x["sha256"] for x in rows})==24
    e,rd = setup("7B",ids,("A","B"))
    native = []
    path = OUT/"phrases.jsonl"
    with path.open("x") as f:
        for j,r in enumerate(rows):
            expired()
            im,p,_,_ = prepare(e,r)
            t = make(e,p,PROMPT,True,im)
            out = dict(ticket=r["ticket"],image=r["sha256"],template=t["template"],repair=p["repair"],arms={})
            for a in ARMS:
                v,ix = representation(p["visual"],a)
                name = "recovered" if a=="full" and p["repair"] else a
                ans, = rd.run(p,[t],v,ix,name,(0,) if not j else (),CAP)
                out["arms"][a] = dict(content=tensor_hash(v),rows=len(ix),**ans)
                if name=="full" and not native:
                    seq = e.model.generate(input_ids=t["ids"],attention_mask=t["mask"],pixel_values=p["pixels"],
                        image_grid_thw=p["grid"],max_new_tokens=CAP,repetition_penalty=1.,do_sample=False,use_cache=True)
                    tokens = seq[0,t["ids"].shape[1]:].tolist()
                    native.append(dict(ticket=r["ticket"],tokens=tokens,identical=tokens==ans["tokens"]))
            print(json.dumps(out,allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(j+1,rd.calls)
    assert rd.calls==48 and native
    save("summary.json",dict(inputs=ids,n=len(rows),prompt=PROMPT,cap=CAP,arms=ARMS,checks=rd.checks,
        calls=rd.calls,native=native,digest=sha(path.read_bytes()),peak=[torch.cuda.max_memory_allocated(i)
        for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
