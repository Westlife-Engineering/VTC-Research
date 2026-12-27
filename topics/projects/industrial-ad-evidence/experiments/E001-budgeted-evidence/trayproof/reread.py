"""OT02. Reread all edited tables with the same prompt and fixed six-board batches."""
import json
import time
import torch
from common import OUT,expired,save,sha
from fruitqa.read import setup
from scorecard import parents,read
from trayproof.read import batch,prepare,pack
from trayproof.repair import schedules
from trayproof.score import validate
from trayproof.design import PROMPT,CAP

@torch.inference_mode()
def main():
    ids = parents()
    panel = read(ids[0],'panel.json')
    rows = panel['rows']
    before,tokens = validate(ids[2],ids[0],rows)
    assert read(ids[2])['inputs']==ids[:2]
    e,rd = setup('7B',ids,('PASS','FAIL'))
    assert rd.ids==tokens
    start = time.monotonic()
    checks = []
    seen = set()
    with (OUT/'edited.jsonl').open('x') as f:
        for j in range(0,len(rows),6):
            group = rows[j:j+6]
            cache = {}
            for a,edit,i,vals in schedules(group,panel['donor']):
                expired()
                key = tuple(map(tuple,vals))
                if key not in cache or edit=='repeat':
                    items = [pack(e,prepare(e,z)) for z in vals]
                    cache[key],q = batch(e,rd,items,edit=='repeat' and j==0)
                    if q:
                        checks.append(dict(arm=a,**q))
                seen.add((j,key))
                for r,o in zip(group,cache[key],strict=True):
                    ticket = r['query']['ticket']
                    if edit=='repeat':
                        b = before[ticket,a]
                        assert o['meta']==b['meta'] and o['answer']['tokens']==b['answer']['tokens']
                        assert o['answer']['scores']==b['answer']['scores']
                    item = dict(ticket=ticket,arm=a,edit=edit,slot=i,**o)
                    print(json.dumps(item,allow_nan=False),file=f)
                f.flush()
            print(j+len(group),rd.calls,len(seen),round(time.monotonic()-start,2),flush=True)
    save('summary.json',dict(inputs=ids,prompt=PROMPT,cap=CAP,tokens=rd.ids,calls=rd.calls,
        unique_batches=len(seen),checks=checks,peak=[torch.cuda.max_memory_allocated(i) for i in range(2)],
        edited=sha((OUT/'edited.jsonl').read_bytes())))

if __name__=='__main__':
    main()
