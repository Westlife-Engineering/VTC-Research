"""ON01. Run independent slot and label-count queries on fixed, non-overlapping bottle quartets."""
import sys,json,time
import torch
from common import expired,save,OUT,sha
from fruitqa.read import setup
from scorecard import parents,read
from temporalqa.freeze import restore,image
from temporalqa.design import ARMS,WORDS,CAP,questions
from temporalqa.reader import read_one

@torch.inference_mode()
def main():
    ids=parents()
    part,=sys.argv[1:]
    assert part in ('pilot','rest')
    blocks=[0] if part=='pilot' else [1,2]
    if part=='rest':assert read(ids[2])['part']=='pilot'
    assert read(ids[0])['questions']==[questions(k) for k in (0,1,2,3,None)]
    q=[r for r in restore(ids[0],'queries') if r['block'] in blocks]
    assert len(q)==8*len(blocks)
    e,rd=setup('7B',ids,WORDS)
    cache={};singles={};checks=[];tic=time.monotonic()
    path=OUT/'orders.jsonl'
    with path.open('x') as f:
        for j,r in enumerate(q):
            expired()
            for z in r['frames']:
                a=z['ticket']
                if a not in cache:
                    cache[a]=image(z)
                    singles[a]=read_one(e,rd,[cache[a]],'single',not singles,checks)['single']
            frames=[cache[z['ticket']] for z in r['frames']]
            out={}
            for mode in ('paired','split','images','blur'):
                expired()
                out.update(read_one(e,rd,frames,mode,j==0,checks))
            assert set(out)==set(ARMS)
            assert out['space']['visual']==out['tied']['visual']
            assert all([s['nonvisual'] for s in out[k]['sig']]==[s['nonvisual'] for s in out['paired']['sig']]
                       for k in ('split','space','tied','blur'))
            print(json.dumps(dict(key=r['key'],arms=out),allow_nan=False,separators=(',',':')),file=f,flush=True)
            print(j+1,len(q),rd.calls,round(time.monotonic()-tic,2),flush=True)
    save('single.json',singles)
    save('summary.json',dict(inputs=ids,part=part,orders=sha(path.read_bytes()),model='7B',n=len(q),
         tokens=rd.ids,words=WORDS,cap=CAP,checks=checks,calls=rd.calls,
         peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))
if __name__=='__main__':main()
