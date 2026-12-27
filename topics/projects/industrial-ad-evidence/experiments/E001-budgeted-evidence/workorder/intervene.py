"""MG02. Pure language. Evaluate both possible type fields on the *same* frozen record."""
import time
import numpy as np
import torch
from common import OUT,expired,save
from engine import Engine
from scorecard import parents,read
from workorder.gold import order,text_read,WORDS
from workorder.notes import FORBID

def rule(work,swap,note,description):
    s=order(work,swap,note)
    if description:
        s=s.replace('there is a pit,','there is a small round depression,').replace(
                  'there is a scratch,','there is a thin linear groove,')
    return s

@torch.inference_mode()
def main():
    par=parents()
    allnotes=read(par[8],'notes.json')
    baseline=read(par[9],'answers.json')
    assert len(allnotes)==len(baseline)==24
    e=Engine()
    start=time.monotonic()
    def panel(note):
        assert note and not FORBID.search(note)
        z=[text_read(e,rule(w,r,note,d)) for d in (0,1) for w in (0,1) for r in (0,1)]
        return np.array(z).reshape(2,2,2,4)
    fields=['Mark category: '+k+'.' for k in WORDS]
    control=np.stack([panel(v) for v in fields])
    data=[]; old=[]
    for i,(a,b) in enumerate(zip(allnotes,baseline)):
        expired()
        assert a['id']==b['id'] and a['note']
        base=panel(a['note'])
        np.testing.assert_array_equal(base[0],np.array(b['answer'])[:,2].reshape(2,2,4))
        old.append(base)
        values=[]
        for f in fields:
            values.append([panel(f+'\n'+a['note']),panel(a['note']+'\n'+f)])
        data.append(values)
        print(i+1,round(time.monotonic()-start,2),flush=True)
    np.savez(OUT/'orders.npz',ids=[r['id'] for r in allnotes],control=control,
             base=np.stack(old),field=np.stack(data))
    save('summary.json',dict(inputs=par,n=len(data),fields=fields,axes='item,field,placement,definition,rule,clause_order,readout',
         exact=True,seconds=time.monotonic()-start))

if __name__=='__main__':
    main()
