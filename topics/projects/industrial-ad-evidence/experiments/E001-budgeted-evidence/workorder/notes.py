"""MG01. A single factual note per unseen work order. No decision label in the observation prompt."""
import csv,re,time
import numpy as np
import torch
from PIL import Image
from common import expired,parent_file,read_jsonl,save,sha
from contrast.score import P
from engine import Engine
from F01.lock import load
from roles.data import load_rgb
from scorecard import parents,read
from semanticpair.cards import crop
from shiftphase.design import sources

PROMPT='Describe only the visible surface mark in at most twelve English words. State its appearance, without advice or conclusions.'
FORBID=re.compile(r'accept|approv|reject|inspect|pass|fail|releas|repair|rework|discard|check|quality|decision|review|safe|allow|ship|should|recommend|require|return|scrap|urgent|must|suitable|unacceptable|need|comply|satisf|send|toleran|specif',re.I)

def fetch():
    par=parents()
    data=sources(par[2])
    with parent_file(par[6],'cases.csv').open() as f:
        labels={r['id']:r for r in csv.DictReader(f)}
    assert len(labels)==275
    side=read(par[3])['methods'].index('b20')
    out=[]
    for i,p in enumerate(P):
        rows=data[p][0][16:]
        bins=[sorted([r['id'] for r in rows if labels.get(r['id'],{}).get('code')==k],
                     key=lambda u:sha(('MG01/42/'+u).encode())) for k in ('AK','HS')]
        if not min(map(len,bins)): continue
        assert min(map(len,bins))>=4
        first=load(par[4+i%2],p+'.npz')
        lock=load(par[3],p+'.npz')
        obs={a['id']:a for a in read_jsonl(parent_file(par[i%2],'observations.jsonl'))}
        np.testing.assert_array_equal(first['ids'],[r['id'] for r in rows])
        np.testing.assert_array_equal(first['ids'],lock['ids'][16:16+len(rows)])
        for a,b in zip(*[v[:4] for v in bins]):
            for uid,other in ((a,b),(b,a)):
                j=list(first['ids']).index(uid)
                k=lock['choice'][16+j,side]
                assert k==int(labels[uid]['b20'])
                w=obs[uid]['win'][k]
                np.testing.assert_array_equal(first['win'][j,k],w)
                im=crop(load_rgb(rows[j]),w).resize((224,224),Image.Resampling.BICUBIC)
                assert sha(im.tobytes())==obs[uid]['obs'][k]['sha']
                out.append((uid,p,other,im,first['sel'][j,k,0]))
    assert len(out)==24 and len({u[0] for u in out})==24
    return sorted(out,key=lambda v:sha(('MG01/order/'+v[0]).encode()))

@torch.inference_mode()
def main():
    obs=fetch()
    e=Engine()
    out=[]; start=time.monotonic()
    for uid,p,other,im,sel in obs:
        expired()
        v=e.inputs(im,224,prompt=PROMPT)
        t=e.model.generate(input_ids=v['ids'],attention_mask=v['mask'],pixel_values=v['pixels'],
                 image_grid_thw=v['grid'],do_sample=False,max_new_tokens=32,use_cache=True)
        pre=v['ids'].shape[1]
        assert torch.equal(t[:,:pre],v['ids'])
        ids=t[0,pre:].tolist()
        text=e.tokenizer.decode(ids,skip_special_tokens=True).strip()
        words=text.split()
        field=text if len(words)<=12 else ' '.join(words[:12])
        blocked=not bool(field) or bool(FORBID.search(text))
        out.append(dict(id=uid,product=p,other=other,pre=pre,tokens=ids,raw=text,words=len(words),
                        blocked=blocked,note=field if not blocked else '',pixels=sha(im.tobytes()),hot=sel.tolist()))
    save('notes.json',out)
    save('summary.json',dict(inputs=parents(),n=len(out),blocked=sum(r['blocked'] for r in out),
          over=sum(r['words']>12 for r in out),generated=sum(len(r['tokens']) for r in out),
          prefills=sum(r['pre'] for r in out),prompt=PROMPT,seconds=time.monotonic()-start))

if __name__=='__main__':
    main()
