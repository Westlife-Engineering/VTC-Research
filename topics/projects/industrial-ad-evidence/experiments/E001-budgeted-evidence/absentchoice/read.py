"""PW01. Independently read each image on all eight prompts, plus one shared text-only read."""
import json
import time

import torch
from PIL import Image

from absentchoice.panel import jobs
from attentionqa.mass import group_indices
from common import OUT, expired, save
from contrast.language import Sharded
from engine import tensor_hash
from multitask.panel import rgb
from multitask.precision import recover
from multitask.prior import bare
from multitask.vqa import Answer, template
from scorecard import parents, read


@torch.inference_mode()
def main():
    ids = parents()
    panel = jobs(ids[0])
    e = Sharded(read(ids[1])['source'])
    rd = Answer(e)
    idx = torch.arange(196,device=e.device)
    tiles = group_indices(e.device)
    started = time.monotonic()
    with (OUT/'answers.jsonl').open('x') as f:
        for i,(d,rs) in enumerate(panel):
            expired()
            out = dict(uid=d['uid'],cases=[])
            for j,r in enumerate(rs):
                im = rgb(r).resize((392,392),Image.Resampling.BICUBIC)
                p = e.prepare(im,392,taps=(16,))
                fixed = recover(e,p)
                v = p['visual']
                assert torch.isfinite(v).all() and len(v)==196
                ts = [template(e,p,im,q['prompt'],i==0) for q in d['views']]
                key = [(t['template'],tensor_hash(t['ids']),tensor_hash(t['pos'])) for t in ts]
                if not j:
                    out['key'] = key
                    raw = [bare(e,q['prompt']) for q in d['views']]
                    out['bare'] = [t['template'] for t in raw]
                    out['text'] = rd.run(p,raw,v[:0],idx[:0],'text')
                assert key == out['key']
                m = v[tiles].float().mean(1).half()
                check = (4,) if not i and not fixed else ()
                out['cases'].append(dict(digest=r['sha256'],repair=fixed,visual=tensor_hash(v),
                                         pooled=tensor_hash(m),full=rd.run(p,ts,v,idx,'full',check),
                                         mean=rd.run(p,ts,m,tiles[:,0],'mean',check)))
            assert out['cases'][0]['visual']!=out['cases'][1]['visual']
            print(json.dumps(out,separators=(',',':'),allow_nan=False),file=f,flush=True)
            if i%10==0:
                print(i+1,len(panel),rd.calls,round(time.monotonic()-started,2))
    assert rd.calls == 5*len(panel) and rd.checks
    save('summary.json',dict(inputs=ids,n=len(panel),side=392,cap=8,checks=rd.checks,tokens=rd.ids,
                             calls=rd.calls,device_map=e.mapping,selected=tiles[:,0].tolist(),
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__ == '__main__':
    main()
