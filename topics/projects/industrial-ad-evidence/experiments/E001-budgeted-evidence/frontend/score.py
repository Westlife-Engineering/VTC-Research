"""Score frozen maps and two-window proposals in exact query order."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from io import BytesIO
from common import OUT,save,paired,parent_file,read_jsonl,sha,metrics
from frontend.probe import population
from reference.regions import windows,rows


def grid_gt(rec):
    if not rec['label']:
        return None
    raw=Path(rec['mask_path']).read_bytes()
    assert sha(raw)==rec['mask_sha256']
    with Image.open(BytesIO(raw)) as im:
        y,x=np.nonzero(np.asarray(im))
    assert len(x)==rec['mask_pixels']>0
    return np.bincount((2*y+1)*24//2048*24+(2*x+1)*24//2048,minlength=576)


def score_maps(p,query,maps):
    n=16
    dev=query[n:]
    label=np.array([r['label'] for r in dev])
    tiny=np.array([r['tiny'] for r in dev])
    gt=[grid_gt(r) for r in dev]
    result={}
    base=None
    for name in sorted(maps,key=lambda k:(k!='vision',k)):
        fields=maps[name]
        assert fields.shape==(len(query),576)
        s=np.partition(fields,-2,axis=1)[:,-2:].mean(1)
        perf,b=metrics(s[n:],label,tiny,s[:n],base)
        if name=='vision':
            base=b
        target=[]
        for i,(r,m) in enumerate(zip(dev,gt,strict=True)):
            if not r['tiny']:
                continue
            a,c=windows(fields[n+i])
            target.append([int(m[rows(w)].sum()) for w in (a,c)])
        counts=np.array(target)
        perf.update(hit1=int((counts[:,0]>0).sum()),hit2=int((counts.sum(1)>0).sum()))
        print(p,name,round(perf['auc'],3),'TP',perf['tp'],'fp',perf['fp'],'tiny',perf['micro'],
              'up/down',perf.get('micro_up'),perf.get('micro_down'),'loc',perf['hit1'],perf['hit2'])
        result[name]=perf
    return result


def load(vision='b16p.near'):
    parents=json.loads((OUT/'config.json').read_text())['parent_run_ids']
    loaded=defaultdict(dict)
    for run in parents:
        arg=json.loads(parent_file(run,'summary.json').read_text())['config']
        prod=arg['product']
        _,q=population(prod)
        paired(read_jsonl(parent_file(run,'predictions.jsonl')),q)
        channels=json.loads(parent_file(run,'channels.json').read_text())
        fields=np.load(parent_file(run,'distances.npy'),allow_pickle=False)
        if 'b16p.near' in channels:
            assert arg['side']==672
            loaded[prod]['vision']=fields[:,channels.index(vision)]
        else:
            for i,k in enumerate(channels):
                key=f"{arg['side']}.{k}"
                assert key not in loaded[prod]
                loaded[prod][key]=fields[:,i]
    return loaded


if __name__=='__main__':
    save('summary.json',{p:score_maps(p,population(p)[1],m) for p,m in load().items()})
