"""Rank agreement for disjoint window proposals only. No detector threshold."""
import json
import numpy as np
from scipy.stats import rankdata
from common import OUT,save,parent_file
from frontend.score import grid_gt
from reference.regions import windows,rows
from vision.analyze import load_grid


def combine(x,y):
    a=rankdata(-x,axis=1,method='average')
    b=rankdata(-y,axis=1,method='average')
    return (a*b)**(-.5)


def evaluate(run,provider):
    p,side,split,recs,names,m=load_grid(run)
    assert side==672 and len(split['fit'])==16
    meta=json.loads(parent_file(provider,p+'-ids.json').read_text())
    assert meta['ids'][:len(recs)]==[v['id'] for v in recs]
    fields=np.load(parent_file(provider,p+'-maps.npy'),allow_pickle=False)
    f=fields[16:len(recs),meta['methods'].index('localmix')]
    v=m[16:,names.index('b24p.near')]
    b=m[16:,names.index('b16p.near')]
    assert v.shape==f.shape==b.shape==(len(split['dev']),576)
    rng=np.random.default_rng(42)
    order=rng.permutation(len(f))
    donor=np.empty_like(order)
    donor[order]=np.roll(order,1)
    assert (donor!=np.arange(len(f))).all()
    arms=dict(v=v,b=b,vb=combine(v,b),vf=combine(v,f),shuffled=combine(v,f[donor]))
    pairs={k:np.array([[rows(w) for w in windows(z)] for z in response]) for k,response in arms.items()}
    assert all(len(set(s.flatten()))==48 for ix in pairs.values() for s in ix)
    save(p+'-windows.json',dict(dev=[r['id'] for r in split['dev']],donors=donor.tolist(),
                                 windows={k:a.tolist() for k,a in pairs.items()}))
    tiny=np.array([r['tiny'] for r in split['dev']])
    gt=np.stack([grid_gt(r) for r in split['dev'] if r['tiny']])
    counts={k:np.take_along_axis(gt,ix[tiny].reshape(len(gt),-1),axis=1).sum(1) for k,ix in pairs.items()}
    save(p+'-pixels.json',dict(total=gt.sum(1).tolist(),hits={k:a.tolist() for k,a in counts.items()}))
    table={}
    for k,h in counts.items():
        table[k]=dict(tiny=len(gt),touch=int((h>0).sum()),half=int((2*h>=gt.sum(1)).sum()),
                      up=int(((h>0)&(counts['vb']==0)).sum()),
                      down=int(((h==0)&(counts['vb']>0)).sum()))
    print(p,table)
    return p,table


if __name__=='__main__':
    parents=json.loads((OUT/'config.json').read_text())['parent_run_ids']
    table=dict(evaluate(r,parents[0]) for r in parents[1:])
    save('summary.json',table)
    for k in ('v','b','vb','vf','shuffled'):
        print('total',k,{field:sum(v[k][field] for v in table.values()) for field in table[next(iter(table))][k]})
