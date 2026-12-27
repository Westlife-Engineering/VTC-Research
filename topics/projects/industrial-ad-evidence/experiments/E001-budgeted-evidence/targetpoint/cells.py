"""NV00. Verify image-level cell semantics independently from the 47 original traces."""
from collections import Counter
from pathlib import Path
import runpy
import numpy as np
from common import parent_file,read_jsonl,save,sha,expired
from locofields.data import fields,queries,load_rgb,SAFE
from locofields.freeze import dump
from targetpoint.inventory import masks,box
from scorecard import parents,read,table

# NV00 assistant inspection of both unordered masks and unaltered full-frame thumbnails,
# recorded in the order of the contact sheet; 1-based row-major. No claims of blinding.
MANUAL=((9,8),(5,14),(3,10),(7,13),(15,4),(8,7),(10,6),(6,1),(14,11),(1,13),(3,4))
LOCK='bc34fe601bc31e1bf33e51bae204b40cca9884ae7e39ea82f6ac6c8213586893'
def cell(x,y):
    if not 0<=x<1 or not 0<=y<1:return None
    return 5*int(y*3)+int(x*5)+1

def check(m):
    h,w=m.shape
    x,y,X,Y=box(m)
    a=cell((x+X)/(2*w),(y+Y)/(2*h))
    v,u=np.nonzero(m)
    b=cell((u.mean()+.5)/w,(v.mean()+.5)/h)
    ids=(v*3//h)*5+u*5//w+1
    z=np.bincount(ids)
    k=int(z.argmax())
    assert a==b==k
    return k,float(z[k]/z.sum()),bool(m[int((y+Y)/2),int((x+X)/2)])

def proxy(im):
    r,g,b=np.asarray(im,dtype=np.int16).transpose(2,0,1)
    yellow=(r>160)&(g>90)&(b<120)&(r-b>70)
    y,x=np.nonzero(yellow)
    ns=np.bincount(y*3//im.height*5+x*5//im.width,minlength=15)
    order=np.argsort(ns,kind='stable')
    return int(order[-1]+1),int(order[0]+1),ns.tolist()

def load_panel(run):
    h=read(run)
    p=parent_file(run,'queries.jsonl')
    assert sha(p.read_bytes())==h['queries']
    rows=read_jsonl(p)
    assert len(rows)==len({r['ticket'] for r in rows})==11 and all(set(r)==set(SAFE) for r in rows)
    assert all(r['category']=='pushpins' for r in rows)
    return rows

def main():
    ids=parents()
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_targetpoint.py'))
    suite=[k for k in tests if k.startswith('test_')]
    for k in suite:tests[k]()
    p=parent_file(ids[2],'inventory.jsonl')
    assert sha(p.read_bytes())==read(ids[2])['digest']==LOCK
    src=[r for r in read_jsonl(p) if r['category']=='pushpins']
    assert len(src)==len(MANUAL)
    qs={r['ticket']:r for r in queries(ids[0])}
    ff={r['ticket']:r for r in fields(ids[0])}
    targets=[];info=[]
    for r,manual in zip(src,MANUAL,strict=True):
        expired()
        f=ff[r['ticket']]
        assert r['names']==['1_additional_pushpin','missing_pushpin'] and not (r['mf'] or r['mu'])
        a,b=masks(f)
        assert not (a&b).any() and r['bbox_intersection']==0
        with load_rgb(qs[r['ticket']]) as im:
            d,e,z=proxy(im)
        pair=[]
        for goal,m,c in zip(('double','empty'),(a,b),manual,strict=True):
            k,purity,ok=check(m)
            assert k==c,(r['id'],goal,k,c)
            pair.append(k)
            info.append(dict(ticket=r['ticket'],goal=goal,cell=k,purity=purity,bbox_center_hits=ok,
                             pixel_area=int(m.sum())))
        assert pair[0]!=pair[1]
        targets.append(dict(ticket=r['ticket'],double=pair[0],empty=pair[1],rgb=[d,e],yellow=z))
    reco=[]
    for k in ('double','empty'):
        g=[r for r in info if r['goal']==k]
        ct=Counter(x['cell'] for x in g)
        reco.append(dict(goal=k,n=len(g),cells=len(ct),max_fixed=max(ct.values()),
            p_min=min(x['purity'] for x in g),p_max=max(x['purity'] for x in g),
            bbox_center_hits=sum(x['bbox_center_hits'] for x in g),min_labels=min(x['pixel_area'] for x in g),
            max_labels=max(x['pixel_area'] for x in g),yellow_correct=sum(r['rgb'][int(k=='empty')]==r[k] for r in targets)))
    table('cells.csv',reco)
    test=[r for r in ff.values() if r['category']=='pushpins' and r['name']=='missing_pushpin']
    cnt=Counter(len(x['masks']) for x in test)
    table('single.csv',[dict(mask_count=k,images=cnt[k],outside=sum(len(x['masks'])==k and not (x['mf'] or x['mu']) for x in test)) for k in sorted(cnt)])
    inputs=[qs[t['ticket']] for t in sorted(targets,key=lambda t:t['ticket'])]
    save('summary.json',dict(inputs=ids,tests=suite,queries=dump('queries',inputs),
        targets=dump('targets',sorted(targets,key=lambda t:t['ticket'])),geometry=dump('geometry',info),
        n=len(targets),pairs=len(set(MANUAL)),max_fixed_pair=max(Counter(MANUAL).values()),
        yellow_both=sum([r['double'],r['empty']]==r['rgb'] for r in targets),cells=reco))
if __name__=='__main__':main()
