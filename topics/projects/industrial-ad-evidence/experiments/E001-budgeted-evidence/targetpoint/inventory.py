"""NV00. Evaluate original masks by code and render aligned local review atlases."""
from collections import Counter,defaultdict
from io import BytesIO
from pathlib import Path
from PIL import Image
from scipy import ndimage
import numpy as np
from common import OUT,save,sha,expired
from locofields.data import fields,queries,load_rgb
from locofields.freeze import dump
from multitask.release import D
from scorecard import parents,read,table

def masks(r):
    result=defaultdict(list)
    for m in r['masks']:
        b=(D/'images'/m['id']).read_bytes()
        assert sha(b)==m['sha256']
        with Image.open(BytesIO(b)) as im:
            x=np.asarray(im)
            label,=m['labels']
            a=x>0
            assert im.size==(r['width'],r['height']) and a.sum()==label['pixels']
            assert (x[a]==label['value']).all()
            result[label['name']].append(a)
    assert sorted(result)==r['names'] and len(result)==2
    return [np.logical_or.reduce(result[k]) for k in r['names']]

def box(m):
    y,x=np.nonzero(m)
    return [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]

def extent(m):
    x,y,X,Y=box(m)
    r=np.zeros_like(m)
    r[y:Y,x:X]=True
    return r

def grid(m):
    # All possible centers of a valid pair of integer corners in [0, 392].
    h,w=m.shape
    axis=np.arange(1,784)
    return m[np.ix_(axis*h//784,axis*w//784)]

def best(grids):
    n=len(grids)
    assert 1<=n<=30
    bits=np.zeros((2,*grids[0][0].shape),np.uint32)
    for i,(a,b) in enumerate(grids):
        bits[0,a]|=1<<i
        bits[1,b]|=1<<i
    A,B=[list(map(int,np.unique(v))) for v in bits]
    return dict(best_a=max(i.bit_count() for i in A),best_b=max(i.bit_count() for i in B),
        best_two=max((i&j).bit_count() for i in A for j in B),
        best_same=max(int(k).bit_count() for k in np.unique(bits[0]&bits[1])))

def review(x,a,b,size):
    w,h=size
    y=x.copy()
    y.thumbnail(size)
    m=np.zeros((x.height,x.width,3),np.uint8)
    m[a]=[0,220,255];m[b]=[255,120,30];m[a&b]=[255,255,255]
    item=Image.fromarray(m).resize(y.size,Image.Resampling.NEAREST)
    frame=Image.new('RGB',(2*w,h),(58,58,58))
    frame.paste(y,(0,0))
    frame.paste(Image.blend(y,item,.7),(w,0))
    return frame

def main():
    ids=parents()
    assert read(ids[1])['inputs'][3]==ids[0]
    rows=sorted([r for r in fields(ids[0]) if len(r['names'])==2],key=lambda r:r['id'])
    qs={q['ticket']:q for q in queries(ids[0])}
    assert len(rows)==47 and all(r['kind']=='logical_anomalies' for r in rows)
    records=[];counts=[];arr=[];atoms=[]
    for c in sorted({r['category'] for r in rows}):
        g=[r for r in rows if r['category']==c]
        size=(142,284) if c=='juice_bottle' else ((410,242) if c=='pushpins' else (322,222))
        cols=4 if c=='juice_bottle' else 2
        nr=3
        grids=defaultdict(list)
        for i,r in enumerate(g):
            expired()
            a,b=masks(r)
            assert int((a|b).sum())==r['area']
            aa,bb=extent(a),extent(b)
            for mode,pair in [('mask',(a,b)),('exclusive',(a&~b,b&~a)),('box',(aa,bb))]:
                grids[mode].append(tuple(grid(m) for m in pair))
            item=dict(ticket=r['ticket'],id=r['id'],category=c,index=i,names=r['names'],mf=r['mf'],mu=r['mu'],
                  files=len(r['masks']),shape=list(a.shape),a=int(a.sum()),b=int(b.sum()),
                  ac=int(ndimage.label(a,np.ones((3,3)))[1]),bc=int(ndimage.label(b,np.ones((3,3)))[1]),
                  box_a=box(a),box_b=box(b),intersection=int((a&b).sum()),bbox_intersection=int((aa&bb).sum()))
            item['nested_fraction']=item['intersection']/min(item['a'],item['b'])
            item['small']=min(item['a'],item['b'])/a.size
            item['big']=max(item['a'],item['b'])/a.size
            records.append(item)
            print(c,i,r['id'].split('/')[-1],r['names'],item['ac'],item['bc'],item['box_a'],item['box_b'],round(item['nested_fraction'],4),flush=True)
            if i%(cols*nr)==0: sheet=Image.new('RGB',(size[0]*2*cols,size[1]*nr))
            with load_rgb(qs[r['ticket']]) as im:
                sheet.paste(review(im,a,b,size),((i%cols)*2*size[0],((i//cols)%nr)*size[1]))
            if (i+1)%(cols*nr)==0 or i+1==len(g):sheet.save(OUT/(c+str(i//(cols*nr))+'.png'))
        for k,x in grids.items():
            arr.append(dict(category=c,region=k,n=len(g),**best(x)))
        for k in sorted({tuple(r['names']) for r in g}):
            p=[r for r in records if r['category']==c and tuple(r['names'])==k]
            q=[r['index'] for r in p]
            counts.append(dict(category=c,a=k[0],b=k[1],n=len(p),mf=sum(r['mf'] for r in p),mu=sum(r['mu'] for r in p),
                 connected=sum(r['ac']==r['bc']==1 for r in p),mask_disjoint=sum(not r['intersection'] for r in p),
                 box_disjoint=sum(not r['bbox_intersection'] for r in p),
                 nested_min=min(r['nested_fraction'] for r in p),nested_max=max(r['nested_fraction'] for r in p),
                 min_big=min(r['big'] for r in p),max_big=max(r['big'] for r in p),
                 fixed_mask=best([grids['mask'][i] for i in q])['best_two'],
                 fixed_exclusive=best([grids['exclusive'][i] for i in q])['best_two']))
    table('types.csv',counts);table('fixed.csv',arr)
    save('summary.json',dict(inputs=ids,n=len(rows),digest=dump('inventory',records)))
if __name__=='__main__':main()
