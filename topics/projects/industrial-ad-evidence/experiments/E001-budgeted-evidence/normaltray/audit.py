"""OH00. Inspect unmarked trays independently of the original mask summaries."""
from io import BytesIO
from collections import Counter
import numpy as np
from PIL import Image
from common import OUT,expired,save,sha
from locofields.data import fields,queries,load_rgb
from locofields.freeze import dump
from multitask.release import D
from scorecard import parents,read
from targetpoint.cells import proxy,cell
from targetpoint.inventory import box

def details(r,m):
    b=(D/'images'/m['id']).read_bytes()
    assert sha(b)==m['sha256']
    with Image.open(BytesIO(b)) as im:
        x=np.asarray(im)
    if x.ndim==3:
        assert (x==x[:,:,:1]).all()
        x=x[:,:,0]
    h,w=x.shape
    lab,=m['labels']
    a=x>0
    assert (a.sum()==lab['pixels'] and (x[a]==lab['value']).all()
            and lab['name']==r['name'] and box(a)==lab['box'])
    y,x=np.nonzero(a)
    n=np.bincount(y*3//h*5+x*5//w,minlength=15)
    l,t,u,v=box(a)
    k=int(n.argmax())+1
    return dict(major=k,share=float(n.max()/n.sum()),box=cell((l+u)/(2*w),(t+v)/(2*h)),
                centroid=cell((x.mean()+.5)/w,(y.mean()+.5)/h))

def main():
    ids=parents()
    assert read(ids[1])['inputs'][0]==ids[0]
    src=[r for r in fields(ids[0]) if r['category']=='pushpins' and not (r['mf'] or r['mu'])]
    q={r['ticket']:r for r in queries(ids[0])}
    normals=[r for r in src if r['kind']=='good'][:24]
    flaws=[r for r in src if r['name'] in ('missing_pushpin','1_additional_pushpin')]
    assert len(normals)==24 and len(flaws)==55
    a=[]
    for j,r in enumerate(sorted(normals+flaws,key=lambda r:r['ticket'])):
        expired()
        assert (r['width'],r['height'])==(1700,1000)
        if j%9==0:
            sheet=Image.new('RGB',(3*440,3*260))
        with load_rgb(q[r['ticket']]) as im:
            d,e,z=proxy(im)
            sheet.paste(im.resize((435,256),Image.Resampling.LANCZOS),((j%3)*440,(j//3%3)*260))
        if j%9==8 or j==len(normals)+len(flaws)-1:
            sheet.save(OUT/f'sheet{j//9}.jpg',quality=91)
        a.append(dict(index=j,ticket=r['ticket'],kind=r['kind'],name=r['name'],yellow=z,
                      masks=[details(r,m) for m in r['masks']]))
    save('summary.json',dict(inputs=ids,n=len(a),geometry=dump('geometry',a),
          counts=Counter(f"{r['name']}.{len(r['masks'])}" for r in a)))
if __name__=='__main__':main()
