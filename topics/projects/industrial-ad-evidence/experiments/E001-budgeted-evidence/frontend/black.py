"""Audit whether near-black pixels, large objects, or broad color casts carry the signal."""
from common import PRODUCTS,EXPAND,OUT,save,metrics,expired,paired,sha
from frontend.probe import population,load_rgb,np,cv
from frontend.score import grid_gt
from PIL import Image
from io import BytesIO
from pathlib import Path
import argparse
import json


def measurements(im):
    edge=np.r_[0:96,928:1024]
    c=im[edge[:,None],edge].reshape(-1,3)
    maximum=c.max(1)
    scores={}
    for gate in [-1,8,32]:
        x=np.where((maximum>gate)[:,None],c,0).astype(np.float32)
        l=cv.cvtColor(x[:,None],cv.COLOR_RGB2GRAY).ravel()
        scores.update({f'{gate}.lum':float(l.mean()),f'{gate}.noise':float(l.std()),
                       f'{gate}.blue':float(x[:,2].mean()-x[:,1].mean())})
    center=im[256:-256,256:-256]
    bg=center[:,:,2].astype(np.int16)-center[:,:,1]
    scores['global_median']=float(np.median(bg))
    scores['global_mean']=float(bg.mean())
    for i,a in enumerate([bg[:256,:256],bg[:256,256:],bg[256:,:256],bg[256:,256:]]):
        scores['quarter'+str(i)]=float(a.mean())
    return dict(scores=scores, corner_max=c.max(0).tolist(),corner_min=c.min(0).tolist(),
                max_pixel=int(maximum.max()),above8=int((maximum>8).sum()),above32=int((maximum>32).sum()),
                center_min=center.min((0,1)).tolist(),center_max=center.max((0,1)).tolist())


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('cohort',choices=['initial','expand'])
    a=ap.parse_args()
    results={}
    for p in PRODUCTS if a.cohort=='initial' else EXPAND:
        _,q=population(p)
        records=[]
        with (OUT/(p+'-raw.jsonl')).open('x') as f:
            for row in q:
                expired()
                r=dict(id=row['id'],**measurements(np.asarray(load_rgb(row))))
                print(json.dumps(r),file=f)
                records.append(r)
        paired(records,q)
        label=np.array([bool(r['label']) for r in q[16:]])
        tiny=np.array([r['tiny'] for r in q[16:]])
        seq={}
        for key in records[0]['scores']:
            x=np.array([v['scores'][key] for v in records])
            z=np.abs(x-np.median(x[:16]))
            seq[key],_=metrics(z[16:],label,tiny,z[:16])
        by_class={}
        for name,mask in [('normal',~label),('anomaly',label)]:
            sample=[v for v,y in zip(records[16:],mask,strict=True) if y]
            example=min(sample,key=lambda v:sha(('F06/42/'+v['id']).encode()))
            by_class[name]=dict(example=example,
                **{k:np.percentile([v[k] for v in sample],[0,50,100]).tolist()
                   for k in ['max_pixel','above8','above32']},
                center_bg=np.percentile([v['scores']['global_mean'] for v in sample],[0,50,100]).tolist())
        print(p,[(k,by_class[k]['max_pixel'],by_class[k]['above8'],np.round(by_class[k]['center_bg'],2).tolist())
                 for k in by_class])
        print(p,{k:round(v['auc'],3) for k,v in seq.items()})
        results[p]=dict(metrics=seq,distributions=by_class)
    save('summary.json',results)


if __name__=='__main__':
    main()
