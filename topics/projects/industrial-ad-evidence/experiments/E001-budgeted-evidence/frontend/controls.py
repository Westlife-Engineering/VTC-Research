"""Fixed peripheral RGB controls and a post-prediction acquisition audit."""
from hashlib import sha256
import json
from pathlib import Path
from datetime import datetime
import argparse
from common import OUT,PRODUCTS,EXPAND,expired,metrics,save,paired,auc
from frontend.probe import population,load_rgb,cv,np
from frontend.score import grid_gt
from PIL import Image
from io import BytesIO

def stats(image):
    x=image.astype(np.float32)
    l=cv.cvtColor(x,cv.COLOR_RGB2GRAY)
    rgb=x.mean(axis=(0,1),dtype=np.float64)
    delta=np.stack([x[:,:,0]-x[:,:,1],x[:,:,2]-x[:,:,1]],-1)
    return dict(lum=float(l.mean()),red=float(rgb[0]-rgb[1]),blue=float(rgb[2]-rgb[1]),
                noise=float(l.std()),chroma_sd=float(np.linalg.norm(delta.std(axis=(0,1)))),
                chroma=float(np.linalg.norm(delta,axis=2).mean()))


def features(image):
    h,w=image.shape[:2]
    assert (h,w)==(1024,1024)
    edge=np.r_[0:96,928:1024]
    corner=image[edge[:,None],edge]
    # Decimate the control on the interior and full frame only.
    sections=dict(corner=corner,field=image[::4,::4],center=image[256:-256:2,256:-256:2])
    return {k+'.'+channel:v for k,x in sections.items() for channel,v in stats(x).items()}


def posthoc(q,records):
    via=[]
    for r in q:
        path=Path(r['path'])
        dt=datetime.strptime(path.stem.split('_')[-1],'%Y%m%d%H%M%S')
        with Image.open(path) as img:
            tables=sha256(json.dumps(img.quantization,sort_keys=True).encode()).hexdigest()
        n=0
        if r['label']:
            data=Path(r['mask_path']).read_bytes()
            assert sha256(data).hexdigest()==r['mask_sha256']
            with Image.open(BytesIO(data)) as img:
                y,x=np.nonzero(np.asarray(img))
            assert len(x)==r['mask_pixels']
            n=int(np.sum(((x<96)|(x>=928))&((y<96)|(y>=928))))
        via.append(dict(id=r['id'],time=dt.isoformat(),tables=tables,corner_pixels=n))
    save('acquisition.json',via)
    y=np.asarray([r['label']==1 for r in q[16:]])
    tiny=np.asarray([r['tiny'] for r in q[16:]])
    dt=np.asarray([datetime.fromisoformat(v['time']).toordinal()*86400+
                   (datetime.fromisoformat(v['time'])-datetime.fromisoformat(v['time'][:10])).seconds
                   for v in via])
    periods={}
    for name,subset in [('fit',via[:16]),('normal',[r for r,l in zip(via[16:],y) if not l]),
                       ('anomaly',[r for r,l in zip(via[16:],y) if l])]:
        periods[name]=[min(r['time'] for r in subset),max(r['time'] for r in subset)]
    perf={}
    for k in records[0]['scores']:
        f=np.array([r['scores'][k] for r in records])
        z=np.abs(f-np.median(f[:16]))
        perf[k],_=metrics(z[16:],y,tiny,z[:16])
    return dict(time_ranges=periods,timestamp_later_auc=auc(dt[16:],y),
                corner_defects=sum(r['corner_pixels']>0 for r in via),
                quantization_tables=len({r['tables'] for r in via}),scores=perf)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('cohort',choices=['initial','expand'])
    a=ap.parse_args()
    out={}
    for p in PRODUCTS if a.cohort=='initial' else EXPAND:
        _,q=population(p)
        records=[]
        with (OUT/(p+'-controls.jsonl')).open('x') as f:
            for row in q:
                expired()
                r=dict(id=row['id'],scores=features(np.asarray(load_rgb(row))))
                print(json.dumps(r),file=f)
                records.append(r)
        paired(records,q)
        out[p]=posthoc(q,records)
        (OUT/'acquisition.json').rename(OUT/(p+'-acquisition.json'))
        print(p,out[p]['time_ranges'],'time',out[p]['timestamp_later_auc'],'touch',out[p]['corner_defects'],
              'jpeg',out[p]['quantization_tables'])
        print(p,{k:round(v['auc'],3) for k,v in out[p]['scores'].items() if k.startswith('corner')})
    save('summary.json',out)


if __name__=='__main__':
    main()
