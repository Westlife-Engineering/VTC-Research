"""Fixed spatial readouts on E01/E02 plus post-hoc stratification by localization."""
from collections import Counter
import json
import numpy as np
from common import OUT,metrics,auc,save
from vision.analyze import load_grid,reduce
from frontend.score import grid_gt
from reference.regions import windows,rows

y,x=np.mgrid[:24,:24].reshape(2,-1)
a,b=np.minimum(y,23-y),np.minimum(x,23-x)
ROI=dict(full=a>=0,corners=(a<2)&(b<2),rim=(a<3)|(b<3),inner=(a>=3)&(b>=3),center=(a>=6)&(b>=6))


def evaluate(run):
    product,side,split,records,channels,fields=load_grid(run)
    assert side==672 and len(split['fit'])==16
    dev=split['dev']
    labels=np.array([bool(v['label']) for v in dev])
    tiny=np.array([v['tiny'] for v in dev])
    predictions={}
    areas={}
    for name in ('b16p.near','b24p.near','m.near'):
        m=fields[:,channels.index(name),:]
        peaks=np.argsort(-m[16:],axis=1,kind='stable')[:,:2]
        first=[rows(windows(f)[0]) for f in m[16:]]
        scores={region:reduce(m[:,mask],2) for region,mask in ROI.items()}
        predictions[name]=dict(peaks=peaks.tolist(),first=np.array(first).tolist(),
                              scores={k:v.tolist() for k,v in scores.items()})
    save(product+'-fixed.json',dict(ids=[r['id'] for r in records],predictions=predictions))
    gt=np.stack([grid_gt(v) if v['label'] else np.zeros(576,dtype=int) for v in dev])
    assert gt.shape==(len(dev),576)
    save(product+'-gt.json',dict(ids=[r['id'] for r in dev],pixels=gt.tolist()))
    for name,p in predictions.items():
        areas[name]={}
        for roi,mask in ROI.items():
            scores=np.array(p['scores'][roi])
            perf,alarm=metrics(scores[16:],labels,tiny,scores[:16])
            nohit=gt[:,mask].sum(1)==0
            groups={roi+'_miss':nohit}
            if roi=='full':
                for key in ('peaks','first'):
                    hit=np.take_along_axis(gt,np.array(p[key]),axis=1).sum(1)>0
                    groups[key+'_hit']=hit
                    groups[key+'_miss']=~hit
                groups['corner_alarm_only']=np.array(p['scores']['corners'][16:])>max(p['scores']['corners'][:16])
            for key,selection in groups.items():
                pos=selection&labels
                use=pos|~labels
                perf[key]=dict(n=int(pos.sum()),tp=int((pos&alarm).sum()),tiny=int((selection&tiny).sum()),
                               micro=int((selection&tiny&alarm).sum()),
                               auc_against_all_normals=auc(scores[16:][use],labels[use]) if pos.any() else None)
            areas[name][roi]=perf
        f=areas[name]['full']
        print(product,name,[round(z['auc'],3) for z in areas[name].values()],
              'full',f['micro'],f['fp'],'first_miss',f['first_miss'],'peak_miss',f['peaks_miss'])
    return areas


if __name__=='__main__':
    parents=json.loads((OUT/'config.json').read_text())['parent_run_ids']
    save('summary.json',{json.loads((OUT.parent/run/'summary.json').read_text())['config']['product']:evaluate(run)
                         for run in parents})
