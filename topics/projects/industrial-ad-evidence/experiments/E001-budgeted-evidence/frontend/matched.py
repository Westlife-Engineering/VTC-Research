"""Score the same visible positives against fully normal and hidden-view controls."""
import json
import argparse
from common import OUT,ROOT,read_jsonl,save,expired,paired,sha,PRODUCTS,EXPAND,auc
from frontend.probe import population,load_rgb,np
from frontend.controls import features
from frontend.black import measurements
from frontend import light,context

MATCH='33094bfcf396128064c1fe5135ef897a00797b54ec39b4d01d301f3d0c8eb75a'


def score(im,g,c):
    s,_=light.infer(im,384,g)
    f=context.infer(im,240,c)
    z=features(im)
    return dict(light=s,color=float(np.partition(f['color'],-2)[-2:].mean()),
                corner_blue=z['corner.blue'],corner_lum=z['corner.lum'],corner_noise=z['corner.noise'],
                center_blue=measurements(im)['scores']['global_mean'])


def pair_metrics(pos,neg,hidden):
    def compare(a,b):
        return auc(np.r_[a,b],np.r_[np.ones(len(a)),np.zeros(len(b))])
    return dict(n=len(pos),normals=len(neg),visible_vs_normal=compare(pos,neg),
                hidden_vs_normal=compare(hidden,neg),visible_vs_hidden=compare(pos,hidden),
                win=int((pos>hidden).sum()),tie=int((pos==hidden).sum()),
                paired=float(((pos>hidden)+.5*(pos==hidden)).mean()))


def evaluate(p,hidden):
    bank,q=population(p)
    ref=[np.array(load_rgb(v)) for v in bank]
    g=light.normal(ref,384)
    c=context.prepare(ref,240)
    records=[]
    with (OUT/(p+'.jsonl')).open('x') as f:
        for row in q+hidden:
            expired()
            v=dict(id=row['id'],scores=score(np.array(load_rgb(row)),g,c))
            print(json.dumps(v),file=f)
            records.append(v)
    paired(records,q+hidden)
    dev={v['id']:i for i,v in enumerate(q) if v['role']=='dev' and v['label']}
    neg=[i for i,v in enumerate(q) if v['role']=='dev' and not v['label']]
    assert all(v['role']=='hidden' and v['object_anomalous'] and not v['label'] for v in hidden)
    idx=np.array([dev[v['matched_id']] for v in hidden])
    near=np.array([v['time_gap']<=300 for v in hidden])
    out={}
    for k in records[0]['scores']:
        x=np.array([v['scores'][k] for v in records])
        if k not in ('light','color'):
            x=np.abs(x-np.median(x[:16]))
        pos,h=x[idx],x[len(q):]
        out[k]=dict(all=pair_metrics(pos,x[neg],h),near=pair_metrics(pos[near],x[neg],h[near]))
        for scope,d in out[k].items():
            if scope=='all':
                print(p,k,d['n'],*(round(d[a],3) for a in ('visible_vs_normal','hidden_vs_normal',
                                                              'visible_vs_hidden','paired')))
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('cohort',choices=['initial','expand'])
    a=ap.parse_args()
    path=ROOT/'roles/visibility.jsonl'
    assert sha(path.read_bytes())==MATCH
    records=read_jsonl(path)
    save('summary.json',dict(manifest=MATCH,products={
        p:evaluate(p,[v for v in records if v['product']==p])
        for p in (PRODUCTS if a.cohort=='initial' else EXPAND)}))
