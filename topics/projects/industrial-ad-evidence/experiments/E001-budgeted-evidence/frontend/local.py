"""Color-envelope ablation. Only compute responses from pixels and normal references."""
import argparse
import json
from common import PRODUCTS,EXPAND,OUT,ROOT,sha,read_jsonl,save,paired,expired
from frontend.probe import population,cv,load_rgb,diff,envelope,np
from frontend.context import channels,measure
from frontend.score import score_maps
from frontend.matched import MATCH,pair_metrics


def features(im):
    v,_=channels(im,240)
    for k in ('red','blue'):
        v['d'+k]=v[k]-cv.blur(v[k],(21,21))
    return v


def predict(im,env):
    x=features(im)
    maps={k:measure(diff(v,env[k]),240) for k,v in x.items()}
    c=np.hypot(maps['red'],maps['blue'])
    d=np.hypot(maps['dred'],maps['dblue'])
    return dict(gray=maps['lum'],localgray=maps['contrast'],color=c,localcolor=d,
                mix=np.hypot(maps['lum'],c),localmix=np.hypot(maps['contrast'],d))


def analyze(p,hidden):
    bank,q=population(p)
    refs=[features(np.asarray(load_rgb(r))) for r in bank]
    env={k:envelope([x[k] for x in refs],5) for k in refs[0]}
    recs,maps=[],[]
    for r in q+hidden:
        expired()
        fields=predict(np.asarray(load_rgb(r)),env)
        maps.append(np.stack(list(fields.values())))
        recs.append(dict(id=r['id'],role=r['role']))
    paired(recs,q+hidden)
    x=np.stack(maps)
    assert np.isfinite(x).all() and x.shape==(len(recs),len(fields),576)
    np.save(OUT/(p+'-maps.npy'),x,allow_pickle=False)
    save(p+'-ids.json',dict(ids=[r['id'] for r in recs],methods=list(fields),bank=[r['id'] for r in bank]))
    loc=score_maps(p,q,{k:x[:len(q),j] for j,k in enumerate(fields)})
    link={v['id']:i for i,v in enumerate(q) if v['role']=='dev' and v['label']}
    match=[link[v['matched_id']] for v in hidden]
    near=np.array([v['time_gap']<=300 for v in hidden])
    normals=[i for i,v in enumerate(q) if v['role']=='dev' and not v['label']]
    scores=np.partition(x,-2,axis=2)[:,:,-2:].mean(2)
    for i,k in enumerate(fields):
        f=scores[:,i]
        pos,h=f[match],f[len(q):]
        loc[k].update(all=pair_metrics(pos,f[normals],h),near=pair_metrics(pos[near],f[normals],h[near]))
        print('pair',p,k,*[round(v,3) for v in (loc[k]['all']['visible_vs_hidden'],
              loc[k]['all']['paired'],loc[k]['near']['paired'])],loc[k]['hit1'],loc[k]['hit2'])
    return loc


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('cohort',choices=['initial','expand'])
    a=ap.parse_args()
    path=ROOT/'roles/visibility.jsonl'
    assert sha(path.read_bytes())==MATCH
    records=read_jsonl(path)
    save('summary.json',dict(manifest=MATCH,products={
        p:analyze(p,[v for v in records if v['product']==p])
        for p in (PRODUCTS if a.cohort=='initial' else EXPAND)}))
