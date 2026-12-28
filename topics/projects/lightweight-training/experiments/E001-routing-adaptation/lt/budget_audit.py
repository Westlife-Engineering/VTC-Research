"""B3 mechanism audit. Transfer frozen selectors, then split alarms from the concrete choice."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .budget_curve import FIELDS, K, LOCK, SIZES, SEED
from .score_io import check, load_manifest, load_predictions

ARMS=('m512','e1_map')


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def load(f):
    return json.loads(f.read_bytes())


def save(f,value):
    with f.open('x') as stream:
        print(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False),file=stream)


def table(f,rows):
    with f.open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def sources(dirs):
    sources={}
    for d in dirs:
        c=load(d/'config.json')
        check(c['action']=='score' and c['panels']==list(LOCK),'wrong scoring run')
        check(load(d/'exit.json')['status']=='passed' and load(d/'result.json')['complete'],'failed score')
        check(sha(d/'config.json')==load(d/'request.json')['config_sha256'],'scoring configuration drift')
        base=d/'score'
        proof=load(d/'evidence.json')
        check(sha(base/'summary.json')==proof['score/summary.json']['sha256'],'changed summary')
        s=load(base/'summary.json')
        for n,h in s['outputs'].items():
            check(sha(base/n)==h==proof['score/'+n]['sha256'],'changed B3 evidence')
        a=s['identity']['adapter']
        check(a in ARMS and a not in sources and not any(item['greedy_conflicts'] for item in s['arms']),
              'unexpected or conflicting answer')
        parents={}
        for pid in c['parents']:
            r=d.parent/pid
            rc=load(r/'config.json')
            info=load(r/'evidence.json')
            check(sha(r/'config.json')==info['config.json']['sha256']==load(r/'request.json')['config_sha256'],
                  'changed input')
            check(rc['adapter']==a and rc['routes']==['wide'] and rc['action']=='eval' and
                  rc['source_hash']==s['identity']['source_hash'] and rc['init_sha256']==s['identity']['init_sha256']
                  and load(r/'result.json')['weights']==s['identity']['weights']
                  and list(FIELDS)==rc['fields'] and rc['slots']==[0] and rc['ref_k']==[16],'model drift')
            check(load(r/'exit.json')['status']=='passed','incomplete parent')
            parents[rc['k']]=r
        check(set(parents)==set(K),'missing budget')
        sources[a]=(d,parents)
    check(set(sources)==set(ARMS),'expected two Adapter families')
    return sources


def peaks(path):
    names=load(path/'model.json')['features']
    i=names.index('top2')
    def panel(name):
        v=np.array([json.loads(x)['x'][i] for x in (path/(name+'.features.jsonl')).read_text().splitlines()])
        check(len(v)==SIZES[name] and np.isfinite(v).all(),'feature coverage')
        return v
    return {name:panel(name) for name in LOCK}


def reversed_policy(dev_peak,train_peak):
    """The online policy takes a threshold based only on the training examples."""
    threshold=np.median(train_peak)
    online=np.where(dev_peak>=threshold,16,112)
    ranks=np.argsort(np.argsort(dev_peak,kind='stable'),kind='stable')
    check(len(dev_peak)%2==0,'hard total requires even sample count')
    reverse=np.where(ranks<len(dev_peak)//2,112,16)
    return reverse,online


def choose(src):
    features={a:peaks(d/'score') for a,(d,_) in src.items()}
    for tag in LOCK:
        check(np.array_equal(features['m512'][tag],features['e1_map'][tag]),'different underlying images')
        check(len({sha(d/'score'/f'{tag}.features.jsonl') for d,_ in src.values()})==1,'feature drift')
    peaks_by_tag=features['m512']
    result={}
    for tag in ('dev1','dev2'):
        rev,on=reversed_policy(peaks_by_tag[tag],peaks_by_tag['route'])
        schedules=dict(reverse=rev,median=on,fixed64=np.full(len(rev),64),
                       fixed16=np.full(len(rev),16),fixed112=np.full(len(rev),112))
        for a,(d,_) in src.items():
            p=d/'score'
            v=load(p/(tag+'.decisions.json'))
            check(v['model_sha256']==sha(p/'model.json') and
                  v['features_sha256']==sha(p/(tag+'.features.jsonl')),'wrong selector parent')
            for key in ('online','offline','peak_prior'):
                u=np.array(v['choices'][key])
                check(u.shape==(SIZES[tag],3) and (u==u[:,:1]).all() and np.isin(u,K).all(),'bad choices')
                if key=='peak_prior':
                    check(np.all(u[:,0]+rev==128),'inverse is not exact')
                    schedules[key]=u[:,0]
                else:
                    schedules[a+'_'+key]=u[:,0]
                if key=='offline':
                    check(u[:,0].sum()==64*len(rev),'different spend')
        result[tag]=schedules
    return result,float(np.median(peaks_by_tag['route']))


def decision(q, field, raw):
    names=[q['option_ids'][a] for a in q['letters']]
    check(raw['option_order']==names,'choice order')
    null=names.index('No' if field=='vis' else 'no-visible-defect')
    scores=np.array(raw['logits'],float)
    check(raw['pred'] in q['letters'],'invalid first symbol, cannot swap decisions')
    pred=q['letters'].index(raw['pred'])
    check(scores[pred]==scores.max(),'non-greedy decoding')
    specific=scores.copy()
    specific[null]=-np.inf
    chosen=int(specific.argmax())
    check(pred in (null,chosen),'unexpected tie rule')
    y=q['target']
    return (pred!=null,chosen==y,y!=null, float(specific[chosen]-scores[null]),chosen<null)


def load_choices(root,tag,parents,files):
    file=root/'manifests'/f'{tag}.jsonl'
    check(sha(file)==LOCK[tag],'manifest drift')
    rows,questions,_=load_manifest(file,list(FIELDS),files,1)
    check(len(rows)==SIZES[tag]==len({r['group_id'] for r in rows}),'unexpected grouping')
    check(all(r['role']==('train' if tag=='route' else 'design') for r in rows),'split drift')
    arrays=[]
    for k in K:
        d=parents[k]
        f=d/f'panel-{tag}.jsonl'
        check(sha(f)==load(d/'evidence.json')[f.name]['sha256'],'raw logits drift')
        arms=load_predictions([f],questions,files)
        check(len(arms)==1,'multiple raw systems')
        lookup=next(iter(arms.values()))
        vals=[]
        for row in rows:
            per=[]
            for field in FIELDS:
                q=row['questions'][field]
                raw=lookup[q['question_id']]
                check(raw['kq']==k and raw['kr']==[16] and raw['run_id']==d.name,'cost or parent drift')
                per.append(decision(q,field,raw))
            vals.append(per)
        arrays.append(vals)
    x=np.stack(arrays,axis=1)
    check((x[:,:,:,2]==x[:,0:1,0:1,2]).all(),'incompatible visibility')
    return rows,x


def train_shift(panel,x):
    check(panel=='route' and x.shape==(SIZES['route'],3,3,5),'train on route only')
    return (x[:,:,:,3]-x[:,1:2,:,3]).mean(axis=0)


def swaps(x, schedule, offset):
    """Swap decisions from two already computed predictions, not an online decoder."""
    check(np.isin(schedule,K).all() and schedule.shape==(len(x),),'bad selector')
    j=np.searchsorted(K,schedule)
    dyn=x[np.arange(len(j)),j]
    base=x[:,1]
    g0,t0=base[:,:,0].astype(bool),base[:,:,1].astype(bool)
    g1,t1=dyn[:,:,0].astype(bool),dyn[:,:,1].astype(bool)
    margin=base[:,:,3]+offset[j]
    g_hat=(margin>0)|((margin==0)&base[:,:,4].astype(bool))
    y=base[:,:,2].astype(bool)
    def correct(g,t):
        return np.where(y,g&t,~g)
    ref=correct(g0,t0)
    actual=correct(g1,t1)
    gating=correct(g1,t0)
    choice=correct(g0,t1)
    simulated=correct(g_hat,t0)
    check(np.array_equal(actual[:,0],gating[:,0]),'binary merge')
    return dict(actual=actual,alarm_swap=gating,choice_swap=choice,shift64=simulated),ref,g0,g1,t0,t1


def weights(rows,draws,seed,grouping):
    groups=[r[grouping] for r in rows]
    _,ids=np.unique(groups,return_inverse=True)
    n=int(ids.max())+1
    rng=np.random.default_rng(seed)
    return rng.multinomial(n,np.full(n,1./n),size=draws)[:,ids].astype(float)


def contrast(bits,weight):
    # Resample whole objects or product clusters. The frozen allocation is kept fixed.
    totals=weight @ bits
    boots=totals/weight.sum(1)
    return np.quantile(boots,[.025,.975],axis=0)


def report(rows,x,policies,offset,tag,adapter,draws,seed):
    groups={k:weights(rows,draws,seed,k) for k in ('group_id','category')}
    visible=np.array([r['visibility']=='visible' for r in rows])
    normal=np.array([r['visibility']=='normal' for r in rows])
    invisible=~(visible|normal)
    metrics=[]
    decisions=[]
    for key,schedule in policies.items():
        systems,ref,g0,g1,t0,t1=swaps(x,schedule,offset)
        for k in K:
            chosen=schedule==k
            decisions.append(dict(panel=tag,adapter=adapter,policy=key,kq=k,views=int(chosen.sum()),
                positive=int((chosen&visible).sum()),normal=int((chosen&normal).sum()),
                invisible=int((chosen&invisible).sum())))
        for view,hit in systems.items():
            values=hit.astype(float)-ref
            base=dict(panel=tag,adapter=adapter,policy=key,view=view,
                      assigned_mean=float(np.mean(schedule)),correct=int(hit.sum()),n=int(hit.size),
                      vis=int(hit[:,0].sum()),type=int(hit[:,1].sum()),loc=int(hit[:,2].sum()),
                      visible_joint=int(hit[visible].all(1).sum()),
                      visible_recalled=int(hit[visible,0].sum()),normal_fp=int((~hit[normal,0]).sum()),
                      invisible_fp=int((~hit[invisible,0]).sum()),rescued=int((hit&~ref).sum()),
                      lost=int((~hit&ref).sum()),net=int(values.sum()),pp=float(100*values.mean()))
            if view=='actual':
                base.update(positive_type_top=int(t1[visible,1].sum()),positive_loc_top=int(t1[visible,2].sum()),
                            vis_gate_flips=int((g1[:,0]!=g0[:,0]).sum()),
                            attr_gate_flips=int((g1[:,1:]!=g0[:,1:]).sum()))
            else:
                base.update(positive_type_top='',positive_loc_top='',vis_gate_flips='',attr_gate_flips='')
            for cluster,weight in groups.items():
                low,high=contrast(values.mean(axis=1),weight)
                base[cluster+'_lo']=float(100*low)
                base[cluster+'_hi']=float(100*high)
            metrics.append(base)
    return metrics,decisions


def run(dirs,out,draws,seed):
    src=sources(dirs)
    root=dirs[0].parent.parent
    check(all(d.parent.parent==root for d in dirs),'wrong host')
    out.mkdir(parents=True)
    files=[]
    selectors,threshold=choose(src)
    save(out/'selectors.json',{k:{n:x.tolist() for n,x in v.items()} for k,v in selectors.items()})
    shift={}
    for a,(_,parents) in src.items():
        rows,x=load_choices(root,'route',parents,files)
        shift[a]=train_shift('route',x)
    save(out/'offsets.json',{a:v.tolist() for a,v in shift.items()})
    results,counts,arms=[],[],[]
    for tag,policies in selectors.items():
        for a,(_,parents) in src.items():
            rows,x=load_choices(root,tag,parents,files)
            estimates,breakdown=report(rows,x,policies,shift[a],tag,a,draws,seed)
            results.extend(estimates)
            counts.extend(breakdown)
            arms.append(dict(panel=tag,adapter=a,greedy_conflicts=0))
    table(out/'decomposition.csv',results)
    table(out/'assigned.csv',counts)
    save(out/'summary.json',dict(panel=dict(groups=sum(SIZES.values()),scores=384),arms=arms,files=files,
         train_median=threshold,draws=draws,seed=seed,parents={a:d.name for a,(d,_) in src.items()},
         outputs={f.name:sha(f) for f in out.iterdir()}))
    print(len(results),'contrast rows',len(counts),'budget subsets')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--runs',type=Path,nargs=2,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--bootstrap',type=int,default=2000)
    ap.add_argument('--seed',type=int,default=SEED)
    args=ap.parse_args()
    run(args.runs,args.out,args.bootstrap,args.seed)
