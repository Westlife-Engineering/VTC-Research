"""Hold the original support fixed. Measure scale tails and C under crossed D,A,lambda,beta."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import partial
import itertools
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file

from analysis6 import checked_csv
from common6 import DS, R, allocate, cohort, digest, hashfile, keyset, load, put, require, run_dir
from contract6 import bank_source, read_row, unpack
from features6 import normalize, tensor_hash
from penalty6 import VALID,NEIGHBOR
from verification.archived import install
import routes
import geometry as geom

DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent))
import cross_routes as cross
from freeze import check as check_frozen
from weight_path import initial
from limit_path import difference

NAME='normal-end-paths'
NORMAL='adaptive-normal-responses'
MAX_INT=2**31-1
GAIN=tuple(sorted(set(geom.GAIN+(2.**-24,2.**-16,2.**-12,2.**-8,2.**-4)+
                     tuple(2.**i for i in (3,4,5,6,8,10,12,14,16,18,20,22,24,26,28,30,32,36,40,44,48)))))
SHAPE=tuple(sorted(set(geom.POW+tuple(2.**i for i in (-40,-32,-30,-28,-26,-24,-22,-20,-18,-16,-14,
                         -12,-10,-8,-6,-5,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20)))))
COUNTS=tuple(sorted(set(geom.COUNT+tuple(2**i for i in range(6,31))+(MAX_INT,))))
DLEVELS=('base','res')
ALEVELS=('base','mid','ap')
LAMBDA=(.25,2.,4.,8.,64.,16384.)
CLEVELS=('base','raw','rank')
MODES=('fixed','linear')
BETA=(0.,.001,.025,.1,.2,.5,1.,4.,16.,64.,256.,1024.,2.**14,2.**18,2.**24,2.**30,2.**60)
N,K,F=576,192,np.float32
T=np.arange(K)
ADJ=np.zeros((N,N),bool)
SRC,DIRECTIONS=np.nonzero(VALID)
DST=NEIGHBOR[SRC,DIRECTIONS]
ADJ[SRC,DST]=True
assert np.array_equal(ADJ,ADJ.T) and not np.diag(ADJ).any()


def local_constraints(gram,d,a,order,high):
    """Only winner penalties matter to this sufficient certificate."""
    full=np.vstack([initial(d)[None],np.minimum.accumulate(d[order[:-1]],axis=0)])
    rank=np.full(N,K)
    rank[order]=T
    live=rank[None]>=T[:,None]
    priorities=np.where(live,full+F(4)*a[None],-np.inf)
    require(np.array_equal(np.argmax(priorities,axis=1),order),'wrong ST winner')
    priorities[T,order]=-np.inf
    rival=np.argmax(priorities,axis=1)
    chosen=order[None,:]
    before=(T[None,:]<T[:,None]) & ADJ[chosen,order[:,None]]
    cover=np.where(before,np.maximum(F(0),gram[chosen,order[:,None]])*a[chosen],F(0)).max(axis=1)
    num=(before*high[chosen]).sum(axis=1).astype(F)
    require(num.max()<=8,'neighborhood')
    floor=priorities[T,rival]
    strict=rival<order
    return full[T,order],a[order],cover,num,floor,strict


def local_bound(div,score,cover,count,floor,strict):
    def ok(h):
        b=np.minimum(F(1),count/F(h))
        val=div+F(4)*np.maximum(F(0),score-b*cover)
        return not np.any((val<floor) | ((val==floor) & strict))
    if not ok(MAX_INT):
        return None
    left,right=0,MAX_INT
    while right-left>1:
        mid=(left+right)//2
        if ok(mid):
            right=mid
        else:
            left=mid
    require(ok(right) and (left==0 or not ok(left)),'denominator boundary')
    return right


def upper_support(gram,sim,a):
    base=np.maximum(F(0),gram[SRC,DST])*a[SRC]
    raw=base*np.maximum(F(0),sim[SRC,DST])
    require(np.all((raw<=0)|(base>0)),'support')
    lo=routes._progress('linear_max',BETA[-1],K)[1]
    info={'all_edges':len(base),'lost_positive':int(((base>0)&(raw==0)).sum())}
    for label,values in [('base',base),('raw',raw)]:
        pos=values[values>0]
        info[label+'_positive']=len(pos)
        info[label+'_min']=float(pos.min()) if len(pos) else None
        require(not len(pos) or (np.isfinite(lo*pos.min()) and lo*pos.min()>=a.max()),'inadequate cap')
    return info


def extremes():
    lo=np.full(K,F(48./191.),F)
    lo[0]=0
    hi=np.zeros(K,F)
    hi[-1]=48.
    return lo,hi


def compare(kind,s,r):
    return {kind+'_'+k:v for k,v in difference(s,r).items()}


def use_directions(unit,center):
    norm=center.norm(dim=1,keepdim=True)
    require(torch.isfinite(norm).all(),'nonfinite component')
    return torch.where(norm==0,unit,-center/torch.where(norm==0,torch.ones_like(norm),norm))


def tails(x,center,gram,d,a,st,sim,stored):
    def choose(**kw):
        return routes._trajectory(gram,d,a,k=K,**kw)[0]
    high=np.zeros(N,np.uint8)
    high[routes._stable_top(a,K)]=1
    lo,hi=extremes()
    neg=use_directions(x,center)
    residual=F(1)-(neg@neg.T).numpy()
    diverge=choose(residual=residual)
    lowpow=choose(beta=lo)
    highpow=choose(beta=hi)
    fixed=choose(beta=np.full(K,.25,F))
    strength=choose(residual=F(1)-sim)
    bound=local_bound(*local_constraints(gram,d,a,st,high))
    def local(h):
        return choose(high=high,local_count=h)
    near=local(bound-1) if bound and bound>1 else None
    if bound:
        require(np.array_equal(st,local(bound)),'local integer certificate')
    summary=dict(local_bound=bound,bound_exists=int(bound is not None),
                 smaller_same_order=None if near is None else int(np.array_equal(st,near)),
                 smaller_same_set=None if near is None else difference(near,st)['same_set'],
                 **compare('zero_power_vs_positive',fixed,lowpow),
                 **compare('last_only_vs_st',highpow,st),**compare('negative_center_vs_st',diverge,st))
    anchors={'ST':st,'D1_neighbors_10':strength,'B_local_count_scale_2':local(2)}
    for name,order in anchors.items():
        stored['anchors'].append(dict(arm=name,order=order))
    for axis,levels,bottom,limit in (('gain',GAIN,st,diverge),('shape',SHAPE,lowpow,highpow),
                                    ('count',COUNTS,local(1),st)):
        prev=None
        for v in levels:
            islo=ishi=None
            if axis=='shape':
                schedule=routes._progress('power_mean025',v,K)
                islo=int(np.array_equal(schedule,lo))
                ishi=int(np.array_equal(schedule,hi))
                order=choose(beta=schedule)
                if islo:
                    require(np.array_equal(order,lowpow),'small exponent')
                if ishi:
                    require(np.array_equal(order,highpow),'high exponent')
            elif axis=='gain':
                order=choose(residual=geom.directions(x,center,v)) if v else st
                if v==1.:
                    require(np.array_equal(order,strength),'unit residual dose')
            else:
                order=local(v)
                if bound and v>=bound:
                    require(np.array_equal(order,st),'bound violates grid')
            stored['scan'].append(dict(axis=axis,level=v,table_low=islo,table_high=ishi,
                         changed_prior=None if prev is None else difference(order,prev)['different_cells'],
                         **compare('low',order,bottom),**compare('high',order,limit),**compare('st',order,st)))
            prev=order
    stored['bounds'].append(summary)


def crossed(gram,d,a,mid,template,sim,st,stored):
    stored['support'].append(upper_support(gram,sim,a))
    sorted_a=np.sort(a,kind='stable')
    ap=mid*(F(.5)+F(.5)*template)
    scores={'base':a,'mid':routes._rank_scale(mid,sorted_a,a)[0],
            'ap':routes._rank_scale(ap,sorted_a,a)[0]}
    stored['anchors'].append(dict(arm='AP192',order=routes._stable_top(ap,K)))
    stored['anchors'].append(dict(arm='A2_block_16',order=routes._trajectory(gram,d,scores['mid'],k=K)[0]))
    residual=F(1)-sim
    for kind,layer,lam,mode in itertools.product(DLEVELS,ALEVELS,LAMBDA,MODES):
        def pick(c,b):
            return cross._trajectory(gram,d,a,scores[layer],lam=lam,beta=cross._beta_schedule(mode,b),
                                     residual_distance=residual if kind=='res' else None,c=c,residual_sim=sim)
        zero=pick('base',0.)[0]
        if kind=='base' and layer=='base' and lam==4.:
            require(np.array_equal(zero,st),'zero consistency')
        for b in BETA:
            out={c:pick(c,b) for c in CLEVELS}
            if not b:
                require(all(np.array_equal(zero,order) for order,trace in out.values()),'zero coverage effect')
            elif b==BETA[-1]:
                require(np.array_equal(out['base'][0],out['rank'][0]),'extreme must match')
            fields=dict(d=kind,a=layer,weight=lam,mode=mode,level=b)
            for c,(order,trace) in out.items():
                fields[c+'_sum_min']=trace['sum_min']
                fields.update(compare(c+'_vs_off',order,zero))
            for c,v in itertools.combinations(CLEVELS,2):
                fields.update(compare(c+'_vs_'+v,out[c][0],out[v][0]))
            stored['cross'].append(fields)


@torch.inference_mode()
def product(job,stamp):
    ds,cat,items,smoke=job
    start=time.process_time()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    loc,sha=bank_source(ds,cat,stamp)
    refs=cohort(ds,'cal')[0][cat]
    meta=load(loc/'bank.json')
    require(hashfile(loc/'bank.json')==sha and hashfile(loc/'bank.safetensors')==meta['sha256']
            and meta['keyset']==keyset(refs) and meta['protocol']==stamp,'geometry bank')
    bank=load_file(str(loc/'bank.safetensors'),device='cpu')
    require(all(tensor_hash(bank[k])==meta['tensors'][k]['sha'] for k in ('merger','layer16')),'bank tensors')
    unit=normalize(bank['merger']).reshape(len(refs),N,-1)
    patch=normalize(bank['layer16']).view(len(refs),2304,-1)
    del bank
    tables=defaultdict(list)
    for i,ref in enumerate(items):
        item=read_row(ref)
        require(item['id']==refs[i]['id'] and item['image']==refs[i]['sha256']
                and item['excluded']==i and item['library']==meta['sha256']
                and item['membership']==keyset(refs[:i]+refs[i+1:]),'normal alignment')
        x=unit[i]
        others=torch.cat((unit[:i],unit[i+1:])).view(-1,x.shape[1])
        gram,d,a=routes._image_scores(x@x.T,unpack(item['maps']['a0']))
        closest,idx=torch.sort(1.-(x@others.T).clamp_(-1,1),dim=1,stable=True)
        require(np.max(np.abs(closest[:,0].numpy()-a))<1.e-4,'CPU index error')
        center=torch.zeros_like(x)
        for j in range(10):
            center.add_(others.index_select(0,idx[:,j]))
        center.div_(10)
        _,sim,_=cross._residual_profile(x,others,idx,need_sim=True)
        del closest,idx
        st=routes._trajectory(gram,d,a,k=K)[0]
        stored=defaultdict(list)
        tails(x,center,gram,d,a,st,sim,stored)
        if i<4:
            first=int(i==0)
            require(item['template']==refs[first]['id'],'wrong first image')
            template=(patch[i]@patch[first].T).reshape(N,4,2304).amax((1,2)).clamp_(-1,1).numpy()
            crossed(gram,d,a,unpack(item['maps']['a2_block16']),template,sim,st,stored)
        for row in stored['anchors']:
            order=row.pop('order')
            row.update(difference(order,np.asarray(item['outputs'][row['arm']]['selection_order'])))
        for key,rows in stored.items():
            tables[key].extend(dict(dataset=ds,category=cat,image=i,**r) for r in rows)
        if i in (0,3,15):
            print('at',ds,cat,i+1,time.process_time()-start,flush=True)
    return dict(tables),time.process_time()-start


AXES={'scan':('axis','level'),'anchors':('arm',),'bounds':(),'support':(),
      'cross':('d','a','weight','mode','level')}


def public(records,table,collapse=False):
    by=defaultdict(list)
    for r in records:
        keys=AXES[table][3:] if collapse else AXES[table]
        cells=tuple(r[k] for k in keys)
        pairs=[('ALL','ALL'),(r['dataset'],'ALL')]
        if table!='cross' or collapse:
            pairs.append((r['dataset'],r['category']))
        for ds,cat in pairs:
            by[(ds,cat,*cells)].append(r)
    for signature,rows in by.items():
        result=dict(zip(('dataset','category',*keys),signature,strict=True))
        result['images']=len(rows)//(len(DLEVELS)*len(ALEVELS)*len(LAMBDA)) if collapse else len(rows)
        result['comparisons']=len(rows)
        for field in records[0]:
            if field in AXES[table] or field in ('dataset','category','image'):
                continue
            if table=='cross' and field.endswith('first_different_step'):
                continue
            data=np.asarray([r[field] for r in rows if r[field] is not None],float)
            result[field+'_mean']=float(data.mean()) if len(data) else None
            if table!='cross':
                result[field+'_n']=len(data)
                if field in ('local_bound','base_min','raw_min','lost_positive') or field.endswith('different_cells'):
                    for q,stat in zip(('min','p10','p50','p90','max'),np.quantile(data,[0,.1,.5,.9,1])
                                      if len(data) else [None]*5,strict=True):
                        result[field+'_'+q]=stat
        yield result


def run(smoke,workers,verify):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and 1<=workers<=10 and not (verify and smoke),'CPU')
    begin,cpu=time.time(),time.process_time()
    torch.set_num_threads(1)
    archive=install()
    frozen=check_frozen()
    src=run_dir(NORMAL)
    receipt=load(src/'accepted.json')
    index=load(src/'index.json')
    require(receipt['run']==src.name and receipt['index_sha256']==hashfile(src/'index.json')
            and receipt['images']==len(index)==876,'normal split')
    jobs=[]
    for ds in DS:
        for cat,refs in sorted(cohort(ds,'cal')[0].items()):
            items=[index[f'{ds}/{cat}/{i}'] for i in range(1 if smoke else len(refs))]
            jobs.append((ds,cat,items,smoke))
            if smoke:
                break
    files=('ENDPOINTS.md','end_paths.py','test_end_paths.py','weight_path.py','limit_path.py',
           'geometry.py','../cross_routes.cpp','../cross_routes.py','../../routes.py','../../routes.cpp',
           '../../features6.py','../../penalty6.py','../../analysis6.py','../../contract6.py')
    def spec():
        return dict(archive=archive,grid=frozen,normal=hashfile(src/'accepted.json'),
                    index=hashfile(src/'index.json'),files={k:hashfile(DIR/k) for k in files},
                    kernel=hashfile(routes.prepare_kernel()),cross_kernel=hashfile(cross.prepare_kernel()),
                    numpy=np.__version__,torch=str(torch.__version__),threads=1)
    config=spec()
    if not smoke:
        parents=[run_dir('banks').name,src.name]
        folder=run_dir(NAME) if verify else allocate(NAME,parents,design=config)
        info=load(folder/'config.json')
        require(info['scope']['design']==config and info['parents']==parents,'design')
    tables=defaultdict(list)
    worker=0.
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork')) as pool:
        for out,seconds in pool.map(partial(product,stamp=archive),jobs,chunksize=1):
            worker+=seconds
            for k,rows in out.items():
                tables[k]+=rows
            print('progress',len(tables['bounds']),round(time.time()-begin,3),round(worker,3),flush=True)
    total,small=(3,3) if smoke else (876,112)
    require(len(tables['bounds'])==total and len(tables['support'])==small
        and len(tables['scan'])==total*(len(GAIN)+len(SHAPE)+len(COUNTS))
        and len(tables['anchors'])==3*total+2*small
        and len(tables['cross'])==small*len(DLEVELS)*len(ALEVELS)*len(LAMBDA)*len(MODES)*len(BETA)
        and config==spec() and frozen==check_frozen(),'incomplete scan')
    raw,summary={},{}
    for k in AXES:
        results=list(public(tables[k],k))
        if smoke:
            print('preview',k,len(tables[k]),len(results),flush=True)
        else:
            raw[k]=checked_csv(folder/(k+'.csv'),tables[k],verify)
            summary[k]=checked_csv(DIR/'results'/('tails_'+k+'.csv'),results,verify)
    categories=list(public(tables['cross'],'cross',True))
    require(len(categories)==(7 if smoke else 32)*len(BETA)*len(MODES),'missing products')
    if not smoke:
        summary['category']=checked_csv(DIR/'results/tails_category.csv',categories,verify)
        record=dict(scope=config,raw=raw,public=summary,run=folder.name)
        path=folder/'accepted.json'
        if not verify and not path.exists():
            put(path,dict(**record,sealed=time.time()))
        require({k:v for k,v in load(path).items() if k!='sealed'}==record,'receipt changed')
        print('verified' if verify else 'accepted',folder.name,digest(record),flush=True)
    print('wall',time.time()-begin,'worker_cpu',worker,'parent_cpu',time.process_time()-cpu,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--workers',type=int,default=6)
    args=ap.parse_args()
    run(args.smoke,args.workers,args.verify)
