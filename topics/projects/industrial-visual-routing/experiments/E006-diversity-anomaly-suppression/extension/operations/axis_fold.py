"""Lossless per-product index of the observed endpoints of every selected switch."""
from dataclasses import dataclass
from pathlib import Path
import sys
import importlib
import numpy as np

from common6 import require, hashfile, load, digest, run_dir, keyset
from statistics6 import _prepare

P=Path(__file__).resolve().parent
STUDIES={'P30':('risk_blend','rb'), 'P31':('risk_crossing','rg'), 'P32':('adaptive_coverage','arc')}
NREF=24


def binding(stage):
    folder,prefix=STUDIES[stage]
    sys.path.insert(0,str(P.parent/folder))
    ex=importlib.import_module(prefix+'_extract')
    t=ex.t
    require(len(t.REF)==NREF and len(set(t.REF))==NREF and
            t.HERE.resolve()==P.parent/folder,'study')
    if stage=='P30':
        labels=[(r['low'],r['high'],r['high'])for r in t.roster()]
    else:
        labels=[(r['low'],r['concentrated'],r['diffuse'])for r in t.labels()]
    columns=tuple(dict.fromkeys((*t.REF,*(a for row in labels for a in row))))
    actions=np.asarray([[columns.index(k)for k in row]for row in labels],np.int32)
    require(len(columns)<65536 and actions.shape==(len(labels),3),'endpoint labels')
    return t,ex,columns,actions


def scores(t,d,columns):
    from cp_replay import read
    inputs=load(run_dir(t.TAG)/'inputs.json')
    prepared,order=[],[]
    for phase in ('cal','test'):
        samples,_,scores=read(d,phase)
        require(keyset(samples)==inputs['datasets'][d][phase] and set(columns)<=set(scores),'endpoint order')
        x=np.column_stack([scores[k]for k in columns])
        part=_prepare(d,phase,samples,x,columns,{})
        seq=sorted(range(len(samples)),key=lambda i:samples[i]['id'])
        require(np.array_equal(x[seq],part.scores),'ID sort')
        order.append(np.array(seq,dtype=np.int32)+(len(prepared[0].samples) if phase=='test'else 0))
        prepared.append(part)
    cal,test=prepared
    require(not (cal.ids&test.ids or cal.groups&test.groups)and
            list(cal.products)==list(test.products),'partitions')
    return cal,test,order


def fields(stage,d):
    req=['joint','line','state','drop_both','drop_fp',d+'_counts',d+'_rank','cal-'+d,'test-'+d]
    if d!='KSDD2':
        req.append(d+('_min' if stage=='P30' else '_minimum'))
    if stage!='P30':
        req.extend(ph+'-'+d+'-concentrated'for ph in ('cal','test'))
    return req


def concatenate(stage,d,row):
    a=['cal-'+d,'test-'+d]
    z=np.concatenate([row[k]for k in a])
    mask=(np.ones(len(z),bool)if stage=='P30'else np.concatenate([row[k+'-concentrated']for k in a]))
    require(mask.dtype==np.bool_ and len(z)==len(mask) and np.isfinite(z).all(),'local masks')
    return z,mask


def runs(line):
    cuts=np.r_[0,np.flatnonzero(line[1:]!=line[:-1])+1,len(line)]
    return [(int(line[a]),int(a),int(b))for a,b in zip(cuts[:-1],cuts[1:]) if a<b]


def canonical(values):
    """Encode each row's FP64 bit patterns by one representative endpoint per value."""
    n,m=values.shape
    dtype=np.uint8 if m<=256 else np.uint16
    reps=np.empty((n,m),dtype=dtype)
    for j,col in enumerate(values.view(np.uint64)):
        _,first,back=np.unique(col,return_index=True,return_inverse=True)
        reps[j]=first[back]
    require(np.array_equal(np.take_along_axis(values,reps,1).view(np.uint64),values.view(np.uint64)),
            'loss of precision')
    return np.ascontiguousarray(reps.T)


@dataclass
class Product:
    category: str
    seq: np.ndarray
    n: int
    values: np.ndarray
    reps: np.ndarray
    y: np.ndarray
    calgroups: list
    testgroups: list
    table: dict

    def register(self,x):
        return self.table.setdefault(x.tobytes(),len(self.table))

    def fold(self,z,mask,cuts,groups,actions,result):
        """Compress changes to this product only. A threshold at a tie switches the entire block."""
        risk=z[self.seq]
        side=mask[self.seq]
        ordered=np.sort(risk)
        local=np.searchsorted(ordered,cuts,side='left')
        for k,i,j in groups:
            lo,up,other=actions[k]
            split=np.where(side,self.reps[up],self.reps[other])
            idx=np.r_[i,i+1+np.flatnonzero(local[i+1:j]!=local[i:j-1])]
            stop=np.r_[idx[1:],j]
            target=np.where(risk[None,:]>=cuts[idx,None],split[None,:],self.reps[lo,None,:])
            out=[self.register(c)for c in target]
            result[i:j]=np.repeat(out,stop-idx)

    def codes(self):
        w=np.frombuffer(b''.join(self.table),self.reps.dtype).reshape(len(self.table),-1)
        require(w.shape[1]==len(self.seq),'signature width')
        return w

    def recover(self,codes):
        return self.values[np.arange(len(self.seq)),codes].T


def products(cal,test,order):
    result=[]
    for cat,ci in cal.products.items():
        ti=test.products[cat]
        seq=np.r_[order[0][ci],order[1][ti]]
        matrix=np.ascontiguousarray(np.vstack((cal.scores[ci],test.scores[ti])))
        result.append(Product(cat,seq,len(ci),matrix,canonical(matrix),test.labels[ti],
            [cal.samples[j]['group_id']for j in ci],[test.samples[j]['group_id']for j in ti],{}))
    require(np.array_equal(np.sort(np.concatenate([x.seq for x in result])),
            np.arange(len(cal.samples)+len(test.samples))),'exact product cover')
    return result


def make_index(stage,t,d,actions,grid,read,parts):
    total=sum(int(grid[k]['states'])for k in grid)
    index=np.full((len(parts),NREF+total),np.iinfo(np.uint32).max,dtype=np.uint32)
    for j,part in enumerate(parts):
        index[j,:NREF]=[part.register(x) for x in part.reps[:NREF]]
    loc=np.empty((total,5),np.int32)
    expected=np.empty((total,13),np.float64)
    least=np.empty((total,3 if d!=t.K else 0),np.float64)
    used=0
    for j,key in enumerate(t.NAMES):
        if key not in grid or not grid[key]['states']:
            continue
        x=read(key,fields(stage,d))
        line,state=x['line'],x['state']
        end=used+len(line)
        position=slice(used,end)
        require(grid[key]['states']==len(line)==len(state),'point count')
        loc[position]=np.stack((np.full(len(line),j),line,state,x['drop_fp'],x['drop_both']),1)
        expected[position]=np.column_stack((x[d+'_counts'],x[d+'_rank']))
        if d!=t.K:
            least[position]=x[d+('_min' if stage=='P30'else '_minimum')]
        risk,side=concatenate(stage,d,x)
        cuts=x['joint'][state]
        groups=runs(line)
        require(len(risk)==sum(len(obj.seq)for obj in parts) and
            all(np.all(cuts[a+1:b]>cuts[a:b-1])for _,a,b in groups),'sorted risk')
        for k,part in enumerate(parts):
            part.fold(risk,side,cuts,groups,actions,index[k,NREF+used:NREF+end])
        used=end
        if j%50==0:
            print('index',d,key,used,[len(part.table)for part in parts],flush=True)
    require(used==total and all(int(idx.max())<len(part.table)for idx,part in
            zip(index,parts,strict=True))and np.isfinite(expected).all()and np.isfinite(least).all(),'fold completeness')
    return index,loc,expected,least


def reduce_columns(index):
    # Full equality of product-by-product, calibration-and-test, exact score IDs.
    packed=np.ascontiguousarray(index.T)
    keys=packed.view(np.dtype((np.void,packed.dtype.itemsize*packed.shape[1]))).reshape(-1)
    _,first,inverse=np.unique(keys,return_index=True,return_inverse=True)
    order=np.argsort(first)
    owners=first[order]
    slots=np.argsort(order)[inverse]
    require(np.array_equal(packed[owners][slots],packed),'full product equality')
    return owners,slots.astype(np.uint32)
