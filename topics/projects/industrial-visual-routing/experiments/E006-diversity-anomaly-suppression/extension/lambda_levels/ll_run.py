"""P29b. Replay the complete successful lambda staircase, neighbours and all midpoint policies."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import permutations,product
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'three_actions'))
import tri_replay as tri
from tri_replay import (ts,DS,V,M,K,REF,ROLES,TOL,p,s,run_dir,require,load,digest,keyset,hashfile,install,prior,
                         AUTH,allocate,RAW,METRICS,REPS,SEED,checked_csv,cd)
from tri_data import R,csv_rows
from common6 import cohort

ROOT=R/'extension/lambda_levels'
OUT=HERE/'results'
SOURCE=tri.OUT/'panorama'
FILES=('PLAN.md','ll_run.py','test_ll.py','../three_actions/tri_publish.py','../three_actions/tri_collect.py',
       '../three_actions/tri_select.py','../three_actions/tri_replay.py','../concentration/cp_frequency.py',
       '../concentration/cp_replay.py','../draw_run.py','../route_statistics.py','../../statistics6.py',
       '../../stats_bootstrap6.py','../operations/control.py','../authority.py')
FOCUS=10173
SWAP=10055
TRIPLE=('X_RO_2_FO','X_RO_4_FO','X_RO_8_FO')
CODES=('CP30','CP31','CP34','CP35')
RULE='spare_iso_omit'
PERM=list(permutations(TRIPLE))
ORDER=list(product(TRIPLE,repeat=3))


def tag(d):
    return 'lambda-levels-paired-'+d


def source(d):
    return 'lambda-levels-raw-'+d


def encode(names):
    return ''.join(str(2**(TRIPLE.index(k)+1))for k in names)


def config():
    return dict(stamp=tri.check('complete'),scope=AUTH,
        sweep=hashfile(run_dir(tri.TAG)/'accepted.json'),summary=hashfile(tri.ROOT/'panorama/accepted.json'),
        panels=hashfile(tri.ROOT/'panels/accepted.json'),files={k:hashfile(HERE/k)for k in FILES},
        normal=hashfile(run_dir(s.NORMAL)/'accepted.json'),parents={d:hashfile(run_dir(prior.prior(d))/'accepted.json')for d in DS},
        codes=list(CODES),main=FOCUS,duplicate=SWAP,endpoints=list(TRIPLE),layout=list(ROLES),
        draws=REPS,seed=SEED,columns=list(METRICS),products=list(RAW),order=[list(x)for x in ts.ORDER])


def anchors():
    meta=load(tri.ROOT/'panorama/accepted.json')
    require(meta['panel']==hashfile(tri.ROOT/'panels/accepted.json'),'panels')
    where=defaultdict(dict)
    for key,doc in meta['tables'].items():
        path=SOURCE/(key+'.csv')
        require(hashfile(path)==doc['sha256'],'signed panorama')
        if not key.startswith('complete/'):
            continue
        for row in csv_rows(path):
            j=int(row['row'])
            if j in (FOCUS,SWAP):
                cell=row['cell']
                require(row['side']==ts.td.LABEL[int(j==SWAP)] and cell not in where[j],'no extra spans')
                where[j][cell]=(int(row['first']),int(row['last']))
    require(set(where[FOCUS])=={'H05-'+k for k in CODES} and where[FOCUS]==where[SWAP]and
            sum(b+1-a for a,b in where[FOCUS].values())==929 and ts.TRIPLES[FOCUS]==TRIPLE and
            ts.TRIPLES[SWAP]==(TRIPLE[0],TRIPLE[2],TRIPLE[1]),'two nominal descriptions')
    return where[FOCUS]


def pieces():
    stamp=tri.run.check()
    base,meta,rec=ts.read_parent(stamp,'complete')
    slots=anchors()
    rows=[]
    extra=[]
    proofs={}
    expected=defaultdict(list)
    for code in CODES:
        key='H05-'+code
        lo,hi=slots[key]
        fold,h,axis,cell=ts.axes(base,stamp,key,rec)
        def read(j,side):
            a,b=ts.CHUNKS[ts.index(j)]
            entry,w=ts.receipt_for(fold,stamp,a,b,h,cell)
            proofs[key+'/'+str(a)]=w
            line=j-a+side*(b-a)
            f=ts.open_piece(fold,a,entry)
            spans=f['spans']
            require(np.count_nonzero(np.all(spans==[line,ts.PAN.index(RULE),lo,hi],axis=1))==1,'original interval')
            picks=[]
            middle=(axis['joint'][lo-1]+axis['joint'][hi])/2
            center=np.searchsorted(axis['joint'],middle)
            for pos in range(lo-2,hi+3):
                r=ts.materialize(key,axis,spans,line,j,side,pos,pos,'grid')
                r['scope']='inside' if lo<=pos<=hi else 'neighbour'
                r['offset']=pos-lo if pos<lo else pos-hi if pos>hi else 0
                r['center']=int(pos==center)
                r['begin'],r['end']=lo,hi
                r['midpoint']=float(middle)
                require(r[RULE]==int(lo<=pos<=hi)and r['state']==pos,'threshold')
                if pos==center:
                    r['t']=float(middle)
                picks.append((line,r))
            values=ts.expected(axis,f,picks)
            f.close()
            return [r for _,r in picks],values
        site,v=read(FOCUS,0)
        duplicate,w=read(SWAP,1)
        for d in DS:
            require(np.array_equal(v[d][:,:7],w[d][:,:7])and
                    np.allclose(v[d][:,7:],w[d][:,7:],rtol=0,atol=TOL),'reciprocal label')
            expected[d].append(v[d])
        for r,u in zip(site,duplicate,strict=True):
            require(r['U']==u['B']and r['B']==u['U']and r['t']==u['t'],'reversal')
            rows.append(dict(case=f'LL{len(rows)+1:04d}',**r))
            if r['center']:
                for a,b,c in PERM[1:]:
                    extra.append(dict(rows[-1],scope='midpoint',case='LM'+code[2:]+'-'+encode((a,b,c)),
                              row='',trial='',low=a,upper=b,other=c,**{k:''for k in ts.PARTS}))
    require(len(rows)==945 and len(extra)==20,'all positions')
    return rows+extra,{d:np.vstack(v)for d,v in expected.items()},proofs,meta


def aliases(rows,table):
    dest={}
    indices={k:ts.IDS[k]for k in TRIPLE}
    reverse={v:k for k,v in indices.items()}
    for r,v in zip(rows,table,strict=True):
        if r['center']:
            for role,names in ts.roles(r).items():
                if role=='Bm':
                    continue
                pattern=encode(tuple(reverse[n]for n in names))
                key=r['cell'],pattern
                value=int(v[role])
                require(dest.setdefault(key,value)==value,'matching policy')
    require(len(dest)==108,'all 27 at each center')
    return [dict(cell='H05-'+c,pattern=encode(t),column=dest['H05-'+c,encode(t)],
              outside=t[0],concentrated=t[1],diffuse=t[2],distinct=len(set(t)))for c in CODES for t in ORDER]


def profile(verify):
    design=config()
    rows,expected,parts,meta=pieces()
    cols,ix,bank=ts.assign(rows,meta)
    policies=aliases(rows,ix)
    tables={k:checked_csv(OUT/(k+'.csv'),u,verify)for k,u in (
       ('cases',rows),('columns',cols),('aliases',ix),('policies',policies))}
    proof=p.compress(ROOT/'paths.npz',dict(**bank,**expected),verify)
    doc=dict(**design,parts=parts,tables=tables,paths=proof)
    s.rs.fixed(ROOT/'accepted.json',dict(design=doc,signature=digest(doc)),verify)
    require(design==config(),'inputs unchanged')
    print('profile',verify,len(rows),len(cols),digest(doc),flush=True)


def check():
    rec=load(ROOT/'accepted.json')
    doc=rec['design']
    require(digest(doc)==rec['signature']and config()=={k:v for k,v in doc.items()if k not in ('parts','tables','paths')},
         'P29b signed inputs')
    require(all(hashfile(OUT/(k+'.csv'))==v['sha256']for k,v in doc['tables'].items())and
        hashfile(ROOT/'paths.npz')==doc['paths'],'P29b paths')
    return rec['signature']


def inputs():
    rows,cols,labels=[csv_rows(OUT/(k+'.csv'))for k in ('cases','columns','aliases')]
    idx={k:np.array([int(r[k])for r in labels])for k in ROLES}
    names=tuple(r['arm']for r in cols)
    require(names[:24]==REF and len(set(names))==len(cols) and len(labels)==len(rows)==965
         and np.all(np.stack(list(idx.values()))>=0),'alias alignment')
    return rows,cols,names,idx


def reads(d,items):
    rows,cols,names,ix=items
    with np.load(ROOT/'paths.npz',allow_pickle=False)as f:
        bank={k:f[k]for k in ('branches','stops','instructions')}
        expected=f[d]
    lib=s.library()
    with np.load(run_dir(cd.TAG)/'inputs.npz',allow_pickle=False)as f:
        cal,test=[tri.assemble(d,ph,items,lib,bank,f) for ph in ts.PHASES]
    cuts,v=prior.metrics(d,names,cols,cal,test)
    tri.exact(d,v,test[1])
    quality=v['quality'][ix['W'][:945]]
    require(np.array_equal(quality[:,:7],expected[:,:7]) and np.allclose(quality[:,7:],expected[:,7:],rtol=0,atol=TOL),
            'scores match original sweep')
    require(np.array_equal(quality[:,:3].astype(np.int64),quality[:,:3]),'counts')
    print('assembled',d,len(cols),quality.shape,int(v['full'][ix['W'][:945]].sum()),flush=True)
    return cal,test,cuts,v


def reconcile(items,obs):
    rows,cols,names,ix=items
    orig=(rows[:945],cols,names,{k:v[:945]for k,v in ix.items()})
    tri.reconcile(orig,obs)
    require(sum(int(r['spare_iso_omit'])for r in orig[0])==929,'complete interval')


def process(d,workers,verify):
    stamp=check()
    items=inputs()
    names=items[2]
    cal,test,cuts,v=reads(d,items)
    base=run_dir(source(d)) if verify else allocate(source(d),[run_dir(k).name for k in (
        tri.TAG,cd.TAG,prior.prior(d))],stamp=stamp,dataset=d)
    proof=p.compress(base/'readout.npz',dict(**v,test=test[1],cal=cal[1]),verify)
    rec=dict(stamp=stamp,cal=keyset(cal[0]),test=keyset(test[0]),columns=list(names),dataset=d,
             config=hashfile(base/'config.json'),archive=proof,thresholds=cuts.digest,products=sorted(cuts.cuts),run=base.name)
    s.rs.fixed(base/'accepted.json',rec,verify)
    prior.registered(tag(d),d,names,cal,test,cuts,stamp,[source(d)],workers,verify)
    draws,_,cats=s.rs.read_draws(tag(d),d,names,stamp,[source(d)])
    parent=prior.prior(d)
    old=load(run_dir(parent)/'accepted.json')['config']
    ref,_,products=s.rs.read_draws(parent,d,old['arms'],old['stamp'],[prior.rep.source('complete',d)])
    obs=np.stack([draws[k][0]for k in METRICS],axis=1)
    require(cats==products==rec['products'] and all(np.array_equal(draws[k][:,:24],ref[k][:,:24])for k in METRICS)
         and np.allclose(obs,v['quality'][:,[0,1,2,7,8,9]],atol=TOL,rtol=0) and check()==stamp,'paired alignment')
    print('accepted',d,verify,stamp,flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('action',choices=('profile','recheck',*DS))
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--verify',action='store_true')
    options=ap.parse_args()
    install()
    if options.action=='profile':
        profile(options.verify)
    elif options.action=='recheck':
        stamp=check()
        items=inputs()
        reconcile(items,{d:reads(d,items)[3]for d in DS})
        print('replay',stamp,flush=True)
    else:
        process(options.action,options.workers,options.verify)
