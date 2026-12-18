"""P60 paired perturbations against all 24 references and the common six statics."""
from argparse import ArgumentParser
import fcntl
import os
import time
import numpy as np

import me_data as q
from me_data import (HERE,ROOT,TAG,DS,END,ix,replay,draw,fixed,load,hashfile,digest,run_dir,
                     require,R,HISTORICAL,CONTEXTS,RULES,REPS,SEED,MODES,FORMAT)

BOOT=replay.boot
BATCH=256
LOCK=ROOT/'protocol.json'


def spec():
    previous={}
    for d in DS:
        previous[d]=dict(common=hashfile(fixed.folder('P56',d)/'accepted.json'),
             index=hashfile(run_dir(ix.tag(d))/'accepted.json'),joint=hashfile(run_dir(replay.joint.tag(d))/'accepted.json'),
             references=hashfile(run_dir('tri-frontier-paired-'+d)/'accepted.json'))
    return dict(authorization=q.AUTH,contexts=[list(x)for x in CONTEXTS],
          rules=list(RULES),columns=list(FORMAT),modes=list(MODES),shuffle_seed=SEED,shuffles=REPS,
          draws=draw.REPS,seed=draw.SEED,numpy=np.__version__,fixed=list(ix.STATIC),reference=list(ix.REF),
          parent=ix.check(),archives=previous,alarms=BOOT.alerts.prepare(),ap=BOOT.precision.signature(),
          code={k:hashfile(HERE/k)for k in ('me_data.py','me_run.py','test_me.py','PLAN.md',
              '../operations/action_statics.py','../operations/axis_draw.py','../operations/axis_fold.py',
              '../policy_range/pr_index.py','../policy_range/pr_replay.py')})


def seal(verify):
    current=spec()
    draw.fixed(LOCK,dict(stamp=digest(current),spec=current),verify)
    print('sealed',digest(current))


def check():
    saved=load(LOCK)
    require(digest(saved['spec'])==saved['stamp']==digest(spec()),'P60 protocol')
    return saved['stamp']


def compute(part,codes,weights,ksdd):
    raw=np.ascontiguousarray(codes)
    key=raw.view('V'+str(raw.strides[0])).ravel()
    _,first,inv=np.unique(key,return_index=True,return_inverse=True)
    if ksdd:
        data=BOOT.precision.compute(part,raw[first],weights[1])
    else:
        data=BOOT.alerts.compute(part,raw[first],weights)
    require(len(data)==len(first) and np.isfinite(data).all(),'finite exact evaluations')
    return data,inv.reshape(-1)


def summarize(tables,ids,den,controls):
    out=np.zeros((ids.shape[1],len(FORMAT)),np.float64)
    masks=np.zeros((len(out),2,250),np.uint8)
    for a in range(0,len(out),BATCH):
        sl=slice(a,a+BATCH)
        values=fixed.pool(tables,ids[:,sl],den)
        if len(values)>1:
            out[sl,:3]=np.column_stack([x[:,0]for x in values])
        else:
            out[sl,3]=values[0][:,0]
        for j,ref in enumerate(controls):
            ok=draw.compare(values,ref)
            out[sl,4+j]=ok[:,0]
            out[sl,6+j]=ok[:,1:].sum(1)
            masks[sl,j]=np.packbits(ok[:,1:],axis=1)
    require(np.all((masks[:,1]&masks[:,0])==masks[:,1]) and (out[:,4]>=out[:,5]).all()and
            np.array_equal(np.unpackbits(masks,axis=2).sum(2),out[:,6:]),'paired intersection')
    return out,masks


def prepare(d):
    grid,parts,risk,cp,choices=q.grid_context(d)
    steps=draw.state_order(parts)
    weights=[BOOT.alerts.weights(part,key)for part,key in zip(parts,steps,strict=True)]
    den=np.stack([v[3]for v in weights])
    labels=[*range(24),*ix.STATIC_COLUMNS]
    ct=[compute(part,part.reps[labels],w,d==q.u.K)for part,w in zip(parts,weights,strict=True)]
    ref=fixed.pool([a[0]for a in ct],np.stack([a[1]for a in ct]),den)
    old=draw.reference(d,ix.REF)
    for v,k in zip(ref,(4,)if d==q.u.K else(0,1,3),strict=True):
        require(np.array_equal(v[:24],old[k].T),'constant references')
    baselines=[draw.extrema(ref,np.arange(n))for n in (24,30)]
    coords=q.point_ids(d,grid)
    require(len(coords)==62,'62 fully supported P56 points')
    _,si=ix.read_index(d,('slots',))
    _,y=replay.joint.read(d,('mask',))
    _,z=fixed.read('P56',d,('bits','observed'),modules=(ix,replay))
    prev={}
    for (g,rule),(p,c,r)in coords.items():
        slot=si['slots'][p]
        prev[g,rule]=(p,c,r,np.stack([y['mask'][slot],z['bits'][slot]]),z['observed'][slot])
    return parts,risk,cp,choices,weights,den,baselines,prev


def evaluate(d,g,bank,reps=REPS):
    parts,risk,cp,choices,weights,den,controls,prior=bank
    tables=[]
    counts=[]
    maps=[]
    details=[]
    restores=[]
    n=len(q.labels(reps))
    for i,(part,w)in enumerate(zip(parts,weights,strict=True)):
        rows,sub,loc,stats,metadata=q.design(d,g,i,part,risk,cp,choices,reps)
        all_rows=np.vstack([rows,sub])
        data,index=compute(part,all_rows,w,d==q.u.K)
        tables.append(data)
        maps.append(index[:n])
        restores.append((loc,index[n:]))
        counts.append(stats)
        details.append(dict(**metadata,unique=len(data),codes=q.sha(all_rows.tobytes()),
                     draws=q.sha(memoryview(data).cast('B'))))
    hits=np.vstack([v for v,_ in restores])
    idx=np.stack(maps)
    ragged=idx[:,hits[:,0]].copy()
    for i,(loc,when)in enumerate(restores):
        select=hits[:,1]==i
        require(np.array_equal(hits[select],loc),'individual order')
        ragged[i,select]=when
    main,bits=summarize(tables,idx,den,controls)
    individual,ibits=summarize(tables,ragged,den,controls)
    none=hits[:,4]==0
    require(np.array_equal(individual[none],main[hits[none,0]])and
            np.array_equal(ibits[none],bits[hits[none,0]]),'equivalent observation')
    if d==q.u.K:
        cal=hits[:,3]==1
        require(np.array_equal(ibits[cal],bits[hits[cal,0]]),'AP excludes calibration')
    align={}
    for name in HISTORICAL:
        if (g,name)not in prior:continue
        i=q.real_index(reps)[name]
        p,c,r,m,o=prior[g,name]
        observed=main[i]
        require(np.array_equal(bits[i],m)and bool(observed[4])and observed[5]==o,
                'P56 draw alignment '+name)
        if d==q.u.K:
            require(abs(observed[3]-r[1])<1e-14,'KSDD2 observed AP')
        else:
            require(np.array_equal(observed[:2],c[:2]) and abs(observed[2]-r[0])<1e-14,
                    'observed alarms')
        align[name]=p
    return dict(main=main,bits=bits,individual=individual,individual_bits=ibits,
                loc=hits,selection=np.stack(counts)),dict(products=details,prior=align,
                      positions=n,restores=len(hits),changed=int(hits[:,4].sum()))


def process(d,verify,pilot=False):
    if pilot:
        spec()
    else:
        stamp=check()
        path=q.allocate(TAG+'-'+d,parents=(run_dir(q.u.TAG).name,),protocol=stamp,dataset=d)
        if time.time()>=END:
            require((path/'00/accepted.json').is_file() and load(path/'00/accepted.json')['sealed']<END,
                    'prior execution')
    begin=time.time()
    bank=prepare(d)
    files={}
    for g in range(1 if pilot else len(CONTEXTS)):
        result,details=evaluate(d,g,bank,3 if pilot else REPS)
        if not pilot:
            folder=path/f'{g:02}'
            proof=draw.publish(folder,result,verify)
            draw.fixed(folder/'accepted.json',dict(dataset=d,protocol=stamp,context=g,
                       files=proof,**details),verify)
            files[str(g)]=hashfile(folder/'accepted.json')
        print(d,g,details['positions'],details['restores'],details['changed'],
              len(details['prior']),round(time.time()-begin,1),flush=True)
    if not pilot:
        draw.fixed(path/'accepted.json',dict(dataset=d,protocol=stamp,config=hashfile(path/'config.json'),
            run=path.name,blocks=files),verify)
        print('accepted P60',d,verify,digest(files))


def read(d,g,stamp):
    path=run_dir(TAG+'-'+d)
    accepted=load(path/'accepted.json')
    folder=path/f'{g:02}'
    rec=load(folder/'accepted.json')
    require(accepted['config']==hashfile(path/'config.json')and accepted['run']==path.name and
            accepted['dataset']==rec['dataset']==d and rec['context']==g and
            accepted['protocol']==rec['protocol']==stamp and len(accepted['blocks'])==len(CONTEXTS) and
            accepted['blocks'][str(g)]==hashfile(folder/'accepted.json'),'P60 signed data')
    return rec,draw.reopen(folder,rec['files'])


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('command',choices=['seal','pilot',*DS])
    cli.add_argument('dataset',nargs='?',choices=DS)
    cli.add_argument('--verify',action='store_true')
    a=cli.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    ix.install()
    q.u.verify_archive()
    ROOT.mkdir(parents=True,exist_ok=True)
    name=a.dataset if a.command=='pilot'else a.command
    with (ROOT/(name+'.lock')).open('a')as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.command=='seal':seal(a.verify)
        else:process(name,a.verify,a.command=='pilot')
