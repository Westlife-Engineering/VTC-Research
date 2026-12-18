"""P29c: merge only bit-identical calibration/test score vectors for the paired bootstrap."""
from argparse import ArgumentParser
from hashlib import sha256

import numpy as np

import tf_profile as fp
from tf_profile import ex,td,ts,DS,V,M,K,HERE,ROOT,OUT,REF,TOL,require,load,hashfile,run_dir,sha
import tri_replay as tri
from tri_replay import s,p,prior,install,keyset,RAW,METRICS,REPS,SEED,allocate,AUTH,cd

FILES=('tf_replay.py','test_tf_replay.py','tf_profile.py','REPLAY.md','../three_actions/tri_replay.py',
       '../concentration/cp_frequency.py','../concentration/cp_replay.py','../gate_limits/rebuild.py',
       '../risk_panorama/rp_sample.py','../draw_run.py','../route_statistics.py','../conditional/resample.py',
       '../../statistics6.py','../../stats_bootstrap6.py','../operations/control.py','../authority.py')
DEST=ROOT/'scores'
PARENT=td.TAG


def tag(d):
    return 'tri-frontier-paired-'+d


def source(d):
    return 'tri-frontier-raw-'+d


def version():
    return dict(files={k:hashfile(HERE/k)for k in FILES},authorization=AUTH,arm_ids=list(REF),
       selection=hashfile(fp.DEST/'accepted.json'),profile=fp.check()['stamp'],seed=SEED,replicates=REPS,
       columns=list(METRICS),summary=list(RAW),reference={d:hashfile(run_dir(prior.prior(d))/'accepted.json')for d in DS})


def open_design():
    data=version()
    return data,td.digest(data)


def phase(d,ph,rows,bank):
    query,_,scores=prior.read(d,ph)
    key=ph+'-'+d
    meta=load(run_dir(PARENT)/'inputs.json')
    require(meta['order'][key]==keyset(query) and set(ts.UNION)<=set(scores),'archived columns')
    all_scores=np.stack([scores[a] for a in ts.UNION])
    a,b=np.r_[0,bank['stops']][ts.ORDER.index((ph,d)):ts.ORDER.index((ph,d))+2]
    routes=bank['instructions'][:,a:b]
    require(routes.shape==(len(bank['unique']),len(query)),'observed route positions')
    targets=all_scores[routes,np.arange(len(query))]
    with np.load(run_dir(cd.TAG)/'inputs.npz',allow_pickle=False)as f:
        trigger=f[key+'-trigger']
        values=f[key+'-values']
    for j,i in enumerate(bank['unique']):
        r=rows[i]
        name,code=r['cell'].split('-')
        h=trigger[td.NAMES.index(name)]
        above=values[:,td.cm.NAMES.index(code)]>=float(r['t'])
        use=(above if r['side']==td.LABEL[0]else ~above)
        low,u,b=(r[k]for k in ('low','upper','other'))
        expected=np.where(h,np.where(use,scores[u],scores[b]),scores[low])
        require(np.array_equal(targets[j],expected),'direct gate assembly')
    ref=np.stack([scores[k]for k in REF])
    require(np.isfinite(targets).all()and ref.shape==(24,len(query)),'baseline')
    return query,np.vstack((ref,targets))


def coalesce(cal,test):
    require(len(cal)==len(test) and len(cal)>=len(REF) and cal.flags.c_contiguous and test.flags.c_contiguous,
            'row geometry')
    owners=list(range(len(REF)))
    columns=[]
    hashes=[]
    seen={}
    for i in range(len(cal)):
        a=memoryview(cal[i]).cast('B')
        b=memoryview(test[i]).cast('B')
        z=sha256(a)
        z.update(b)
        h=z.hexdigest()
        if i<len(REF):
            hashes.append(h)
            continue
        if h not in seen:
            seen[h]=len(owners)
            owners.append(i)
            hashes.append(h)
        j=seen[h]
        if owners[j]!=i:
            require(memoryview(cal[owners[j]]).cast('B')==a and memoryview(test[owners[j]]).cast('B')==b,
                    'score digest collision')
        columns.append(j)
    return np.array(owners,np.int32),np.asarray(columns,np.int32),hashes


def reconstruct(d):
    rec=fp.check()
    rows=fp.table('selections',rec['design']['tables'])
    with np.load(fp.DEST/'paths.npz',allow_pickle=False)as f:
        bank={k:f[k]for k in ('instructions','stops','unique','mapping')}
        expected=f[d]
        minimum=f[d+'_min']if d!=K else None
    q,cal=phase(d,'cal',rows,bank)
    x,test=phase(d,'test',rows,bank)
    owners,indices,signatures=coalesce(cal,test)
    slots=indices[bank['mapping']]
    pick=bank['unique'][owners[len(REF):]-len(REF)]
    names=(*REF,*(rows[i]['case']for i in pick))
    require(len(owners)==len(set(names)) and len(rows)==len(slots) and
        np.array_equal(slots[pick],np.arange(24,len(names))),'column naming')
    caldata=(q,np.ascontiguousarray(cal[owners].T))
    testdata=(x,np.ascontiguousarray(test[owners].T))
    print('coalesced',d,len(rows),len(indices),'to',len(owners),'including controls',flush=True)
    del cal,test,bank
    cols=[dict(arm=k,mode='W',signature=signature)for k,signature in zip(names,signatures,strict=True)]
    cuts,v=prior.metrics(d,names,cols,caldata,testdata)
    tri.exact(d,v,testdata[1])
    quality=v['quality'][slots]
    require(np.array_equal(quality[:,:7],expected[:,:7]) and
            np.allclose(quality[:,7:],expected[:,7:],rtol=0,atol=ex.DUPLICATE_TOL)
            and v['full'][slots].all(),'full independent readout')
    if d!=K:
        actual=v['omissions'][slots].min(1)
        require(np.array_equal(actual[:,:2],minimum[:,:2])and
            np.allclose(actual[:,2],minimum[:,2],rtol=0,atol=ex.DUPLICATE_TOL),'omissions')
    return caldata,testdata,cuts,names,cols,dict(**v,slots=slots,source_row=pick,
                                                cal=caldata[1],test=testdata[1])


def validated(d,names,stamp,readout):
    draws,summary,cats=s.rs.read_draws(tag(d),d,names,stamp,[source(d)])
    parent=prior.prior(d)
    parent_config=load(run_dir(parent)/'accepted.json')['config']
    before,_,products=s.rs.read_draws(parent,d,parent_config['arms'],parent_config['stamp'],[prior.rep.source('complete',d)])
    require(all(np.array_equal(draws[k][:,:24],before[k][:,:24])for k in METRICS)
        and cats==products and np.array_equal(readout['products'],np.stack([summary[k]for k in RAW],axis=1))
        and np.allclose(np.stack([draws[k][0]for k in METRICS],axis=1),
              readout['quality'][:,[0,1,2,7,8,9]],rtol=0,atol=TOL),'paired observations')
    return draws,cats


def run(d,workers,verify,smoke):
    install()
    design,stamp=open_design()
    cal,test,cuts,names,cols,v=reconstruct(d)
    if smoke:
        print('verified readout',d,stamp,flush=True)
        return
    deps=[run_dir(k).name for k in (PARENT,cd.TAG,prior.prior(d))]
    folder=run_dir(source(d)) if verify else allocate(source(d),deps,stamp=stamp,dataset=d)
    origin=load(folder/'config.json')
    require(origin['parents']==deps and origin['scope']==dict(stamp=stamp,dataset=d),'registered run')
    proof=p.compress(folder/'readout.npz',v,verify)
    tables={}
    fp.save('scores/'+d,cols,verify,tables)
    rec=dict(design=design,stamp=stamp,run=folder.name,dataset=d,cal=keyset(cal[0]),test=keyset(test[0]),
        columns=list(names),config=hashfile(folder/'config.json'),archive=proof,thresholds=cuts.digest,
        products=sorted(cuts.cuts),tables=tables)
    s.rs.fixed(folder/'accepted.json',rec,verify)
    prior.registered(tag(d),d,names,cal,test,cuts,stamp,[source(d)],workers,verify)
    draws,_=validated(d,names,stamp,v)
    require(version()==design,'immutable replay')
    print('accepted',d,verify,len(names),stamp,flush=True)


if __name__=='__main__':
    arg=ArgumentParser()
    arg.add_argument('dataset',choices=DS)
    arg.add_argument('--workers',type=int,default=6)
    modes=arg.add_mutually_exclusive_group()
    modes.add_argument('--verify',action='store_true')
    modes.add_argument('--smoke',action='store_true')
    a=arg.parse_args()
    run(a.dataset,a.workers,a.verify,a.smoke)
