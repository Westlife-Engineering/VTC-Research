"""Freeze the entire normal cutoff function. Evaluate the test step function only afterward."""
import argparse
import time
import numpy as np
from common6 import DS, allocate, hashfile, keyset, load, require, run_dir
from statistics6 import read_calibration
from verification.archived import install
import replay_channel as study
from replay_channel import design as p, normal_response
from policy_run import fixed
from normal_support import stable_array
import thresholds as th


def tag(phase,ds):
    return 'continuum-'+phase+'-'+ds


def parent(path,name,stamp,ds,phase):
    a=load(path/'accepted.json')
    require(a['dataset']==ds and a['stamp']==stamp and a['phase']==phase and a['run']==path.name
            and a['files'][name]==hashfile(path/name),'step function provenance')
    return np.load(path/name,mmap_mode='r',allow_pickle=False)


def curves(q,x,z,cat,choices):
    ix=np.flatnonzero([r['category']==cat for r in q])
    label=np.array([(0 if not q[i]['gold'] else 1 if q[i].get('micro') else 2) for i in ix])
    subset=x[ix,:len(p.ALL)]
    require(len(ix)>0 and np.isfinite(subset).all(),'wrong slice')
    for u in p.SIGNALS:
        feature=z[ix,p.m.PATHS.index(u)]
        for mode in p.MODES:
            ep=p.HOST[choices[mode]]
            events=p.events(feature,len(ep))
            yield (u,mode),events,subset[:,ep],label


def build(phase,ds,stamp,verify):
    start=time.time()
    name=tag(phase,ds)
    inputs=[study.tag(phase,ds)]
    if phase=='test':
        inputs.append(tag('cal',ds))
    parents={k:hashfile(run_dir(k)/'accepted.json') for k in inputs}
    target=run_dir(name) if verify else allocate(name,[run_dir(k).name for k in inputs],
                                    protocol=stamp,phase=phase,dataset=ds,inputs=parents)
    record=load(target/'config.json')
    require(record['scope']==dict(protocol=stamp,phase=phase,dataset=ds,inputs=parents)
            and all(record['created']>=load(run_dir(k)/'accepted.json')['sealed'] for k in inputs),
            'wrong chronology')
    q,x,_=study.data(phase,ds,stamp)
    z=study.prior.maps.fields(phase,ds,study.prior.maps.check())
    files={}
    cats=sorted({t['category'] for t in q})
    if phase=='cal':
        require(all(not s['gold'] for s in q),'abnormal calibration')
        frozen=read_calibration(run_dir(inputs[0])/'cuts.json')
    else:
        caldir=run_dir(inputs[-1])
        require(load(caldir/'accepted.json')['categories']==cats,'product mismatch')
    counts=0
    pooled=0
    for j,cat in enumerate(cats):
        choices=p.endpoints(normal_response(ds,cat))[0]
        for (u,mode),events,scores,labels in curves(q,x,z,cat,choices):
            file=f'{j:02d}-{u}-{mode}.npy'
            if phase=='cal':
                data=th.calibrate(events,scores)
                official=[frozen.cuts[cat][p.SEEN[u,mode,t]] for t in p.T]
                require(np.array_equal(data[th.at(data[:,0],p.T),1],official),'cal discrepancy')
            else:
                calibration=parent(caldir,file,stamp,ds,'cal')
                data=th.test(events,scores,labels,calibration)
            counts+=len(data)
            files[file]=stable_array(target/file,data,verify)
        print(phase,ds,cat,counts,'wall',time.time()-start,flush=True)
    if phase=='test':
        micro=sum(bool(t.get('micro')) for t in q)
        for u in p.SIGNALS:
            for mode in p.MODES:
                key=f'{u}-{mode}.npy'
                tables=[np.load(target/f'{j:02d}-{key}',mmap_mode='r',allow_pickle=False)
                        for j in range(len(cats))]
                grid=th.pool(tables,micro)
                files['all-'+key]=stable_array(target/('all-'+key),grid,verify)
                pooled+=len(grid)
    require(study.check()==stamp and all(hashfile(run_dir(k)/'accepted.json')==v
                                          for k,v in parents.items()),'parent drift')
    fixed(target/'accepted.json',dict(run=target.name,stamp=stamp,dataset=ds,phase=phase,
        parents=parents,keys=keyset(q),categories=cats,files=files,product_states=counts,pooled_states=pooled),
        verify)
    print('signed',target.name,len(files),counts,pooled,'wall',time.time()-start,
          'cpu',time.process_time(),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=('cal','test'))
    ap.add_argument('dataset',choices=DS)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    install()
    build(args.phase,args.dataset,study.check(),args.verify)
