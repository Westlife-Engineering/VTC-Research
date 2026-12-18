"""Compare every P27 shared arm in its native P26 partition, including near ties."""
from argparse import ArgumentParser
import multiprocessing as mp
import numpy as np
import rp_compute as c
from rp_compute import (rd,core,require,hashfile,load,prev,run_dir,PREVIOUS,DIRECTIONS,
     TAG,ROOT,CHUNKS,hf,s,install,check)


def header(name,stamp):
    root=run_dir(TAG)/'signals'/name
    h=load(root/'accepted.json')
    require(h['stamp']==stamp and h['signal']==name and hashfile(root/'axes.npz')==h['axis']
            and len(h['pieces'])==len(CHUNKS),'P27 signal')
    with np.load(root/'axes.npz',allow_pickle=False)as f:
        z=f['joint']
        axes={d:f[d]for d in rd.DS}
    return root,h,z,axes


def piece(root,h,a,b):
    rec=root/f'{a:04d}.json'
    path=rec.with_suffix('.npz')
    require(h['pieces'][str(a)]==hashfile(rec),'P27 piece identity')
    v=load(rec)
    require(v['name']==h['signal']and v['stamp']==h['stamp']and v['first']==a and
            v['stop']==b and v['axis']==h['axis']and v['archive']==hashfile(path)and
            v['bytes']==path.stat().st_size,'P27 receipt')
    return v,np.load(path,allow_pickle=False)


def overlap(arg):
    name,stamp,prior=arg
    root,h,z,axes=header(name,stamp)
    old=PREVIOUS[name]
    source,history,shared,_,_=prev.signed(old,prior)
    with np.load(source/'axes.npz',allow_pickle=False)as f:
        require(np.array_equal(shared,z)and all(np.array_equal(axes[d],f[d])for d in rd.DS),'axes')
    index=np.array(DIRECTIONS)
    full=[]
    n=0
    copies=[]
    # Decompress each new piece only once. Map every old row to its new local index.
    for a,b in CHUNKS:
        meta,all_data=piece(root,h,a,b)
        with all_data:
            now={k:all_data[k]for k in all_data.files}
        copies.append((a,b,now))
    for cut in sorted(set(index//hf.BATCH*hf.BATCH)):
        take=np.where(index//hf.BATCH==cut//hf.BATCH)[0]
        q,data=prev.verified(source,history,old,int(cut),int(cut)+hf.BATCH)
        with data:
            then={k:data[k]for k in data.files}
        for a,b,now in copies:
            fresh=take[(take>=a)&(take<b)]
            if not len(fresh):
                continue
            n+=core.prior_comparison(now,then,fresh-a,index[fresh]-cut,z,axes)
            full.extend(fresh)
    require(n==h['stats']['raw'] and sorted(full)==list(range(550)),'coverage')
    return dict(signal=name,prior=old,old_receipt=hashfile(source/'accepted.json'),
          receipt=hashfile(root/'accepted.json'),raw=n,states=len(z)*len(full),directions=len(full))


def main(verify,workers):
    install()
    stamp=check()
    prev_stamp=load(c.LOCK)['design']['P26']
    with mp.get_context('fork').Pool(workers)as pool:
        results=[]
        for r in pool.imap(overlap,[(k,stamp,prev_stamp)for k in PREVIOUS]):
            results.append(r)
            print(r['signal'],r['raw'],r['states'],flush=True)
    require(sum(r['raw']for r in results)==242585 and check()==stamp,'overlap incomplete')
    s.rs.fixed(ROOT/'overlap.json',dict(stamp=stamp,source=hashfile(__file__),matches=results),verify)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--workers',type=int,default=4)
    a=ap.parse_args()
    main(a.verify,a.workers)
