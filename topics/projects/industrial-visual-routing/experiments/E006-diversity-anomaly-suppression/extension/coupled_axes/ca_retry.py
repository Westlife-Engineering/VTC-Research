"""P24b acceptance fix: project inclusive alarms onto W before checking the P23b alarm vector."""
from argparse import ArgumentParser
import numpy as np

import ca_compute as ca
from ca_compute import am,s,g,HERE,LOCK,require,run_dir,load,hashfile,digest
from common6 import put

BASE=ca.axis
FIX=LOCK.with_name('alarm-dimension.json')


def selected(signal,parts,index,arrays):
    full=arrays['inclusive']
    require(full.shape==(28,len(index),2,12,3) and am.W==2 and am.sm.METHODS[am.W]=='W',
         'product by method by label contract')
    # P23b receives the W row alone, whereas the archived evidence keeps all 12 methods.
    subset=full[:,:,:,am.W,:]
    require(subset.shape==(28,len(index),2,3) and np.shares_memory(subset,full),'W projection')
    return BASE(signal,parts,index,dict(arrays,inclusive=subset))


def correction():
    root=run_dir(ca.TAG)
    original=load(LOCK)
    require(original['stamp']=='9f86d736fba302096704b3b244581d436ae9c486cb1aee8c6d8f62960b40c9d4','initial stamp')
    return dict(affected='inclusive W alarm comparison only',lock=hashfile(LOCK),
       correction=hashfile(HERE/'ca_retry.py'),run=root.name,config=hashfile(root/'config.json'),
       archived=hashfile(root/'anchors.npz'),header=hashfile(root/'anchors.json'),
       preceding={k:hashfile(root/(k+'.json'))for k in ('P4','MS0740','MS0924')},
       first_attempt=hashfile(LOCK.parent/'compute-01.log'))


def check_fix():
    v=load(FIX)
    require(digest(correction())==digest(v['spec'])==v['stamp'],'acceptance source drift')
    return v['stamp']


def verify_run():
    root=run_dir(ca.TAG)
    rec=load(root/'validation.json')
    require(rec['stamp']==check_fix() and rec['receipt']==hashfile(root/'accepted.json'),'validation receipt')
    return load(root/'accepted.json')


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('action',choices=('seal','run','check'))
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    if args.action=='seal':
        ca.install()
        require(not FIX.exists() and not (run_dir(ca.TAG)/'accepted.json').exists(),'fix already sealed')
        ca.check()
        v=correction()
        s.rs.fixed(FIX,dict(spec=v,stamp=digest(v)),False)
        print(check_fix())
    else:
        fix=check_fix()
        ca.axis=selected
        ca.main(args.action,args.workers,args.verify)
        root=run_dir(ca.TAG)
        if args.action=='run':
            s.rs.fixed(root/'validation.json',dict(stamp=fix,receipt=hashfile(root/'accepted.json')),args.verify)
        print(check_fix(),verify_run()['counts'])
