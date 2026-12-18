"""P52 inputs and signed execution on the unchanged P47 tile format."""
from argparse import ArgumentParser
import fcntl
import os

import cc_grid as u
import cc_probe as witness
import du_run as prior
from cc_grid import (DS,FIELDS,HERE,LINES,LOCK,OUT,R,RISK,ROOT,SPLITS,TAG,WIDTH,
                     bind,checked_csv,digest,hashfile,load,p,require,run_dir,s)

FILES=tuple(dict.fromkeys(('PLAN.md','SCAN.md','FEATURES.md','cc_grid.py','cc_features.py',
    'cc_probe.py','cc_run.py','test_cc.py','test_cc_features.py','../dual_scale/du_grid.py',
    '../dual_scale/du_run.py','../dual_scale/du_probe.py',
    *(k for k in prior.FILES if k.startswith('../')))))


def source_tags():
    return tuple(dict.fromkeys((u.base.TAG,*u.visual.RELEASES,*prior.source_tags())))


def definition():
    archived=u.verify_archive()
    return dict(authorization=u.AUTH,archived=archived,code={k:hashfile(HERE/k)for k in FILES},
       parents={k:hashfile(run_dir(k)/'accepted.json')for k in source_tags()},
       kernel=hashfile(u.h.sk._library_path(hashfile(u.h.sk.SOURCE))),
       geometry={k:hashfile(u.visual.OUT/k)for k in ('summary.json','features.npz')},
       historical_stamps={'P47':prior.check()},actions=u.labels(),endpoints=list(u.ENDPOINTS),
       risks=list(RISK),masks=u.mask_labels(),thresholds=list(u.THRESHOLDS),
       control=list(u.REF),tables=list(FIELDS),counts=list(u.h.co.DESCRIPTION),
       rank=list(u.h.co.RANKS),historical_lines=[list(pair)for pair in u.HISTORY_LINES],
       states=u.TOTAL,precision='FP64 answers, 43 fixed thresholds and all-high/all-low')


def check():
    record=load(LOCK)
    require(record['stamp']==digest(record['spec'])==digest(definition()),'P52 sealed identity')
    return record['stamp']


def seal(verify):
    spec=definition()
    u.prepare(u.histories())
    require(spec==definition(),'stable P52 sources')
    s.rs.fixed(LOCK,dict(stamp=digest(spec),spec=spec),verify)
    print('sealed',check(),flush=True)


def order():
    return list(range(len(RISK)))


def inputs_receipt(base,stamp,data,verify):
    rec=core_inputs(base,stamp,data,verify)
    require(rec['endpoints']['rows']==len(u.ENDPOINTS),'P52 complete endpoints')
    return rec


_scope=dict(vars(prior),__name__=__name__,__file__=__file__,u=u,witness=witness,HERE=HERE,
            LOCK=LOCK,OUT=OUT,ROOT=ROOT,TAG=TAG,WIDTH=WIDTH,RISK=RISK,LINES=LINES,check=check,
            definition=definition,source_tags=source_tags,order=order,FILES=FILES,
            inputs_receipt=inputs_receipt)
archive=dict(prior._archive,__name__=__name__,RISK=RISK,WIDTH=WIDTH,LINES=LINES)
for k in ('tasks','name','inspect','read'):
    globals()[k]=archive[k]=_scope[k]=bind(getattr(prior,k),archive)
for k in ('open_grid','start_proof','tile_task','run'):
    globals()[k]=_scope[k]=bind(getattr(prior,k),_scope)
# Include the inactive 5x5 reference in the endpoint receipt even though all B use 3x3.
from types import SimpleNamespace
core_inputs=bind(prior.inputs_receipt,dict(_scope,u=SimpleNamespace(
    **dict(vars(u),BACKGROUNDS=u.base.BACKGROUNDS))))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('action',choices=('seal','run','check'))
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 1<=args.workers<=16,'P52 CPU only')
    u.verify_archive()
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'scan.lock').open('a')as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action=='check':print(check())
        elif args.action=='seal':seal(args.verify)
        else:run(args.workers,args.verify)
