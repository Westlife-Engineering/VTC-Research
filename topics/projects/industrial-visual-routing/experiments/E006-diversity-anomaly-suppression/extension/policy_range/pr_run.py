"""P56 signed tiles, with the same registered risk data as P47."""
from argparse import ArgumentParser
import fcntl
import os
from types import SimpleNamespace

import pr_grid as u
import pr_probe as witness
import du_run as prior
from pr_grid import (DS,FIELDS,HERE,LINES,LOCK,OUT,R,RISK,ROOT,SPLITS,TAG,WIDTH,
                     bind,checked_csv,digest,hashfile,load,p,require,run_dir,s)
FILES=tuple(dict.fromkeys(('PLAN.md','SCAN.md','pr_grid.py','pr_probe.py','pr_run.py','test_pr.py',
    '../prefix_boundary/kb_grid.py','../prefix_boundary/kb_run.py','../prefix_boundary/kb_probe.py',
    '../normal_switch/ns_grid.py','../normal_switch/ns_run.py','../normal_switch/ns_probe.py',
    '../coverage_choice/cc_features.py','../coverage_choice/cc_run.py','../coverage_choice/cc_grid.py','../coverage_choice/cc_probe.py','../low_crossing/lc_grid.py',
    '../dual_scale/du_grid.py','../dual_scale/du_run.py','../dual_scale/du_probe.py',
    *(k for k in prior.FILES if k.startswith('../')))))


def source_tags():
    return tuple(dict.fromkeys((u.kb.TAG,u.cc.TAG,u.ns.TAG,u.ns.early.TAG,u.base.TAG,*prior.source_tags())))


def definition():
    archived=u.verify_archive()
    return dict(authorization=u.AUTH,archived=archived,code={k:hashfile(HERE/k)for k in FILES},
       parents={k:hashfile(run_dir(k)/'accepted.json')for k in source_tags()},
       kernel=hashfile(u.h.sk._library_path(hashfile(u.h.sk.SOURCE))),
       historical_stamps={'P47':prior.check(),'P52':u.prior_high.check(),'P53':u.prior_low.check(),'P54':u.prior_prefix.check(),
       'P52_dispatch':hashfile(u.cc.ROOT/'dispatch.json'),'visual':hashfile(u.cc.visual.OUT/'features.npz')},
       actions=u.labels(),endpoints=list(u.ENDPOINTS),risks=list(RISK),masks=u.mask_labels(),
       thresholds=u.STATE_COUNT,control=list(u.REF),tables=list(FIELDS),
       counts=list(u.h.co.DESCRIPTION),rank=list(u.h.co.RANKS),
       historical_lines=[list(pair)for pair in u.HISTORY_LINES],
       states=u.TOTAL,precision='same gates for both phases, single FP64 endpoint')


def check():
    record=load(LOCK)
    require(record['stamp']==digest(record['spec'])==digest(definition()),'P56 sealed identity')
    return record['stamp']


def seal(verify):
    spec=definition()
    u.prepare(u.histories())
    require(spec==definition(),'stable P56 sources')
    s.rs.fixed(LOCK,dict(stamp=digest(spec),spec=spec),verify)
    print('sealed',check(),flush=True)


def order():
    return list(range(len(RISK)))


_scope=dict(vars(prior),__name__=__name__,__file__=__file__,u=u,witness=witness,HERE=HERE,
            LOCK=LOCK,OUT=OUT,ROOT=ROOT,TAG=TAG,WIDTH=WIDTH,RISK=RISK,LINES=LINES,check=check,
            definition=definition,source_tags=source_tags,order=order,FILES=FILES)
archive=dict(prior._archive,__name__=__name__,RISK=RISK,WIDTH=WIDTH,LINES=LINES)
for k in ('tasks','name','inspect','read'):
    globals()[k]=archive[k]=_scope[k]=bind(getattr(prior,k),archive)
for k in ('open_grid','start_proof','tile_task','run'):
    globals()[k]=_scope[k]=bind(getattr(prior,k),_scope)
inputs_receipt=_scope['inputs_receipt']=bind(prior.inputs_receipt,dict(_scope,u=SimpleNamespace(
    **dict(vars(u),LOWER=(*u.LOWER,u.base.LOWER[1]),BACKGROUNDS=u.base.BACKGROUNDS))))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('action',choices=('seal','run','check'))
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==''and 1<=args.workers<=16,'P56 CPU only')
    u.verify_archive()
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'scan.lock').open('a')as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action=='check':print(check())
        elif args.action=='seal':seal(args.verify)
        else:run(args.workers,args.verify)
