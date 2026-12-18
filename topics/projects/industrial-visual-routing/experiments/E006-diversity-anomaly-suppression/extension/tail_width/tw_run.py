"""P50 signed tiles. Use the authenticated P47 bootstrap map and scanner layout."""
from argparse import ArgumentParser
import fcntl
import os
import sys
from types import SimpleNamespace

import tw_grid as u
import tw_probe as witness
import du_run as prior
from tw_grid import (DS,FIELDS,HERE,LINES,LOCK,OUT,R,RISK,ROOT,SPLITS,TAG,WIDTH,
                     bind,checked_csv,digest,hashfile,load,p,require,run_dir,s)

FILES=tuple(dict.fromkeys(('PLAN.md','SCAN.md','tw_grid.py','tw_probe.py','tw_run.py','test_tw.py',
    '../dual_scale/du_grid.py','../dual_scale/du_run.py','../dual_scale/du_probe.py',
    *(k for k in prior.FILES if k.startswith('../')))))


def source_tags():
    return tuple(dict.fromkeys((u.weighted.TAG,u.surface.TAG,u.g.TAG,u.g.cd.TAG,
           u.rd.hc.name(u.h.hf.SIGNALS[0]),*(name for d in DS for name in u.h.hf.w.inputs(d)),
           *(u.study.tag(*k)for k in SPLITS))))


def definition():
    archived=u.verify_archive()
    return dict(authorization=u.AUTH,archived=archived,code={k:hashfile(HERE/k)for k in FILES},
       parents={k:hashfile(run_dir(k)/'accepted.json')for k in source_tags()},
       kernel=hashfile(u.h.sk._library_path(hashfile(u.h.sk.SOURCE))),normal=u.study.check(),
       historical_stamps={'P34':u.surface.check(),'P39':u.weighted.check()},
       actions=u.labels(),endpoints=list(u.ENDPOINTS),risks={k:list(v)for k,v in u.DESIGN.items()},
       masks=u.mask_labels(),control=list(u.REF),tables=list(FIELDS),counts=list(u.h.co.DESCRIPTION),
       rank=list(u.h.co.RANKS),historical_lines=[list(pair)for pair in u.HISTORY_LINES],
       prior=u.PRIOR,states=u.TOTAL,precision='FP64 actual risk states and product ranks')


def check():
    record=load(LOCK)
    require(record['stamp']==digest(record['spec'])==digest(definition()),'P50 sealed identity')
    return record['stamp']


def seal(verify):
    spec=definition()
    require(spec==definition(),'stable P50 sources')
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
for k in ('inputs_receipt','open_grid','start_proof','tile_task','run'):
    globals()[k]=_scope[k]=bind(getattr(prior,k),_scope)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('action',choices=('seal','run','check'))
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 1<=args.workers<=40,'P50 CPU only')
    u.verify_archive()
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'scan.lock').open('a')as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action=='check':print(check())
        elif args.action=='seal':seal(args.verify)
        else:run(args.workers,args.verify)
