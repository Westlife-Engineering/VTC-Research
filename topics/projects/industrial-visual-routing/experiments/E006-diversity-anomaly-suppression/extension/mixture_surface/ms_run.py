"""P44. Exhaustive P34 scan on signed P39 axes and extension-aware resource checks."""
from argparse import ArgumentParser
import fcntl
import os
import time
from types import FunctionType,SimpleNamespace

import ms_grid as h
import ms_probe as witness
from ms_grid import (LOCK,ROOT,R,OUT,HERE,TAG,RISK,CP,BATCH,LINES,DS,FIELDS,require,hashfile,run_dir,
                     load,digest,p,s,checked_csv,allocate)
from authority import END

UPSTREAM=h.mixture.TAG
FILES=('PLAN.md','ms_grid.py','ms_probe.py','ms_run.py','../tail_mixture/tm_data.py','../tail_mixture/tm_run.py',
       *('../threshold_surface/'+k for k in h.original.FILES))


def design():
    return dict(authorization=h.AUTH,files={k:hashfile(HERE/k)for k in FILES},
       parent=hashfile(run_dir(UPSTREAM)/'accepted.json'),pilot=h.mixture.check(),origin=h.original.check(),
       references=list(h.REF),directions=h.labels(),risks=list(RISK),concentration=CP,
       fields=list(FIELDS),counts=list(h.co.DESCRIPTION),rank=list(h.co.RANKS),batch=BATCH,
       anchors=list(h.mixture.LEVELS),expected=10757088000)


def check():
    v=load(LOCK)
    require(v['design']==design()and v['stamp']==digest(v['design']),'P44 sealed identity')
    return v['stamp']


def predecessor():
    return h.mixture.check(),h.history()


surface=SimpleNamespace(**{key:getattr(h,key)for key in ('labels','inputs','axis_arrays','Library','reduce_state')},
                        g=SimpleNamespace(REAL=h.mixture.LEVELS),pre=SimpleNamespace(check=predecessor))
_env=dict(vars(h.original),__name__=__name__,HERE=HERE,LOCK=LOCK,ROOT=ROOT,TAG=TAG,OUT=OUT,
          UPSTREAM=UPSTREAM,RISK=RISK,check=check,witness=witness,h=surface)
for _key in ('tasks','name','traversal','run_piece','run','open_grid','read'):
    _fn=getattr(h.original,_key)
    _env[_key]=FunctionType(_fn.__code__,_env,_key,_fn.__defaults__)
    if _key!='run':
        globals()[_key]=_env[_key]


def run(workers,verify=False):
    start=time.time()
    if start>=END:
        base=run_dir(TAG)
        receipt=load(base/'inputs.json')
        require(receipt['stamp']==check() and load(base/'config.json')['created']<END and
                any(x.stat().st_mtime<END for x in base.glob('surface/*/accepted.json')),
                'P44 requires actual in-window execution')
    require(1<=workers<=32,'P44 workers')
    # No new surface is admitted after the start cutoff. The same signed jobs may finish.
    _env['END']=float('inf')
    _env['run'](workers,verify)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('task',choices=('seal','run','check'))
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    h.install()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and 1<=args.workers<=32,'CPU only')
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'surface.lock').open('a')as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.task=='seal':
            spec=design()
            s.rs.fixed(LOCK,dict(design=spec,stamp=digest(spec)),args.verify)
            print('sealed',check())
        elif args.task=='check':
            print(check())
        else:
            run(args.workers,args.verify)
