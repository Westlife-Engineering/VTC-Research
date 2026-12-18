"""P32. Use the same per-axis archive and CPU scheduler as P31 with isolated numerical parameters."""
from argparse import ArgumentParser
from types import FunctionType
import fcntl
import os
import unittest
import arc_data as t
import arc_probe as probe
import rg_run as engine
from arc_data import (ROOT,R,HERE,LOCK,TAG,AUTH,REF,NAMES,SETTINGS,CHUNKS,ACTIONS,DS,OUT,LEVELS,
           PANEL,install,hashfile,digest,load,require,checked_csv,allocate,run_dir,p,s)
from authority import END

PARENTS=engine.PARENTS
SOURCES=('PLAN.md','arc_data.py','arc_probe.py','arc_run.py','test_arc.py',
         *('../risk_crossing/'+k for k in engine.SOURCES[1:6]),*engine.SOURCES[6:])
CTX=None


def design():
    return dict(authorization=AUTH,files={f:hashfile(HERE/f)for f in SOURCES},
        parents={k:hashfile(run_dir(k)/'accepted.json')for k in PARENTS},
        alignment=hashfile(probe.BASE/'accepted.json'),witnesses=probe.PROFILE,
        axes=list(DS),reference=list(REF),phases=[list(x)for x in t.SPLITS],
        parameters=[list(x)for x in SETTINGS],directions=digest(t.labels()),batch=[list(x)for x in CHUNKS],
        panel=list(PANEL),counts=list(t.co.DESCRIPTION),ranks=list(t.co.RANKS),levels=list(LEVELS),
        quantiles=t.GRID,probes=[list(x)for x in t.WITNESS])


def check():
    rec=load(LOCK)
    require(rec['stamp']==digest(rec['design'])and design()==rec['design'],'P32 signed sources')
    return rec['stamp']


def seal():
    require(not LOCK.exists()and not(R/'control'/(TAG+'-id')).exists(),'unused study')
    doc=design()
    data,_=t.support()
    probe.smoke(data)
    for i,(a,b)in [(0,CHUNKS[0]),(len(NAMES)-1,CHUNKS[-1])]:
        view,axis,spec=t.project(data,i)
        f,stats=t.block(view,a,b,True)
        reduced,_=engine.compact.points(f,axis,view[0][2],b-a)
        engine.compact.recover(reduced,a,b,axis)
        print('round trip',i,a,b,spec['threshold'],stats['raw'],stats['spare_iso_omit'],flush=True)
    require(doc==design(),'same sources')
    s.rs.fixed(LOCK,dict(design=doc,stamp=digest(doc)),False)
    print('sealed',check(),flush=True)


def order():
    # Cross all previous witnesses and the medium quantiles early, then finish the entire grid.
    prefix=[j for j,spec in enumerate(t.GRID)if spec['rule']=='prior'or spec['q']in (.25,.5,.75)]
    return list(dict.fromkeys([*(i*len(t.RISK)+j for i in prefix for j in range(len(t.RISK))),*range(len(NAMES))]))


def task(i):
    return _one(i)


# Each fork inherits a frozen, private dictionary. No writes to P31 module state.
_api={**vars(engine),**globals()}
_one=FunctionType(engine.task.__code__,_api,'_one')
run=FunctionType(engine.run.__code__,_api,'run')


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('action',choices=('seal','check','run'))
    cli.add_argument('--workers',type=int,default=18)
    cli.add_argument('--verify',action='store_true')
    arg=cli.parse_args()
    install()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 1<=arg.workers<=32 and
        sorted(order())==list(range(len(NAMES))),'execution')
    require(unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromName('test_arc')).wasSuccessful(),'tests')
    ROOT.mkdir(exist_ok=True,parents=True)
    if arg.action=='check':
        print(check())
    else:
        with (ROOT/'run.lock').open('a')as fd:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if arg.action=='seal':
                seal()
            else:
                run(arg.workers,arg.verify)
