"""Seal all sources that can affect new scores, grouping and uncertainty before smoke."""
import argparse
import re
import sys
import unittest
from pathlib import Path
import shutil
import subprocess
import time

import cross_routes
import routes
from common6 import (DS, HERE, ROOT, R, SNAP, PLAN, cohort, digest, encode, hashfile,
                     keyset, load, put, require, run_dir)
from contract6 import check as original_check
from verification.archived import git, install
from design import DIR, BASE, ADDED, COMBINED, CELLS, PAIRS, RUN, SHARED, matrix


LOCK=RUN/'manifest.json'
SOURCES=('grid.csv','PLAN.md','design.py','freeze.py','cal_support.py','replay.py',
         'extra_routes.py','cross_routes.cpp','cross_routes.py',
         'extra_stats.py','contrasts.py','inference.py','stages.py','dispatch.py','lane6.py','pipeline.py')
PHASES=(('smoke','KSDD2'),('dev','KSDD2'),*((p,d) for p in ('cal','test') for d in DS))


def original(phase,ds):
    return phase if phase in ('dev','smoke') else phase+'-'+ds


def tag(phase,ds):
    return 'extra-'+original(phase,ds)


def file_hashes():
    return {x:hashfile(DIR/x) for x in SOURCES}


def tested_version():
    tests={p.name:hashfile(p) for p in sorted(DIR.glob('test_*.py'))}
    return digest({'sources':file_hashes(),'tests':tests})


def unit_check():
    before=tested_version()
    suite=unittest.defaultTestLoader.discover(str(DIR),pattern='test_*.py')
    result=unittest.TextTestRunner(stream=sys.stdout,verbosity=2).run(suite)
    require(result.wasSuccessful() and not result.skipped and result.testsRun>=18 and
            tested_version()==before,'incomplete tests or changed sources')
    print('PASSED',result.testsRun,before,flush=True)


def freeze(tests):
    parent=install()
    require(git('rev-parse','HEAD').decode().strip()==BASE, 'wrong baseline')
    require((DIR/'grid.csv').read_bytes()==matrix(),'wrong grid')
    report=tests.read_text().strip().splitlines()
    run=re.fullmatch(r'PASSED (\d+) ([0-9a-f]{64})',report[-1])
    require(run and run[2]==tested_version() and int(run[1])>=18 and
            report[-2]=='OK' and sum(line.endswith(' ... ok') for line in report)==int(run[1]),
            'unit tests did not verify this version')
    require(not LOCK.exists(), 'extension already sealed')
    for g in range(8):
        dev=load(RUN/'replay'/str(g)/'binding.json')
        cal=load(RUN/'support'/str(g)/'binding.json')
        require(dev['stamp']==cal['stamp']==parent and
                dev['script']==cal['launcher']==hashfile(DIR/'replay.py') and
                cal['script']==hashfile(DIR/'cal_support.py'),'preparation source mismatch')
    prior={original(p,d):hashfile(run_dir(original(p,d))/'accepted.json') for p,d in PHASES}
    design=dict(archive=BASE,plan=PLAN,parent_stamp=parent,
                execution=hashfile(HERE/'results/execution.json'),prior=prior,
                parent_kernel=hashfile(routes.prepare_kernel()),kernel=hashfile(cross_routes.prepare_kernel()),
                grid=list(ADDED),all=list(COMBINED),verified=list(SHARED),pairs=list(map(list,PAIRS)),
                factorial=[[*k,v] for k,v in CELLS.items()],sources=file_hashes(),
                archived_check=hashfile(HERE/'verification/archived.py'),
                inputs={original(p,d):keyset(cohort(d,p)[1]) for p,d in PHASES},
                cal='per product order ceil(.95n), strict greater',bootstrap=[2000,42],
                readout='unchanged FP32 log_softmax and Python float subtraction',
                cpu_tests=dict(file=str(tests),sha256=hashfile(tests)),
                tests={p.name:hashfile(p) for p in sorted(DIR.glob('test_*.py'))})
    stamp=digest(design)
    src=RUN/'sources'/stamp
    src.mkdir(parents=True)
    for name,h in {**design['sources'],**design['tests']}.items():
        shutil.copyfile(DIR/name,src/name)
        (src/name).chmod(0o400)
        require(hashfile(src/name)==h,'snapshot drift')
    put(LOCK,dict(stamp=stamp,frozen=time.time(),spec=design,path=str(src)),pretty=True)
    return check()


def check():
    receipt=load(LOCK)
    spec=receipt['spec']
    require(digest(spec)==receipt['stamp'] and spec['archive']==BASE and spec['plan']==PLAN,
            'extension protocol')
    require(git('merge-base','--is-ancestor',BASE,'HEAD')==b'' and spec['parent_stamp']==original_check(),
            'different execution archive')
    require(hashfile(HERE/'results/execution.json')==spec['execution'] and
            hashfile(HERE/'verification/archived.py')==spec['archived_check'] and
            hashfile(cross_routes.prepare_kernel())==spec['kernel'] and
            hashfile(routes.prepare_kernel())==spec['parent_kernel'],'binary or entry drift')
    require(spec['sources']==file_hashes() and
            all(hashfile(Path(receipt['path'])/n)==h for n,h in spec['sources'].items()),
            'locked extension files changed')
    require(all(hashfile(run_dir(k)/'accepted.json')==v for k,v in spec['prior'].items())
            and spec['grid']==list(ADDED),'previous release changed')
    return receipt['stamp']


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--freeze',type=Path)
    ap.add_argument('--test',action='store_true')
    args=ap.parse_args()
    if args.test:
        unit_check()
    elif args.freeze:
        print('Frozen',freeze(args.freeze))
    else:
        install()
        print('Checked',check())
