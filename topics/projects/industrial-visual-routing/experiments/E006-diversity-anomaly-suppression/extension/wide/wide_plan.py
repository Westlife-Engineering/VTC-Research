"""The fixed 48-setting development sweep and its immutable job specification."""
import argparse
from pathlib import Path
import sys
import time
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from authority import allocate
from common6 import cohort, digest, hashfile, keyset, load, put, require, run_dir
from contract6 import items_for, worklist
from wide_fleet import DIR, ROOT, SOURCES, fleet, ready
from design import COMBINED
from freeze import check as main_check, install
from stages import immutable

DS='KSDD2'
LOCK=ROOT/'protocol.json'
FILES=('PLAN.md','wide_plan.py','wide_fleet.py','wide_session.py','wide_routes.py','lane6.py',
       'test_wide_routes.py','wide_process.py','wide_accept.py','test_protocol.py','wide_analysis.py',
       '../authority.py','../dev_contrasts.py','../scales/axes.py','../development.py','../adaptive/cache_maps.py',
       '../challengers/challenger_fleet.py','../challengers/confirm.py','../challengers/challenger_plan.py',
       '../../fleet6.py','../../worker6.py','../../features6.py',
       '../../routes.py','../../contract6.py','../dispatch.py','../extra_routes.py','../stages.py')
# Preserve the frozen full-grid forward order.
LEVELS=(
    ('D1',4096),('A1',512),('A1',18432),('lambda',1024),
    ('fixed',8),('fixed',4096),('linear',8),('linear',4096),
    ('D1',2048),('A1',64),('A1',4096),('lambda',.0625),
    ('fixed',2),('fixed',64),('linear',2),('linear',64),
    ('A1',128),('A1',1024),('lambda',128),('lambda',16384),
    ('fixed',.015625),('linear',.015625),('fixed',2**30),('linear',2**30),
    ('A1',256),('A1',2048),('A1',8192),('lambda',.125),
    ('fixed',4),('linear',4),('fixed',512),('linear',512),
    ('lambda',.00390625),('lambda',256),('lambda',512),('lambda',4096),
    ('fixed',16),('linear',16),('fixed',256),('linear',256),
    ('A1',32),('A1',16384),('fixed',.001),('linear',.001),
    ('fixed',32),('linear',32),('fixed',1024),('linear',1024),
)
GRID={f'WD_{f}_{str(k).replace(".","p")}':(f,k) for f,k in LEVELS}
ANCHOR={'D1_neighbors_10':('D1',10),'K_1024':('D1',1024),'A1_neighbors_20':('A1',20),
        'B1':('fixed',.1),'DY':('fixed',1),'B_progress_linear_max_1':('linear',1),
        'V':('lambda',0.),'ST':('lambda',4.),'X_OO_64_ZO':('lambda',64.)}
require(len(GRID)==len(LEVELS)==len(set(LEVELS))==48 and
        set(ANCHOR)<=set(COMBINED) and not set(GRID)&set(COMBINED),'wide endpoints')


def tag(phase):
    require(phase in ('smoke','dev'),'development only')
    return 'wide-'+phase


def empty():
    return all(not list(p.glob('*.json')) for p in (fleet.ACTIVE,fleet.P))


def plan():
    import challenger_plan
    return dict(grid=[[n,f,x] for n,(f,x) in GRID.items()],main=main_check(),
                challenger=challenger_plan.check(),
                anchors=[[a,f,v] for a,(f,v) in ANCHOR.items()],files={f:hashfile(DIR/f) for f in FILES},
                rows={p:keyset(cohort(DS,p)[1]) for p in ('smoke','dev')},
                inputs={p:hashfile(run_dir(p)/'accepted.json') for p in ('dev','extra-dev','banks','challenge-dev')},
                pilot=16,dev=615,replicates=2000,seed=42,estimated_gpu_seconds=estimate())


def seal():
    install()
    obj=plan()
    suite=unittest.defaultTestLoader.loadTestsFromNames(['test_wide_routes','test_protocol'])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    require(not LOCK.exists() and obj==plan() and result.testsRun>=15
            and result.wasSuccessful() and not result.skipped,'unverified protocol')
    put(LOCK,dict(spec=obj,stamp=digest(obj),tests=result.testsRun,sealed=time.time()),pretty=True)
    print('sealed',check(),flush=True)


def check():
    rec=load(LOCK)
    require(rec['stamp']==digest(rec['spec']) and rec['spec']==plan(),'wrong follow-up protocol')
    return rec['stamp']


def estimate():
    # GPU seconds. 16 smoke, two in reverse, 615 rest, allowance for load, queues and exit.
    return 633*(.49+.139*len(GRID))+232


def source():
    require(ready(),'incomplete earlier evaluations')
    return {p:hashfile(run_dir(p)/'accepted.json') for p in SOURCES}


def validate_parents():
    import challenger_plan as parent
    saved=source()
    for p in SOURCES:
        group,phase,d=p.split('-')
        stamp,arms=(parent.check(),parent.SCORED) if group=='challenge' else (main_check(),COMBINED)
        folder=run_dir(p)
        r=load(folder/'accepted.json')
        q=cohort(d,phase)[1]
        cal=load(run_dir(group+'-cal-'+d)/'accepted.json')
        require(r['run']==folder.name and r['dataset']==d and r['phase']==phase=='test'
            and r['experiment']==stamp==cal['experiment'] and tuple(r['arms'])==tuple(cal['arms'])==arms
            and r['order']==keyset(q) and r['images']==r['images_new']==len(q)
            and r['calibration_sha256']==cal['calibration_sha256']
            and r['sealed']>=r['first_job_created']>=cal['sealed']
            and r['index_sha256']==hashfile(folder/'index.json')
            and r['scores_sha256']==hashfile(folder/'scores.npy'),'unverified evaluation '+p)
    require(saved==source(),'changed earlier evaluation')
    return saved


def specification():
    return dict(GRID)


def dependencies(phase):
    return ('dev','extra-dev','banks','challenge-dev',*SOURCES,*((tag('smoke'),) if phase=='dev' else ()))


def gates(phase):
    return {k:hashfile(run_dir(k)/'accepted.json') for k in dependencies(phase)}


def shards(phase):
    groups=worklist(DS,phase,'quality')
    require(len(groups)==1,'expected one product')
    cat,items=next(iter(groups.items()))
    n={'smoke':8,'dev':40}[phase]
    for j in range(n):
        a,b=len(items)*j//n,len(items)*(j+1)//n
        require(0<b-a<=16,'bad chunk')
        yield f'{tag(phase)}-{j:04d}.json',dict(mode='quality',phase=phase,dataset=DS,
                    category=cat,start=a,stop=b,keyset=keyset(items[a:b]))


def tasks(phase,folder,stamp):
    checks=dict(folder=str(folder),config=hashfile(folder/'config.json'),experiment=stamp,
                run=folder.name,protocol=hashfile(LOCK),gates=gates(phase))
    return {key:dict(**v,**checks) for key,v in shards(phase)}


def submit(phase,stamp,parents):
    require(stamp==check(),'frozen study')
    refs=dependencies(phase)
    g=gates(phase)
    require({k:g[k] for k in SOURCES}==parents,'changed earlier evaluation')
    folder=allocate(tag(phase),[run_dir(k).name for k in refs],experiment=stamp,
                    protocol=hashfile(LOCK),inputs=g,phase=phase,
                    arms=list(specification()))
    jobs=tasks(phase,folder,stamp)
    immutable(folder/'jobs.json',jobs)
    for key,job in jobs.items():
        fleet.enqueue(key,job)
    print('submitted',phase,len(jobs),time.time(),flush=True)
    return jobs


def check_job(job,key,stamp):
    phase=job['phase']
    folder=run_dir(tag(phase))
    scope=load(folder/'config.json')['scope']
    require(load(folder/'jobs.json')[key]==job and job['experiment']==stamp
            and job['config']==hashfile(folder/'config.json') and job['gates']==gates(phase)==scope['inputs']
            and job['folder']==str(folder) and job['protocol']==hashfile(LOCK)==scope['protocol']
            and scope['experiment']==stamp and scope['arms']==list(specification()),'bad launch')
    return items_for(job)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('action',choices=('seal','check'))
    if arg.parse_args().action=='seal':
        seal()
    else:
        install()
        print(check())
