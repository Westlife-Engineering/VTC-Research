"""Score-only lighting study with D, H and T as immutable parents."""
from __future__ import annotations

import os

from redistribution import secondary
from redistribution.recheck import BASELINE,REPO,RESULTS,check,published,rows
from signalops.provenance import HERE,ROOT,ARMS,checked,digest,read,sha

METHODS = {'redistribution':('Q01','Q11','DPhaseLow','DLapLow','K16xCross','K16xRaw','K16Near'),
           'harmonics':('Harmonic','K16Bis','K16NearScale')}
STUDIES = (*METHODS,'ties')
NAMES = METHODS['redistribution']+METHODS['harmonics']
D = '20261226T063244Z-gpu39-a762e02d4e2441e7be846ec3750d4b73'
H = '20261226T082953Z-gpu39-47242328ff3043788be38736ddb84be0'
STAGE = ROOT/'stages/illumination'
# calibration, normal, tiny, other, lighting conditions (including standard)
COUNTS = {'fabric':(43,11,14,1,6),'rice':(35,7,12,3,6),
          'sheet_metal':(19,4,8,7,6),'vial':(41,5,1,14,7)}
A2 = tuple(COUNTS)
STD = 'standard'
LEVELS = (STD,'overexposed','underexposed','shift_1','shift_2','shift_3','shift_4')
INPUTS = {
    'score':'D/H accepted anonymous packets, pred.jsonl scores and methods.score',
    'threshold':'D/H independent normal support scores and thresholds.json',
    'coverage':'D/H greedy 10% grid of top 1% hotspots, scored/images.pkl and scored/regions.pkl',
    'expected':'T scored/images.pkl expected coverage over uniform greedy tie orders'}


def trigger():
    root = RESULTS/'redistribution'
    data = [v for v in rows(root/'tables/class_metrics.csv.gz') if v['arm']=='M' and v['method']=='K16xCross'
            and float(v['area'])==10 and float(v['hot'])==1]
    assert len(data)==7 and sum(int(v['false_open_images']) for v in data)==34
    one, = [r for r in data if r['category']=='fabric']
    assert tuple(int(one[k]) for k in ('false_open_images','tiny_open_images','tiny_images_expected'))==(28,10,84)
    counts = {(r['method'],r['light']):int(float(r['false_open_images'])) for r in rows(root/'tables/light.csv.gz')
              if r['category']=='fabric' and r['arm']=='M' and int(r['normal_images'])==11}
    assert counts['K16xCross',STD]==0
    for k,num in [('shift_2',2),('shift_3',3)]:
        assert counts['K16xCross',k]==counts['K16xRaw',k]==11 and counts['K16Near',k]==num


def parents():
    """A lock is mandatory for the three calculation steps."""
    return read(STAGE/'lock.json')['protocol']['parents']


def protocol():
    assert os.uname().nodename=='gpu39' and '-gpu39-' in ROOT.name and not ROOT.is_symlink()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not (ROOT/'stages/P3').exists()
    assert (ROOT/'meta/git-head').read_text().strip()==BASELINE
    sources,old = {},{}
    for name in STUDIES:
        loc = RESULTS/name
        item = read(loc/'evidence.json')
        parent = ROOT.parent/item['run']
        assert parent.resolve().parent==ROOT.resolve().parent and parent!=ROOT and not (parent/'stages/P3').exists()
        record = RESULTS/'runs'/(parent.name+'.json')
        reg = read(record)
        assert item['run']==reg['run_id'] and item['study']==name and item['development_only']
        assert reg['git_commit']==BASELINE and reg['status']==item['status']=='passed' and not reg['acceptance']['p3_used']
        assert item['protocol']==reg['config_hash'] and item['split']=='P2b dev'
        checked(loc/'evidence.json',reg['acceptance']['evidence_sha256'])
        stage = parent/'stages'/name
        if name in METHODS:
            published(name)
            assert parent.name==(D if name=='redistribution' else H)
            for path in ('lock.json','quality-accepted.json','scored/score.json'):
                checked(stage/path,item['receipts'][path])
            lock = read(stage/'lock.json')
            assert digest(lock['protocol'])==lock['hash']==reg['config_hash']
            assert not lock['protocol']['confirm']
            assert set(METHODS[name])<=set(lock['protocol']['methods'])
            assert lock['protocol']['prepared']==sha(parent/'meta/prepared.json')
            checked(ROOT/'meta/pip.freeze',lock['protocol']['env'])
            if name=='redistribution':
                prepared = lock['protocol']['prepared']
            else:
                assert item['parent_id']==D and lock['protocol']['prepared']==prepared
            for k,h in read(loc/'sources.json').items():
                path = (HERE/k).relative_to(REPO).as_posix()
                assert sources.setdefault(path,h)==h
        else:
            for k,h in item['published'].items():
                checked(loc/k,h)
            for p in METHODS:
                assert item['parents'][p]==old[p]
            for label,h in item['receipts'].items():
                rec = read(checked(stage/label/'receipt.json',h))
                assert rec['protocol']==item['protocol'] and rec['stage']==label and rec['status']=='passed'
            assert item['stages']['scored']['replayed']==784*200
            for k,h in read(loc/'sources.json').items():
                check(REPO,k,h)
                assert sources.setdefault(k,h)==h
        old[name] = dict(run=parent.name,protocol=item['protocol'],evidence=sha(loc/'evidence.json'),registered=sha(record))
    trigger()
    for k in (HERE/'illumination').rglob('*'):
        if k.suffix in ('.py','.md'):
            sources[k.relative_to(REPO).as_posix()] = sha(k)
    return dict(study='illumination',run=ROOT.name,kind='score-only',parents=old,code=sources,
        inputs=INPUTS,methods=METHODS,arms=ARMS,categories=COUNTS,levels=LEVELS,standard=STD,area=10,hot=.01,
        resamples=2000,seed=42,split='P2b dev',confirm=False,selection=False,
        prior_inputs=prepared,environment=sha(ROOT/'meta/pip.freeze'))


def calculate(stage,out,workers):
    if stage=='blind':
        from .replay import blind
        return blind(parents(),out),1
    if stage=='scored':
        from .replay import scored
        return scored(parents(),STAGE/'blind',out),1
    from .analysis import summarize
    return summarize(STAGE/'scored',out),1


def metrics(data):
    return [(r['arm']+'/'+r['method'],k,r[k]) for r in data if r['method'] in ('K16xCross','K16xRaw','K16Near')
            for k in ('normal_open_delta','tiny_open_delta','coverage_delta','gated_delta')]


def describe():
    return dict(parents=parents(),inputs=INPUTS,methods=METHODS,levels=LEVELS,counts=COUNTS)


def main():
    secondary.execute('illumination',protocol,calculate,describe,[RESULTS/k for k in STUDIES],metrics)
