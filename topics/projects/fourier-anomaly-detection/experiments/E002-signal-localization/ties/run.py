"""Sensitivity on sealed D and H integer responses, with fresh CPU processes only."""
from __future__ import annotations

import os

from redistribution import secondary
from redistribution.recheck import BASELINE, REPO, published, rows, flag
from signalops.provenance import ARMS, ROOT, HERE, checked, digest, read, sha
from . import peak

STUDIES = ('redistribution','harmonics')
PUBLIC = [HERE/'results'/k for k in STUDIES]
STAGE = ROOT/'stages/ties'
P = '20261226T063244Z-gpu39-a762e02d4e2441e7be846ec3750d4b73'


def sources():
    seen = set()
    for name,loc in zip(STUDIES,PUBLIC,strict=True):
        item = read(loc/'evidence.json')
        run = ROOT.parent/item['run']
        stage = run/'stages'/name
        lock = read(checked(stage/'lock.json',item['receipts']['lock.json']))
        assert digest(lock['protocol'])==lock['hash']==item['protocol']
        own = sorted(set(lock['protocol']['methods'])-seen)
        assert len(own)==(32 if name==STUDIES[0] else 18)
        seen.update(own)
        yield run,stage,own


def protocol():
    assert os.uname().nodename=='gpu39' and '-gpu39-' in ROOT.name and not ROOT.is_symlink()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not (ROOT/'stages/P3').exists()
    assert (ROOT/'meta/git-head').read_text().strip()==BASELINE
    files = set()
    parents = {}
    methods = []
    for name,(run,stage,own) in zip(STUDIES,sources(),strict=True):
        loc,item = published(name)
        assert run.resolve().parent==ROOT.resolve().parent and run!=ROOT and not (run/'stages/P3').exists()
        rec = HERE/'results/runs'/(run.name+'.json')
        old = read(rec)
        assert old['run_id']==item['run']==run.name and old['config_hash']==item['protocol']
        assert old['git_commit']==BASELINE and old['status']=='passed' and not old['acceptance']['p3_used']
        checked(loc/'evidence.json',old['acceptance']['evidence_sha256'])
        for path in ('quality-accepted.json','scored/score.json'):
            checked(stage/path,item['receipts'][path])
        lock = read(stage/'lock.json')['protocol']
        assert lock['run']==run.name and not lock['confirm'] and lock['study']==name
        checked(ROOT/'meta/pip.freeze',lock['env'])
        checked(run/'meta/prepared.json',lock['prepared'])
        if name==STUDIES[0]:
            assert run.name==P
            assert item['responses']['queries']==118528
            assert sum(int(r['changed']) for r in rows(loc/'readout-moves.csv') if r['rule']=='alternate')==66715
            checked(stage/'readout-score/receipt.json',item['readout']['receipt'])
            prior = lock
        else:
            assert item['parent_id']==P and old['parent_run_ids']==[P]
            assert lock['prepared']==prior['prepared'] and lock['parent_protocol']==parents['redistribution']['protocol']
            assert item['replay']['identical_maps']==24*4*926 and item['replay']['query_indices']==4*926
            assert item['replay']['identical_calibration']==24*4*234 and item['replay']['ap_max']<=1e-12
        parents[name] = dict(run=run.name,protocol=item['protocol'],evidence=sha(loc/'evidence.json'),registered=sha(rec))
        files.update(HERE/k for k in read(loc/'sources.json'))
        methods.extend(own)
    parent = ROOT.parent/P
    parents['aggregation'] = peak.evidence(P)
    inputs = read(parent/'meta/inputs.json')
    assert digest(inputs)==read(parent/'meta/prepared.json')['inputs']
    for name,fp in inputs['code'].items():
        files.add(checked(HERE.parent/'E001-resolution-sensitivity/fad'/name,fp))
    files.update(HERE/k for k in ('redistribution/secondary.py','redistribution/resources.py',
        'redistribution/archive.py','redistribution/recheck.py','redistribution/space.py',
        *peak.REUSED))
    files.update(p for p in (HERE/'ties').rglob('*') if p.suffix in ('.py','.md'))
    assert len(set(methods))==len(methods)==50
    return dict(study='ties',run=ROOT.name,kind='score-only',parents=parents,methods=methods,
        prior_inputs=prior['prepared'],arms=ARMS,area=10,hot=.01,resamples=2000,seed=42,
        code={f.relative_to(REPO).as_posix():sha(f) for f in sorted(files)},environment=prior['env'],
        contrasts=comparisons(),peak=peak.PAIRS,split='P2b dev',confirm=False,selection=False)


def comparisons():
    """Freeze the original opponents including the prior controls and the observed best."""
    selected = {}
    for path in PUBLIC:
        focus = {(r['arm'],r['method']):r['control'] for r in rows(path/'decision.csv')}
        pairs = rows(path/'contrasts.csv')
        for r in pairs:
            a,m,c = (r[k] for k in ('arm','method','control'))
            if (a,m) in focus and (flag(r['focal']) or c==focus[a,m]):
                selected[a,m,c] = 'specified' if flag(r['focal']) else 'best'
        assert all((a,m,c) in selected for (a,m),c in focus.items())
    assert sum(v=='specified' for v in selected.values())==4*(23+27)
    for r in rows(PUBLIC[1]/'tables/prior_comparisons.csv.gz'):
        k = r['arm'],r['method'],r['control']
        assert k not in selected
        selected[k] = 'prior'
    assert sum(v=='prior' for v in selected.values())==64
    for a in ARMS:
        for c in ('Q01','Q19'):
            selected[a,'Q11',c] = 'diagnostic'
    return [(*k,v) for k,v in sorted(selected.items())]


def calculate(stage,out,workers):
    if stage=='blind':
        from .blind import build
        return build(list(sources()),out,workers),workers
    if stage=='scored':
        from .score import score
        return score(list(sources()),STAGE/'blind',out,workers),workers
    from .analysis import analyze
    return analyze(STAGE/'scored',out,comparisons()),1


def describe():
    obj = read(STAGE/'lock.json')['protocol']
    return {k:obj[k] for k in ('parents','methods','contrasts','peak')}


def metrics(rows):
    result = [(r['arm']+'/'+r['method'],k,r[k]) for r in rows if r['method'] in
        ('Q11','DPhaseLow','DLapLow','K16xCross','Harmonic','K16Bis','K16NearScale')
        for k in ('expected','miss_expected','gated_expected')]
    assert len(result)==84
    return result


def main():
    secondary.execute('ties',protocol,calculate,describe,[*PUBLIC,peak.PUBLIC],metrics)
