"""CPU-only secondary analysis of the first gpu39 Run. Each mode is a fresh process."""
from __future__ import annotations

import os

from redistribution import secondary
from redistribution.recheck import BASELINE, REPO
from signalops.provenance import HERE, ROOT, checked, digest, read, sha
from .grids import METHODS,PAIRS,RULES,FOCAL

STAGE = ROOT/'stages/aggregation'
PARENT = ROOT.parent/'20261226T063244Z-gpu39-a762e02d4e2441e7be846ec3750d4b73'
D = PARENT/'stages/redistribution'
PREVIOUS = HERE/'results/redistribution'
PROTOCOL = '14fdfc111d440542b1668ca20b8db08f46706b2b085daa2c0df0fb8337d446c6'


def protocol():
    assert ROOT.resolve().parent==PARENT.resolve().parent and ROOT!=PARENT and not ROOT.is_symlink()
    assert os.uname().nodename=='gpu39' and '-gpu39-' in ROOT.name and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert not (ROOT/'stages/P3').exists() and not (PARENT/'stages/P3').exists()
    rec = read(HERE/'results/runs'/(PARENT.name+'.json'))
    d = read(checked(PREVIOUS/'evidence.json',rec['acceptance']['evidence_sha256']))
    assert d['run']==rec['run_id']==PARENT.name and d['study']=='redistribution'
    assert rec['config_hash']==d['protocol']==PROTOCOL and d['status']=='passed' and d['development_only']
    qa = read(checked(D/'quality-accepted.json',d['receipts']['quality-accepted.json']))
    score = read(checked(D/'scored/score.json',d['receipts']['scored/score.json']))
    extra = read(checked(D/'readout-score/receipt.json',d['readout']['receipt']))
    blind = read(checked(D/'readout-blind/receipt.json',extra['blind']))
    assert qa['protocol']==score['protocol']==extra['protocol']==blind['protocol']==PROTOCOL
    assert score['quality']==blind['quality']==extra['quality']==sha(D/'quality-accepted.json')
    assert extra['scored']==sha(D/'scored/score.json')
    old = read(checked(D/'lock.json',d['receipts']['lock.json']))
    assert old['hash']==digest(old['protocol'])==PROTOCOL and old['protocol']['run']==PARENT.name
    prepared = read(checked(PARENT/'meta/prepared.json',old['protocol']['prepared']))
    inputs = read(PARENT/'meta/inputs.json')
    assert digest(inputs)==prepared['inputs']
    checked(ROOT/'meta/pip.freeze',old['protocol']['env'])
    assert (ROOT/'meta/git-head').read_text().strip()==BASELINE
    evidence = {k:sha(checked(PREVIOUS/k,d['published'][k])) for k in (
        'readout-total.csv','readout-effects.csv','readout-moves.csv','readout/classes.csv.gz','sources.json')}
    source = read(PREVIOUS/'sources.json')
    files = {HERE/key for key in source}
    files.update(HERE/k for k in ('redistribution/secondary.py','redistribution/space.py','redistribution/archive.py','additional/export.py',
                                   'redistribution/resources.py','redistribution/recheck.py'))
    files.update(p for p in (HERE/'aggregation').rglob('*') if p.suffix in ('.py','.md'))
    for key,fp in source.items():
        checked(HERE/key,fp)
    for key,fp in inputs['code'].items():
        files.add(checked(HERE.parent/'E001-resolution-sensitivity/fad'/key,fp))
    return dict(study='aggregation',run=ROOT.name,kind='score-only',parent=PARENT.name,parent_protocol=PROTOCOL,
        parent_evidence=sha(PREVIOUS/'evidence.json'),prior=evidence,inputs=old['protocol']['prepared'],
        code={f.relative_to(REPO).as_posix():sha(f) for f in sorted(files)},environment=old['protocol']['env'],
        methods=METHODS,primary='Q11',focal=FOCAL,arms='LMHN',rules=RULES,pairs=PAIRS,area=10,hot=.01,
        resamples=2000,seed=42,split='P2b dev',confirm=False,selection=False)


def calculate(stage,out,workers):
    if stage=='blind':
        from .grids import blind
        return blind(PARENT,D,out,workers),workers
    if stage=='scored':
        from .score import score
        return score(PARENT,D,STAGE/'blind',out),1
    from .analysis import analyze
    return analyze(D,STAGE/'scored',out,workers),workers


def describe():
    return dict(parent=PARENT.name,parent_protocol=PROTOCOL,parent_evidence=sha(PREVIOUS/'evidence.json'),
                methods=METHODS,rules=RULES,contrasts=PAIRS)


def metrics(rows):
    result = [('/'.join((r['arm'],'Q11',r['rule'])),k,r[k]) for r in rows if r['method']=='Q11'
              and r['rule'] in ('Raw_G','Raw_J','Peak_J','Axes_J') for k in ('coverage','miss','gated_coverage')]
    assert len(result)==48
    return result


def main():
    secondary.execute('aggregation',protocol,calculate,describe,[PREVIOUS],metrics)
