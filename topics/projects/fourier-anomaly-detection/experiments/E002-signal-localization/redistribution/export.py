"""Aggregate-only gpu39 publication. Usage: redistribution/run.sh export STUDY."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import pandas as pd

from additional.export import SMALL, compress, human, verified
from expansion.interpret import read_csv
from signalops.provenance import ROOT, HERE, ARMS, checked, digest, sha, read, write
from . import resources,runner
from .space import guard


def decision(focal,strongest):
    """Require both prespecified ablations and the strongest eligible control."""
    columns = ['arm','method','control','fixed_support','gated_support']
    result = focal[['arm','method','n_controls','fixed_all','gated_all']].merge(
        strongest[columns],on=['arm','method'],validate='one_to_one')
    assert len(result)==len(focal)
    for name in ('fixed','gated'):
        assert all(result[name+'_'+k].dtype==bool for k in ('all','support'))
        result[name+'_passed'] = result[name+'_all'] & result[name+'_support']
    assert not (result.gated_passed & ~result.fixed_passed).any()
    return result


def resources_precheck(out,stage):
    """Create compact tables only from accepted synthetic, CPU and historical checks."""
    hardware = read(ROOT/'meta/hardware.json')
    scratch = ROOT/'audits/hardware'/hardware['attempt']
    assert hardware==read(scratch/'record.json')
    cards = []
    for path in sorted(scratch.glob('gpu*.json')):
        g = int(path.stem.replace('gpu',''))
        result = read(path)
        assert sha(path) in {v['receipt'] for v in hardware['results']}
        assert result['startup']['gpu']==hardware['devices'][str(g)]
        sums = result['windows']['ap']
        cards.append(dict(gpu=g,arch='sm_75',peak_bytes=result['peak'],nearest=result['nearest']['error'],
            fft=result['signal']['fft_error'],dct=result['signal']['dct_error'],haar=result['signal']['haar_error'],
            max_ap_difference=max(abs(a-b) for _,a,b in sums)))
    human(pd.DataFrame(cards),out/'hardware.csv')
    cert = runner.require('backend')
    b = read(checked(cert['report'],cert['report_sha']))
    assert b['status']=='passed' and all(b[k]['passed'] for k in ARMS)
    checked(Path(cert['report']).with_name('details.json'),b['details'])
    report = {k:b[k] for k in ('limits','thresholds','status','time','workers',*ARMS)}
    check = b['fabric_ap']
    report['fabric_ap'] = {k:check[k] for k in ('category','arm','method','gpu','abs_error','atol','status','cpu')}
    report['fabric_ap']['cpu'].pop('gt')
    write(out/'backend.json',report)
    for label,receipt in [('anchor',cert),('all',runner.require('quality'))]:
        file = checked(stage/f'{label}-controls.csv',receipt['history']['table'])
        shutil.copyfile(file,out/file.name)
    return dict(backend=cert['report_sha'],hardware_sha256=sha(ROOT/'meta/hardware.json'),
                historical=runner.require('quality')['history'])


def evidence(study,catalog,out):
    stage = ROOT/'stages'/study
    protocol = runner.verify()
    lock = read(stage/'lock.json')
    assert lock['protocol']['study']==study and not lock['protocol']['confirm']
    accepted = {k:runner.require(k) for k in ('pilot','holdout','probe','quality','timer')}
    q,t = accepted['quality'],accepted['timer']
    for name in ('thresholds','checks'):
        checked(stage/('thresholds.json' if name=='thresholds' else 'quality-checks.json'),q[name])
    src = stage/'scored'
    table = stage/'tables'
    scored = verified(src/'score.json',protocol)
    analysis = verified(table/'metrics.json',protocol)
    assert scored['quality']==analysis['quality']==sha(stage/'quality-accepted.json')
    assert analysis['input']==sha(src/'score.json') and analysis['timer']==sha(stage/'timer-accepted.json')
    assert scored['tiny_regions']==784 and scored['n']==926 and scored['groups']==471
    assert analysis['pairs']==len(catalog.PAIRS)*4 and analysis['focal']==len(catalog.PRIMARY)*4
    assert analysis['bootstrap']['rows']==len(catalog.PAIRS)*4*14
    assert analysis['bootstrap']['max_error']<3e-12
    assert t['records']==104*4*4*len(catalog.METHODS) and t['sampled']==104
    for name,h in t['files'].items():
        checked(stage/name,h)
    for j in read(stage/'timer-plan.json'):
        checked(ROOT/'tasks'/j['task']/'accepted.json',t['tasks'][j['task']])
    simple = {'focal.csv','contrasts.csv','strongest.csv','transitions.csv','ranking_macro.csv'}
    for name in analysis['files']:
        assert name.endswith('.csv')
        if name in simple:
            human(table/name,out/name)
        else:
            compress(table/name,out/'tables')
    for name in ('thresholds','pixel'):
        compress(src/(name+'.csv'),out/'tables')
    for name in ('timing_class','precompute'):
        compress(stage/(name+'.csv'),out/'tables')
    final = decision(read_csv(table/'focal.csv'),read_csv(table/'strongest.csv'))
    human(final,out/'decision.csv')
    script_hashes = dict(lock['protocol']['code'])
    for path in ('redistribution/analysis.py','redistribution/runner.py','redistribution/score.py',
                 'redistribution/verify.py','redistribution/dispatch.py','additional/resample.py'):
        fp = analysis['source']['files'][path]
        assert script_hashes.setdefault(path,fp)==fp
    if study=='redistribution':
        readout = read(stage/'readout-score/receipt.json')
        for path,key in [('redistribution/joint.py','joint'),('redistribution/readout.py','version'),
                         ('redistribution/READOUT.md','plan')]:
            script_hashes[path] = readout[key]
    for path,h in script_hashes.items():
        checked(HERE/path,h)
    write(out/'sources.json',script_hashes)
    human(stage/'timing.csv',out/'timing.csv')
    data = read_csv(table/'macro_metrics.csv')
    main = data.loc[data.area.eq(10)&data.hot.eq(1)&data.db.eq('equal-db')].copy()
    main['family'] = main.method.map({k:'K16' if s['k'] else 'Q' for k,s in catalog.METHODS.items()}).fillna('geometry')
    main['role'] = main.method.map({k:'control' if k in catalog.BASE else 'method' for k in catalog.METHODS}).fillna('geometry')
    assert main.images_available.eq(926).all() and main.tiny_images_scored.eq(388).all()
    assert main.tiny_groups_scored.eq(212).all() and main.tiny_regions_scored.eq(784).all()
    assert len(main)==4*(len(catalog.METHODS)+3) and not main.duplicated(['method','arm']).any()
    main['order'] = main.arm.map(dict(zip(ARMS,range(4))))
    human(main.sort_values(['order','family','role','method'])[SMALL],out/'main.csv')
    aux = {}
    if study=='redistribution':
        aux.update(resources_precheck(out,stage))
        for name,h in accepted['holdout']['files'].items():
            checked(stage/'holdout'/name,h)
        z = stage/'readout-score'
        readout = verified(z/'receipt.json',protocol)
        blind = verified(stage/'readout-blind/receipt.json',protocol)
        assert readout['blind']==sha(stage/'readout-blind/receipt.json')
        assert readout['quality']==blind['quality']==scored['quality']
        assert readout['scored']==analysis['input']
        assert blind['rows']==q['counts']['queries'] and readout['regions']==q['counts']['ranked_regions']
        for name in ('effects','moves','total'):
            human(z/(name+'.csv'),out/('readout-'+name+'.csv'))
        compress(z/'classes.csv',out/'readout')
        aux['readout'] = {k:readout[k] for k in ('pairs','regions','max_replay_error','plan','joint','version')}
        aux['readout']['receipt']=sha(z/'receipt.json')
    else:
        assert study=='harmonics'
        prior = analysis['prior']
        assert prior['pairs']==64 and prior['rows']==320 and prior['max_error']<3e-12
        aux.update(replay=q['replay'],parent_id=lock['protocol']['parent_id'],heldout=q['heldout'],prior=prior)
    host = resources.recorded(stage,out)
    release = read(ROOT/'meta/released.json')
    assert release['current_own_workers']==release['remaining_scratch']==0
    receipts = {p.relative_to(stage).as_posix():sha(p) for p in
                [stage/'lock.json',*stage.glob('*-accepted.json'),table/'metrics.json',src/'score.json']}
    published = {p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    return dict(study=study,run=ROOT.name,protocol=protocol,plan=lock['protocol']['parent_plan'],
                status='passed',split='P2b dev',development_only=True,model=None,host='gpu39',
                responses=q['counts'],timing={k:v for k,v in t.items() if k in
                ('records','arms','shards','sampled','exact_calls','exclusivity_checks')},
                methods=len(catalog.METHODS),controls=len(catalog.BASE),diagnostic_pairs=analysis['pairs'],
                primary_panels=analysis['focal'],bootstrap=analysis['bootstrap'],hardware=host,**aux,
                receipts=receipts,published=published,released=sha(ROOT/'meta/released.json'))


def main():
    guard()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',choices=['redistribution','harmonics'])
    args = parser.parse_args()
    if args.study=='harmonics':
        from harmonics import catalog, run
        context = run.configured()
    else:
        from . import catalog
        context = nullcontext()
    target = HERE/'results'/args.study
    with context,TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp)/args.study
        out.mkdir()
        record = evidence(args.study,catalog,out)
        write(out/'evidence.json',record)
        if target.exists():
            assert record==read(target/'evidence.json')
            for name,h in record['published'].items():
                checked(target/name,h)
            print('verified existing',target)
        else:
            out.rename(target)
            print('published',target,len(record['published']),'aggregate files')


if __name__=='__main__':
    main()
