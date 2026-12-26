"""Project lightweight additions only from accepted records. Keep all per-image data on gpu41."""
from __future__ import annotations
import argparse
import gzip
from pathlib import Path
import tempfile

import pandas as pd

from signalops.provenance import ROOT,HERE,ARMS,PLAN_SHA,sha,digest,checked,read,write
from signalops.publish import FORBIDDEN,output as compact_frame
from expansion.interpret import read_csv

GPU = ('extension','frequency','mechanism','sifting','dispersion','binding')
CPU = ('postmap','regrid')
STUDIES = (*GPU,*CPU,'late-cross')
DEST = HERE/'results'
TABLES = ('macro_metrics','class_metrics','paired','false_open_groups','weak','strata','light','light-ranking')
SMALL = ['arm','method','ref','family','role','coverage','miss','first','region_miss','weighted','ap',
         'actual','gated_coverage','gated_actual','false_open','tiny_open','saved_windows','iauroc',
         'tiny_images_scored','tiny_groups_scored','tiny_regions_scored','tiny_regions_covered_50_draws',
         'tiny_complete_miss_draws','normal_images_calibrated','false_open_images','images_available','empty_images']


def methods(study):
    if study=='extension':
        from expansion.catalog import OPS,OUTPUTS,permission
        role = {m:('auxiliary' if m!=op else 'method' if OPS[op]['controls'] else 'control') for m,op in OUTPUTS.items()}
        families = {m:{0:'Q',1:'R',4:'K4',16:'K16'}[permission(op)] for m,op in OUTPUTS.items()}
    elif study in ('mechanism','frequency','sifting','dispersion','binding'):
        if study=='frequency':
            from explore.catalog import METHODS,BASE
        elif study=='sifting':
            from sifting.catalog import METHODS,BASE
        elif study=='dispersion':
            from dispersion.catalog import METHODS,BASE
        elif study=='binding':
            from binding.catalog import METHODS,BASE
        else:
            from mechanism.catalog import METHODS,BASE
        role = {m:('control' if m in BASE else 'method') for m in METHODS}
        if study=='binding':
            # A cyclic shift is one of the prescribed mismatches, never a selectable method.
            shifts = {f'K{k}perm{r}{i:02d}' for k in (4,16) for r in ('F','T','Rand') for i in range(1,k)}
            assert len(shifts)==54 and shifts=={m for m in role if 'perm' in m}
            role.update(dict.fromkeys(shifts,'auxiliary'))
        families = {m:('Q' if not spec['k'] else f"K{spec['k']}") for m,spec in METHODS.items()}
    elif study=='regrid':
        from regrid.operators import SPECS
        role = {m:'method' if m=='DctJoin' else 'control' for m in SPECS}
        families = dict.fromkeys(SPECS,'regrid')
    else:
        assert study=='postmap'
        from postmap.operators import SPECS
        role = {m:('method' if m in ('Connect','Line','Demean') else 'control') for m in SPECS}
        families = {m:'postmap' for m in SPECS}
    return role,families


def compress(path,out):
    if path.stat().st_size<=2:
        return
    header = path.open(encoding='utf8').readline().strip().split(',')
    assert not set(header)&FORBIDDEN,(path,set(header)&FORBIDDEN)
    target = out/(path.name+'.gz')
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('wb') as f,gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as zipped:
        zipped.write(path.read_bytes())
    assert gzip.decompress(target.read_bytes())==path.read_bytes()


def human(data,out):
    df = data if isinstance(data,pd.DataFrame) else read_csv(data)
    assert not set(df.columns)&FORBIDDEN, (out,set(df.columns)&FORBIDDEN)
    df.to_csv(out,index=False,float_format='%.13g')
    assert list(read_csv(out).columns)==list(df.columns)


def verified(path,config):
    r = read(path)
    for name,value in r['files'].items():
        checked(path.parent/name,value)
    if config is not None:
        assert r['protocol']==config
    return r


def development(study,target):
    base = ROOT/'stages'/study
    lock = read(base/'lock.json')
    h = lock['hash']
    assert h==digest(lock['protocol']) and lock['protocol']['plan']==PLAN_SHA
    role,families = methods(study)
    score = base/'scored'
    table = base/'tables'
    output = base/'interpretation' if study=='extension' else table
    q = read(base/'quality-accepted.json')
    assert q['status']=='passed' and q['protocol']==h and q['plan']==sha(base/'quality-plan.json')
    assert q['thresholds']==sha(base/'thresholds.json')
    scored = verified(score/'score.json',h)
    stats = verified(table/'metrics.json',h)
    assert stats['input']==sha(score/'score.json')
    checks = [base/'lock.json',base/'quality-accepted.json',score/'score.json',table/'metrics.json']
    if study in GPU and study!='extension':
        harmonized = base/'strata-verified.json'
        st = read(harmonized)
        assert st['study']==study and st['score']==sha(score/'score.json')
        assert st['roster']==sha(score/'roster.csv') and st['frames']==179 and st['groups']==40
        assert st['map']==dict(normal='normal',tiny='tiny',other_anomaly='other')
        assert st['source']==scored['source']['files']['additional/fullscore.py']
        checks.append(harmonized)
    if study=='extension':
        extra = verified(output/'receipt.json',h)
        assert extra['tables']==sha(table/'metrics.json')
        checks.append(output/'receipt.json')
    for name in TABLES:
        compress(table/(name+'.csv'),target/'tables')
    for name in ('pixel','thresholds'):
        compress(score/(name+'.csv'),target/'tables')
    data = read_csv(table/'macro_metrics.csv')
    main = data[data.area.eq(10)&data.hot.eq(1)&data.db.eq('equal-db')].copy()
    main['family'] = main.method.map(families).fillna('geometry')
    main['role'] = main.method.map(role).fillna('geometry')
    assert set(main.method)==set(role)|{'uniform','random','gt'}
    assert len(main)==(len(role)+3)*4
    assert not main.duplicated(['arm','method']).any()
    assert main.images_available.eq(scored['n']).all() and main.tiny_images_scored.eq(scored['tiny']).all()
    main['order'] = main.arm.map(dict(zip(ARMS,range(4))))
    human(main.sort_values(['order','family','role','method'])[SMALL],target/'main.csv')
    for name in ('focal','contrasts'):
        human(output/(name+'.csv'),target/(name+'.csv'))
    timing = None
    if study in GPU:
        p = read(base/'pilot-accepted.json')
        t = read(base/'timer-accepted.json')
        checks += [base/'pilot-accepted.json',base/'timer-accepted.json']
        for r,k in [(p,'pilot'),(t,'timer')]:
            assert r['status']=='passed' and r['protocol']==h
            assert r['plan']==sha(base/(k+'-plan.json'))
        for name,value in t['files'].items():
            checked(base/name,value)
        for name in ('timing_class','precompute'):
            compress(base/(name+'.csv'),target/'tables')
        human(base/'timing.csv',target/'timing.csv')
        timing = {k:t[k] for k in ('sampled','records','shards','arms','exact_calls','exclusivity_checks')}
    if study=='extension':
        from expansion.diagnostics import COMPACT
        human(output/'responses.csv',target/'responses.csv')
        for f in COMPACT:
            if f=='diag_modes.csv':
                grouped = read_csv(table/f)
                keys = ['db','category','arm','op','role','kind','method']
                assert not grouped.duplicated(keys).any()
                assert (grouped.frames>=grouped.groups).all() and grouped.groups.min()>=1
                assert set(grouped.columns)&FORBIDDEN=={'score'}
                compact_frame(grouped.rename(columns={'score':'mean_score'}),target/'diagnostics'/(f+'.gz'))
            else:
                compress(table/f,target/'diagnostics')
        from expansion.bank_sensitivity import COMPACT as BANK_TABLES,verify as verify_bank
        bank = base/'bank_sensitivity'
        record = verify_bank(bank)
        assert tuple(record['compact'])==BANK_TABLES
        r = record['inputs']
        assert r['run']==ROOT.name and r['protocol']==h
        assert r['scored']==sha(score/'score.json') and r['tables']==sha(table/'metrics.json')
        checked(ROOT/'meta/prepared.json',r['prepared'])
        checks.append(bank/'receipt.json')
        for f in BANK_TABLES:
            compress(bank/f,target/'diagnostics')
    elif study=='frequency':
        from explore.diagnostics import COMPACT
        for f in (*COMPACT,'interactions.csv','fusion_regions.csv'):
            compress(table/f,target/'diagnostics')
        obs = ROOT/'stages/observations'
        receipt = read(obs/'parents.json')
        checks.append(obs/'parents.json')
        for name,value in receipt['outputs'].items():
            compress(checked(obs/name,value),target/'starting-points')
    elif study=='binding':
        from binding.analysis import COMPACT
        for f in COMPACT:
            compress(table/f,target/'diagnostics')
    elif study=='mechanism':
        for name in ('angular_checks','directional_classes','normal_checks'):
            compress(table/(name+'.csv'),target/'diagnostics')
        for name in ('directional','normal_loss','angular_support','joint_support'):
            human(table/(name+'.csv'),target/(name+'.csv'))
    elif study=='sifting':
        for name in ('numerical','capped','remaining_classes','stops'):
            compress(table/(name+'.csv'),target/'diagnostics')
        for name in ('questions','interactions','remaining'):
            human(table/(name+'.csv'),target/(name+'.csv'))
    elif study=='dispersion':
        for name in ('rank_classes','rank_lights','sources'):
            compress(table/(name+'.csv'),target/'diagnostics')
        for name in ('rank_macro','gate_summary'):
            human(table/(name+'.csv'),target/(name+'.csv'))
        # Frozen gates.csv has one spurious reversal from floating point roundoff.
        # Keep the original and use the independently reconciled rational count.
        compress(table/'gates.csv',target/'diagnostics')
        audit_path = sorted((ROOT/'audits/readout-check').glob('*/receipt.json'))[-1]
        audit = read(audit_path)
        assert audit['study']==study and audit['protocol']==h and audit['status']=='passed'
        assert audit['receipts']['stages/dispersion/tables/metrics.json']==sha(table/'metrics.json')
        checked(DEST/'readout-check/evidence.json',audit['export'])
        corrected = checked(audit_path.parent/'gates_corrected.csv',audit['counts']['gates_corrected']['raw_sha256'])
        human(corrected,target/'gates.csv')
        checked(target/'gates.csv',audit['published']['gates_corrected.csv'])
        checks.append(audit_path)
        obs = ROOT/'stages/readout'
        init = checked(obs/'receipt.json',lock['protocol']['initial'])
        checks.append(init)
        for n,fp in read(init)['files'].items():
            compress(checked(obs/n,fp),target/'starting-points')
    else:
        assert study in CPU
        for name in ('grid_cost','grid_rank','windows','windows_class'):
            human(table/(name+'.csv'),target/(name+'.csv'))
        if study=='regrid':
            for name in ('hotspot','hotspot_classes','conditions'):
                human(table/(name+'.csv'),target/(name+'.csv'))
            checks.append(checked(ROOT/'meta/anonymous-rgb.json',lock['protocol']['anonymous_rgb']))
        checks += [base/'imported.json',base/'quality-sealed.json']
    audit = sorted((ROOT/'audits'/study).glob('*/receipt.json'))[-1]
    audit_record = read(audit)
    assert audit_record['status']=='passed' and audit_record['protocol']==h
    assert audit_record['metrics']==sha(table/'metrics.json')
    checked(audit_record['output'],audit_record['sha256'])
    checks.append(audit)
    items = q.get('counts') or read(base/'quality-sealed.json')['counts']
    assert items['window_pairs']==scored['n']*len(role)*4*3
    human(pd.DataFrame([dict(method=m,family=families[m],role=v) for m,v in role.items()]),target/'methods.csv')
    return dict(protocol=h,at=lock['at'],quality_tasks=len(q['tasks']),counts=items,
             methods=len(role),roles={k:list(role.values()).count(k) for k in sorted(set(role.values()))},
             cohort={k:scored[k] for k in ['n','tiny','groups','regions']},
             exact_rows=scored['reproduced']['exact_rows'],exact_ap=stats.get('exact_ap'),
             raw_replay=stats.get('raw'),source_replay=stats.get('precedent'),timing=timing,
             paired_replays=audit_record['endpoints'],
             receipts={str(p.relative_to(ROOT)):sha(p) for p in checks})


def confirmation(target):
    from postmap.late import closure,STAGE,CROSS
    rec = closure()
    cert = STAGE/'verified/receipt.json'
    result = verified(cert,None)
    assert result['status']=='passed' and result['record']==sha(CROSS/'cross.json')
    for p in sorted(CROSS.glob('*.csv')):
        checked(p,rec['files'][p.name])
        compress(p,target/'tables')
    for name in result['files']:
        human(cert.parent/name,target/name)
    anchor = read(STAGE/'imported.json')
    paths = [STAGE/'imported.json',cert,CROSS/'cross.json',STAGE/'accepted.json']
    return dict(protocol=rec['e002_score_protocol'],freeze=anchor['imported']['stages/P2b/freeze.json'],
                e002_base=anchor['base'],e001_parent=rec['parent']['trace'],e001_versions=rec['parent']['versions'],
                counts=result['counts'],receipts={str(p.relative_to(ROOT)):sha(p) for p in paths})


def prepare(study,target):
    target.mkdir()
    checked(HERE/'PLAN.md',PLAN_SHA)
    details = confirmation(target) if study=='late-cross' else development(study,target)
    files = {str(path.relative_to(target)):sha(path) for path in sorted(target.rglob('*'))
             if path.is_file() and path.name.endswith(('.csv','.csv.gz'))}
    evidence = dict(run=ROOT.name,experiment='E002',study=study,root=str(ROOT),plan=PLAN_SHA,
                    environment=sha(ROOT/'meta/pip.freeze'),published=files,**details)
    write(target/'evidence.json',evidence)
    return evidence


def publish(study):
    assert study in STUDIES
    final = DEST/study
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST,prefix='.assemble-') as temp:
        target = Path(temp)/study
        evidence = prepare(study,target)
        files = evidence['published']
        if final.exists():
            paths = {p.relative_to(final).as_posix() for p in final.rglob('*') if p.is_file()}
            assert paths==set(files)|{'evidence.json'}, 'Unrecognized files in destination'
            for name in paths:
                checked(final/name,sha(target/name))
        else:
            target.rename(final)
    print('export',study,len(files),sum((final/name).stat().st_size for name in files),'bytes',evidence['counts'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('study',choices=STUDIES)
    publish(parser.parse_args().study)
