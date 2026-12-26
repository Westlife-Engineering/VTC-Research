"""Export aggregate-only tables and plots after acceptance, with a verifiable file list."""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .provenance import ROOT, HERE, ARMS, BASE, sha, checked, read
from .figures import NAMES, CATEGORIES, curves, forest, number

STAGES = ('P2a', 'P2b', 'P3')
CONTROL = ('uniform', 'random', 'gt')
METRICS = ['coverage','miss','ap','false_open','iauroc','first','weighted','region_miss','region_touch',
           'actual','gated_coverage','gated_actual','tiny_open','saved_windows','abnormal_coverage']
COUNTS = ['images_available','tiny_images_scored','tiny_groups_scored','tiny_regions_scored',
          'tiny_regions_covered_50_draws','tiny_complete_miss_draws','tiny_open_images','normal_images_calibrated',
          'false_open_images','empty_images','windows_saved']
COST = ['samples','repeats','p50_ms','p95_ms','peak_bytes']
KEY = ['arm','method']
FORBIDDEN = {'uid','id','path','anonymous','score','group','source_id','mask','x1','y1','x2','y2'}


def output(frame, path):
    assert not FORBIDDEN.intersection(frame.columns)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.suffix == '.gz':
        with path.open('wb') as f, gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as g:
            g.write(frame.to_csv(index=False,float_format='%.13g',lineterminator='\n').encode())
    else:
        frame.to_csv(path,index=False,float_format='%.13g',lineterminator='\n')


def primary(frame):
    return frame[frame.method.isin(BASE)&frame.area.eq(10)&frame.hot.eq(1)&frame.ref.eq('main')].copy()


def ordered(df):
    return df.assign(_sort=df.arm.map({a:i for i,a in enumerate(ARMS)})).sort_values(
        [k for k in ['db','category','method','_sort'] if k in df or k=='_sort']).drop(columns='_sort').reset_index(drop=True)


def compact_copy(path, out):
    if path.stat().st_size<3:
        return
    header = path.open(encoding='utf8').readline().strip().split(',')
    assert not FORBIDDEN.intersection(header), (path,header)
    target = out/(path.name+'.gz')
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('wb') as f, gzip.GzipFile(filename='', fileobj=f, mode='wb', mtime=0) as g:
        g.write(path.read_bytes())
    assert gzip.decompress(target.read_bytes()) == path.read_bytes()


def cross_source(path, accept):
    d = path/'cross'
    rec = read(checked(d/'cross.json',accept['cross']['receipt']))
    if rec['status']=='accepted_parent_pending' and (path/'cross-late/cross.json').exists():
        d = path/'cross-late'
        rec = read(d/'cross.json')
    assert rec['stage']==path.name
    if rec['status']=='passed':
        assert not rec['e002_issues']
        assert not any('conflict' in k or 'duplicate' in k for k in rec['e001_issues'])
        assert rec['score_sha256']==accept['metrics']['score']
        for k,v in rec['score_files'].items():
            checked(path/'scored'/k,v)
        for k,v in rec['files'].items():
            checked(d/k,v)
    else:
        assert rec['status']=='accepted_parent_pending'
    return d, rec


@dataclass
class Study:
    stage: str
    out: Path

    def __post_init__(self):
        p = self.path = ROOT/'stages'/self.stage
        self.target = self.out/self.stage
        self.tables = p/'tables'
        a = self.accept = read(p/'accepted.json')
        assert a['status']=='passed' and a['stage']==self.stage
        assert a['protocol']==read(ROOT/'stages/P0/accepted.json')['protocol']
        self.audit_path = sorted((ROOT/'audits'/self.stage).glob('*.json'))[-1]
        self.audit = read(self.audit_path)
        assert self.audit['acceptance']==sha(p/'accepted.json') and self.audit['status']=='passed'
        self.score=read(checked(p/'scored/score.json',a['metrics']['score']))
        self.extra=read(checked(p/'supplement/verified.json',a['metrics']['supplement']))
        for folder, mapping in [(self.tables,a['metrics']['tables']),(p/'supplement',self.extra['files'])]:
            for name,fp in mapping.items():
                checked(folder/name,fp)
        self.cross_path,self.cross=cross_source(p,a)
        self.macro = self.table('macro_metrics')
        self.classes = self.table('class_metrics')
        self.main = self.table('main_comparisons')
        self.paired = self.table('paired_metrics')
        self.times = self.table('timing')
        self.ranks = self.table('rankings') if self.stage!='P3' else None
        self.primary = primary(self.macro)
        self.base = self.base_table()
        assert len(self.main)==8

    def table(self,name):
        return pd.read_csv(self.tables/(name+'.csv'),float_precision='round_trip')

    def scored(self,name):
        return pd.read_csv(checked(self.path/'scored'/name,self.score['files'][name]),float_precision='round_trip')

    def base_table(self):
        x=self.primary[self.primary.db.eq('equal-db')][KEY+METRICS+COUNTS].copy()
        times=self.times[self.times.category.eq('all')&self.times.method.isin(BASE)]
        x=x.merge(times[KEY+COST],how='left',on=KEY,validate='one_to_one')
        assert x[METRICS+COST].notna().all().all()
        x.insert(2,'family',x.method.str[0])
        x=x.merge(self.main[['arm','family','opponent']],on=['arm','family'],validate='many_to_one')
        references=x[x.method.eq(x.opponent)][['arm','family','coverage']].rename(columns={'coverage':'simple_coverage'})
        x=x.merge(references,on=['arm','family'],validate='many_to_one')
        x['coverage_delta_vs_simple']=x.coverage-x.simple_coverage
        if self.ranks is not None:
            assert len(x)==128
            ext=KEY+['rank','role','role_rank','best_all_method','coverage_gap_to_best_all','status']
            x=x.merge(self.ranks[ext],on=KEY,validate='one_to_one')
            comp=x.set_index(KEY).coverage_delta_vs_simple.sort_index()
            other=self.ranks.set_index(KEY).coverage_delta_vs_simple.sort_index()
            np.testing.assert_allclose(comp,other,atol=1e-13,rtol=0)
        else:
            x['role']=['candidate' if m==self.main[(self.main.arm==a)&(self.main.family==m[0])].candidate.item()
                       else 'opponent' if m==o else 'mechanism-control' for a,m,o in x[['arm','method','opponent']].values]
        front=KEY+['family','role','opponent','coverage','coverage_delta_vs_simple','miss','ap','false_open','p50_ms','p95_ms']
        return ordered(x[front+[k for k in x if k not in front]])

    def cross_tables(self):
        if self.cross['status']!='passed':
            return
        for p in sorted(self.cross_path.glob('*.csv')):
            assert p.name in self.cross['files']
            compact_copy(p,self.target/'E001')
        frame=pd.read_csv(self.cross_path/'complementarity.csv')
        cols=['planned_images','jointly_successful_images','localized_images','localized_groups','regions',
              'regions_signal_only','regions_model_only','regions_both','regions_neither','regions_with_model_peak',
              'same_defect_as_peak','signal_fully_missed_images','model_fully_missed_images']
        frame=frame[frame.kind.eq('tiny') & frame.comparison.eq('fixed_model_M')]
        result=frame.groupby(KEY)[cols].sum(min_count=1).reset_index()
        ok = result.localized_images.gt(0)
        assert (result.loc[ok,['regions_'+k for k in ('signal_only','model_only','both','neither')]].sum(axis=1)==result.loc[ok,'regions']).all()
        # No model grid implies unknown complementary outcomes, even if the query was planned.
        result.loc[~ok,cols[4:]]=np.nan
        output(ordered(result),self.target/'E001'/'tiny-counts.csv')

    def export(self):
        out=self.target
        output(self.base,out/'base.csv')
        output(self.main,out/'comparisons.csv')
        output(self.table('normal_group_false_opens'),out/'new-false-opens.csv')
        # Preserve complete integer counts, ties and full precision in the compressed archives.
        for name in sorted(self.accept['metrics']['tables']):
            if name in {'rankings.csv','weak_class_sensitivity.csv','alternate_reference_comparisons.csv'}:
                if (self.tables/name).stat().st_size>100:
                    (out/name).write_bytes((self.tables/name).read_bytes())
            elif name.endswith('.csv'):
                compact_copy(self.tables/name,out/'tables')
        for name in sorted(self.extra['files']):
            compact_copy(self.path/'supplement'/name,out/'diagnostics')
        ctrl=self.macro[self.macro.method.isin(CONTROL)&self.macro.db.eq('equal-db')&self.macro.arm.eq('M')]
        output(ctrl[['method','area','coverage','miss','first','weighted','region_miss','actual','tiny_images_scored','tiny_groups_scored',
                     'tiny_regions_scored','tiny_regions_covered_50_draws','tiny_region_draws_scored']],out/'geometry.csv')
        # Only class-level timing summaries leave the execution directory.
        cost=self.scored('reference-cost.csv').drop(columns=['task','platform','uuid'])
        raw=self.scored('timing.csv')
        keys=['db','category',*KEY,'ref','gpu']
        more=raw.groupby(keys,as_index=False)[['resident_bytes','incremental_bytes','reserved']].max()
        joined=cost.merge(more,on=keys,validate='one_to_one').merge(
            self.times.drop(columns='platform'),on=[k for k in keys if k!='gpu'],validate='one_to_one')
        assert len(joined)==len(cost)
        output(ordered(joined),out/'tables'/'costs.csv.gz')
        output(self.scored('thresholds.csv').drop(columns='uid_list'),out/'tables'/'calibration.csv.gz')
        by_class=primary(self.classes)[['db','category',*KEY,*METRICS,*COUNTS]]
        by_class=by_class.merge(joined[['category',*KEY,*COST]],on=['category',*KEY],validate='one_to_one')
        output(ordered(by_class),out/'by-class.csv')
        pair=self.paired
        panel=pair[pair.relation.isin(['mechanism','registration']) & pair.metric.eq('coverage')].copy()
        few=panel.change_groups.lt(5)|panel.status.str.startswith('degenerate')
        panel.loc[few,['candidate_mean','opponent_mean','delta','ci_low','ci_high']]=np.nan
        output(panel[['arm','method','opponent_method','candidate_mean','opponent_mean','delta',
                      'image_increased','image_decreased','group_increased','group_decreased',
                      'ci_low','ci_high','bootstrap_valid','status']],out/'mechanisms.csv')
        self.cross_tables()
        if self.stage=='P2b':
            limit=10*math.ceil(self.base.coverage.max()*10)
            for family in 'QR':
                curves(self.base,family,out/f'curves-{family}.svg',limit)
        return {'stage':self.stage,'acceptance':sha(self.path/'accepted.json'),
                'score':self.accept['metrics']['score'],'quality':self.accept['quality'],
                'supplement':self.accept['metrics']['supplement'],'audit':sha(self.audit_path),
                'audit_uri':str(self.audit_path),'checks':self.audit['checks'],
                'timing_repeats':self.accept['metrics']['timing_repeats'],
                'extra_process_checks':self.accept['timing']['extra_process_checks'],
                'cross':sha(self.cross_path/'cross.json'),'cross_uri':str(self.cross_path/'cross.json'),
                'cross_status':self.cross['status'],'tables':self.accept['metrics']['tables']}


def development(studies, out):
    lines=['# 开发集的四档定位结果','',
           '每格依次为微小区域覆盖率（%）和减去同档最强简单对手后的差值（百分点）。同档各类使用同一个对手。P2a 只描述，不用于选优。P2b 按两库等权锁定确认比较。','',
           '每张图强制选两块不重叠方窗，总面积上限为原图的 10%。区域有至少一半像素入窗算覆盖。先按图、场景或工件聚合，再按类、库等权。','']
    for study in reversed(studies):
        if study.stage=='P3':
            continue
        st=study.stage
        n=study.accept['metrics']
        lines.extend([f'## {st} · {n["queries"]} 张图，{n["tiny_images"]} 张微小图，{n["tiny_groups"]} 个微小组','',
                      f'[覆盖、漏窗、AP、正常误开与 P50/P95]({st}/base.csv) · [各类分母与指标]({st}/by-class.csv) · '
                      f'[几何参照]({st}/geometry.csv) · [机制配对]({st}/mechanisms.csv)',''])
        for family in 'QR':
            methods=[m for m in BASE if m[0]==family]
            data=study.base[study.base.family==family].set_index(['method','arm'])
            control=[data.loc[(methods[0],a),'opponent'] for a in ARMS]
            title='Q 单图' if family=='Q' else 'R 单张正常参考'
            lines.extend([f'### {st} {title}','','| 方法 | '+' | '.join(f'{a} · 对 {m}' for a,m in zip(ARMS,control))+' |',
                          '|---|---:|---:|---:|---:|'])
            for m in methods:
                values=[]
                for a in ARMS:
                    r=data.loc[(m,a)]
                    cell=f'{number(r.coverage)} ({number(r.coverage_delta_vs_simple,True)})'
                    if st=='P2b' and r.role=='frequency' and r.role_rank==1:
                        cell='**'+cell+'**'
                    values.append(cell)
                lines.append(f'| {m} {NAMES[m]} | '+' | '.join(values)+' |')
            lines.append('')
            if st=='P2b':
                lines.extend(['粗体为按预定频域候选集合锁定的方法。完整排名还包含未进入该集合的其他方法。','',
                              f'![{title} 各方法覆盖曲线](P2b/curves-{family}.svg)',''])
    (out/'DEVELOPMENT.md').write_text('\n'.join(lines),encoding='utf8')


def startup_costs(studies, destination):
    """Count a timer process once, even when P2b inherits P2a or reuses a PID."""
    costs = {}
    sessions = set()
    for study in studies:
        for task, fingerprint in study.accept['timing']['jobs'].items():
            folder = ROOT/'tasks'/task
            job = read(checked(folder/'accepted.json', fingerprint))
            raw = folder/job['attempt']/'timer-worker.json'
            data = read(checked(raw, job['files'][raw.name]))
            session, g = job['session'], job['gpu']
            meta = read(ROOT/'logs'/session/'start.json')
            assert meta['kind'] == job['kind'] == 'timer'
            assert data['ok'] and data['pid'] == job['pids'][0]
            assert data['gpu'] == job['uuid'] == meta['devices'][str(g)]
            assert 1 <= g <= 7 and data['startup_ms'] > 0
            rec = dict(stage=meta['stage'], run_type='timer', gpu=g, session=session,
                       backend_ms=data['startup_ms'], backend_synced_ms=None, process_synced_ms=None)
            key = (session, g)
            assert costs.setdefault(key, rec) == rec
            sessions.add((session, data['pid']))
    assert len(sessions) == len(costs)
    probes = {}
    for start in sorted((ROOT/'logs').glob('20*/start.json')):
        meta = read(start)
        if meta['kind'] != 'startup':
            continue
        folder = start.parent
        if read(folder/'finish.json')['status'] != 'passed':
            continue
        checked(ROOT/'stages/P3/accepted.json', meta['p3'])
        checked(folder/'plan.json', meta['plan'])
        for g in range(1, 8):
            f = folder/f'gpu{g}.json'
            record = read(f)
            data = record['cold']
            assert record['gpu'] == g and record['uuid'] == data['gpu'] == meta['devices'][str(g)]
            assert 0 < data['backend_ms'] <= data['backend_synced_ms'] <= data['process_synced_ms']
            probes[str(f)] = sha(f)
            costs[folder.name, g] = dict(stage='P3', run_type='standalone', gpu=g, session=folder.name,
                                       **{k: data[k] for k in ('backend_ms', 'backend_synced_ms', 'process_synced_ms')})
    output(pd.DataFrame([costs[k] for k in sorted(costs)]), destination/'startup.csv')
    return probes


def publish(destination, through):
    destination.mkdir(parents=True,exist_ok=True)
    studies=[Study(s,destination) for s in STAGES[:STAGES.index(through)+1]]
    records=[study.export() for study in studies]
    development(studies,destination)
    from .appendix import cross_detail
    cross_detail(studies)
    if through=='P3':
        from .dispatch import verify_lock
        from .dashboard import render
        from .appendix import split_detail, diagnostics
        for study in studies:
            split_detail(study)
        diagnostics(*studies[1:])
        lock=verify_lock()
        manifest={k:lock[k] for k in ['confirmation_independence','definition','group_overlap','comparisons',
                                       'run_methods','m','bootstrap_seed','bootstrap_draws','confirmation_manifest',
                                       'selection_evidence','reference','primary_area','primary_hot','time','rules']}
        manifest['support']={k:{'db':s['db'],'queries':s['queries'],'query_sha':s['query_sha'],
                               'tiny_groups':s['tiny_groups'],'tiny_images':s['tiny_images'],
                               'timed':len(s['timing_ids']),'calibration':len(s['calibration_ids'])}
                            for k,s in lock['confirmation_support'].items()}
        manifest['full_lock_sha256']=sha(ROOT/'stages/P2b/candidate-lock.json')
        manifest['freeze_receipt']=sha(ROOT/'stages/P2b/freeze.json')
        (destination/'P3/lock-summary.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
        forest(studies[1].main,studies[2].main,destination/'P3/confirmation.svg')
        render(studies,destination/'explore.html')
    configs=read(ROOT/'meta/inputs.json')
    pd.DataFrame([dict(category=c,**configs['shapes'][f"{src['width']}x{src['height']}"][a])
                  for c,src in {**configs['stages']['P2b'],**configs['stages']['P3']}.items()
                  for a in ARMS]).to_csv(destination/'geometry.csv',index=False)
    record=dict(run=ROOT.name,protocol=studies[0].accept['protocol'],inputs=sha(ROOT/'meta/inputs.json'),
                plan=sha(HERE/'PLAN.md'),stages=records)
    if through=='P3':
        record['startup_receipts'] = startup_costs(studies, destination)
        backend = sorted((ROOT/'audits/backend').glob('*/report.json'))
        if backend:
            path = backend[-1]
            check = read(path)
            checked(HERE/'signalops/verify_rgb.py', check['code'])
            rows=[]
            for st, info in check['stages'].items():
                accepted = read(checked(ROOT/'stages'/st/'accepted.json', info['acceptance']))
                raw = read(checked(path.parent/(st+'.json'), info['file_sha256']))
                assert len(raw) == info['n'] == accepted['metrics']['queries']
                for method in ('Q01','Q11'):
                    for field,total in info[method].items():
                        reduce_values = sum if field.startswith('same_') else max
                        assert total == reduce_values(row[method][field] for row in raw.values())
                    rows.append(dict(stage=st, arm='M', method=method, queries=len(raw), **info[method]))
            output(pd.DataFrame(rows), destination/'backend-check.csv')
            record['backend_check'] = dict(receipt=str(path), sha256=sha(path))
    files=[p for p in destination.rglob('*') if p.is_file() and
           (p.relative_to(destination).parts[0] in STAGES or p.name in ['DEVELOPMENT.md','explore.html','geometry.csv','DIAGNOSTICS.md','CROSS-RESULTS.md','startup.csv','backend-check.csv'])]
    record['published_sha256']={str(p.relative_to(destination)):sha(p) for p in sorted(files)}
    (destination/'evidence.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
    print('verified',through,len(files),'summary files',sum(p.stat().st_size for p in files),'bytes')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--through',choices=STAGES,default='P3')
    cli.add_argument('--out',type=Path,default=HERE/'results')
    args=cli.parse_args()
    publish(args.out,args.through)
