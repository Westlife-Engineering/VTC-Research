"""Record a completed E009 round and bind the compact outputs to the private evidence."""
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import time

from inputs import DATASETS, HERE, METHODS, dump, p
from evidence import RESULTS, dispatch_info, read, table

CONFIG = HERE/'resolved.json'
CFG = read(CONFIG)
BASE = Path(CFG['root'])
WORKTREE = HERE.parents[4]
URI = f'gpu41:{BASE}'


def load(name):
    with (RESULTS/name).open() as f:
        return list(csv.DictReader(f))


def resource_summary():
    events = []
    for phase in ('smoke','cal','test'):
        for ds in DATASETS:
            folder = BASE/ds/phase
            times,workers=dispatch_info(folder)
            events.extend((ds,phase,w) for w in workers)
            if phase=='smoke' and (BASE/'preflight-serial').exists():
                events.extend((ds,'serial_smoke',w) for w in dispatch_info(BASE/'preflight-serial'/ds/phase)[1])
    times = [w for _,_,w in events]
    runtime = sum(w['end']-w['start'] for w in times)
    by_gpu=[]
    for gpu in sorted({w['gpu'] for w in times}):
        window=[w for w in times if w['gpu']==gpu]
        by_gpu.append(dict(gpu=gpu,uuid=read(BASE/'VisA/cal/dispatch.json')['gpus'][str(gpu)][0],
            process_s=sum(w['end']-w['start'] for w in window),
            peak_allocated_bytes=max(w['allocated'] or 0 for w in window),
            peak_reserved_bytes=max(w['reserved'] or 0 for w in window),
            missing_peak_windows=sum(w['allocated'] is None for w in window)))
    table('devices.csv',by_gpu)
    rows = load('resource_usage.csv')
    totals=[]
    for method in METHODS+['all']:
        data=[r for r in rows if r['method']==method and r['scope'] in ('dispatch','shared_window')]
        assert len(data)==4
        sums={k:sum(float(r[k] or 0) for r in data) for k in
              ['images','seconds','worker_seconds','diag_s','dino_query_encode_s','shared_s']}
        sums['images']=int(sums['images'])
        sums['images_s']=sums['images']/sums['seconds']
        for field in ('worker_seconds','diag_s','dino_query_encode_s','shared_s'):
            if not any(r[field] for r in data):
                sums[field]=None
        totals.append(dict(method=method,**sums))
    table('resource_totals.csv',totals)
    return dict(process_gpu_hours=runtime/3600,
                elapsed_including_preflight_s=max(w['end'] for w in times)-min(w['start'] for w in times),
                quality_wall_s=read(BASE/'MVTec/test/dispatch.json')['end']-
                    dispatch_info(BASE/'VisA/cal')[0]['start'],
                execution_to_score_s=time.time()-datetime.fromisoformat(CFG['start']).timestamp(),
                peak_gpus=len(by_gpu),basis='worker windows incl both smoke checks, initial four use dispatch window',
                prefix_peak_missing=4)


def near_cutoffs():
    counts = Counter()
    with (BASE/'decisions.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if r['split']!='test':
                continue
            gap=r['score']-r['threshold']
            bucket='ties' if gap==0 else 'just_above' if 0<gap<1e-6 else 'just_below' if -1e-6<gap<0 else 'other'
            counts[r['dataset'],r['method'],bucket]+=1
    table('cutoff_proximity.csv',[dict(dataset=ds,method=m,**{k:counts[ds,m,k] for k in
          ('ties','just_above','just_below','other')}) for ds in DATASETS for m in METHODS])


def inventory():
    entries = []
    for path in sorted(BASE.rglob('*')):
        if not path.is_file() or path.relative_to(BASE).parts[0] in ('mpl','manifest.json','inventory.csv'):
            continue
        entries.append(dict(path=str(path.relative_to(BASE)),size=path.stat().st_size,sha256=p.hashfile(path)))
    table('evidence_inventory.csv',entries)
    return entries


def publish():
    audit = read(BASE/'independent-check.json')
    assert audit['main_rows']==12 and len(load('case_manifest.csv'))==12
    assert all((BASE/'cases'/f'05-cases-{ds}.{ext}').is_file() for ds in DATASETS for ext in ('pdf','png'))
    for file in ('routing.py','run.py','inputs.py','spectral.py','parallel.py','resolved.json','analysis.py'):
        assert p.hashfile(HERE/file)==p.hashfile(BASE/'source'/file)
    near_cutoffs()
    usage=resource_summary()
    entries=inventory()
    hashes = RESULTS/'evidence_inventory.csv'
    compact = [e for e in entries if e['path'] in ('samples.jsonl','joined.jsonl','decisions.jsonl',
               'source.sha256','expanded.json','resolved.json','independent-check.json')]
    metrics=[]
    for r in load('main_results.csv'):
        for name in ('macro_auroc_pct','macro_ap_pct','tiny_recall_pct','recall_pct','fpr_pct',
                     'recall_at_5fpr_pct','tiny_recall_at_5fpr_pct'):
            metrics.append(dict(task=r['dataset'],split='test',arm=r['method'],name=name,
                                unit='percent',value=float(r[name]),source='results/main_results.csv'))
    data = dict(experiment_id='E009',run_id=CFG['run_id'],kind='evaluation',status='passed',
        parent_run_ids=[],artifact_uri=URI,git_commit=CFG['base'],config_hash=p.hashfile(CONFIG),
        working_tree_hash=p.hashfile(BASE/'source.sha256'),snapshot_uri=URI+'/source',
        command=['python run.py --phase check --config resolved.json',
                 'python run.py --phase smoke --config resolved.json',
                 'python preflight.py','python run.py --phase evaluate --config resolved.json',
                 'python -u parallel.py','bash score.sh'],
        attempts=[
            dict(stage='check-1',status='failed',detail='test_routing.py not yet available',log='check-1.log'),
            dict(stage='serial smoke',status='passed',log='smoke-1.log',source='preflight-serial'),
            dict(stage='partitioned smoke',status='passed',log='smoke-2.log',comparison='preflight.json'),
            dict(stage='four GPUs',status='incomplete',detail='user authorized expansion, kept 13817 scores',
                 log='evaluate.log',outputs='initial-four'),
            dict(stage='expanded pool',status='passed',log='expanded.log',placement='*/{cal,test}/shards.json')],
        model_revision=CFG['revisions'],dataset_revision={k:v['revision'] for k,v in CFG['datasets'].items()},
        evaluator_revision='E009 analysis.py + E006 stats_bootstrap6.py at base, SHA256 '+p.hashfile(HERE/'analysis.py'),
        hardware='gpu41 RTX 3090 24 GiB, 4 then up to 8 independent BF16 SDPA workers',
        environment=dict(inference='pip-freeze.txt',expert='expert-freeze.txt',analysis='analysis-freeze.txt',
                         s2prune='de3e6d497bc03e286c29fd79a3e443d76864a140 + S2Prune.diff'),
        split=['bank','cal','test'],samples='resolved.json / datasets, samples.jsonl',
        gpu_hours=usage['process_gpu_hours'],resources=usage,
        evidence=[dict(uri=URI+'/'+e['path'],retention='key',state='available',sha256=e['sha256'],
                       size_bytes=e['size']) for e in compact],
        inventory_sha256=p.hashfile(hashes),evidence_bytes=sum(e['size'] for e in entries),
        acceptance=dict(smoke=4,bank=844,calibration_scores=59040,test_scores=23322,
                        forecasts_missing=0,paired_order=True,diagnostics=13727,**audit),
        source_records=[str((RESULTS/file).relative_to(WORKTREE)) for file in
                        ('main_results.csv','evidence_inventory.csv','devices.csv')],metrics=metrics)
    print(json.dumps(usage))
    dump(BASE/'manifest.json',data)


if __name__=='__main__':
    publish()
