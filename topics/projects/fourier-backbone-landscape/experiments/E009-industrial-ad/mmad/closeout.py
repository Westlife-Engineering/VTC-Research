"""Summarize actual worker receipts, freeze evidence hashes and emit the repository run record."""
import csv
from collections import Counter
import json
from pathlib import Path
import subprocess

from run import CFG, CHUNK, GROUPS, dump, lines, lock, sha

HERE=Path(__file__).resolve().parent
WORKTREE=Path(subprocess.check_output(['git','rev-parse','--show-toplevel'],text=True).strip())
CFG_DATA=json.loads(CFG.read_bytes())
ROOT=Path(CFG_DATA['root'])
OUT=HERE.parent/('results/mmad7' if 'combined_counts' in CFG_DATA else 'results/mmad')
URI='gpu41:'+str(ROOT)


def read(path):
    return json.loads((ROOT/path).read_bytes())


def write(name,records):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def resource_rows():
    num_questions = sum(CFG_DATA['counts'].values())
    num_images = read('accepted.json')['images']
    workers=[]
    by_group={k:[] for k in GROUPS}
    for p in sorted(ROOT.glob('*/*.receipt.json')):
        r=read(p)
        command=read(p.parent/(r['tag']+'.command.json'))
        assert r['gpu']==command['device'][0]
        if p.parent.name=='blocks':
            by_group[r['group']].extend(r['blocks'])
        workers.append(dict(phase=p.parent.name,worker=r['tag'],model_group=r['group'],uuid=r['gpu'],
                            images=r['images'],requests=r['count'],start_unix=r['begin'],end_unix=r['end'],
                            process_s=r['end']-r['begin'],compute_window_s=r['end']-r['ready'],
                            peak_allocated_bytes=r['allocated'],peak_reserved_bytes=r['reserved'],
                            receipt=str(p.relative_to(ROOT))))
    full=[r for r in workers if r['phase']=='blocks']
    for g,ids in by_group.items():
        assert sorted(ids)==list(range(0,num_images,CHUNK))
        assert sum(r['requests'] for r in full if r['model_group']==g)==num_questions*(3 if g=='fourier' else 8)
    assert sum(r['requests'] for r in full)==num_questions*11
    write('workers.csv',workers)
    span=max(r['end_unix'] for r in full)-min(r['start_unix'] for r in full)
    return dict(workers=len(full),devices=len(set(r['uuid'] for r in full)),
                full_window_seconds=span,full_requests_per_second=num_questions*11/span,
                full_gpu_h=sum(r['process_s'] for r in full)/3600,
                host_worker_gpu_h=sum(r['process_s'] for r in workers)/3600,
                peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in full),
                peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in full))


def inventory():
    entries=[]
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or p.relative_to(ROOT).parts[0] in ('mpl','build','registration.json'):
            continue
        entries.append(dict(path=p.relative_to(ROOT).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)))
    write('evidence.csv',entries)
    return entries


def publish():
    cfg=CFG_DATA
    assert 'combined_counts' not in cfg, 'Use record7.py for the extended run'
    assert lock(cfg)==read('validated.json')['locks']==read('accepted.json')['locks']
    assert sha(CFG)==sha(ROOT/CFG)
    assert read('accepted.json')['total']==196493 and read('validated.json')['total']==176
    rows=lines(ROOT/'manifest.jsonl')
    references=Counter(r['reference_id'] for r in rows)
    use=resource_rows()
    raw=inventory()
    with (OUT/'task_results.csv').open() as f:
        scores=list(csv.DictReader(f))
    with (OUT/'paired_comparison.csv').open() as f:
        pairs=list(csv.DictReader(f))
    assert all(int(r['valid_resamples'])==2000 for r in scores+pairs)
    assert len(scores)==440 and len(pairs)==640
    receipt=read('independent-audit.json')
    assert receipt['regenerated_responses']==196493 and receipt['max_abs_error_pp']<1e-10
    metrics=[dict(task=r['task'],arm=r['arm'],split='MMAD',name='source_macro_accuracy',
                  unit='percent',value=float(r['estimate']),source='results/mmad/task_results.csv')
             for r in scores if r['parser']=='fixed' and r['source']=='ALL']
    keys={'source.sha256','data-lock.json','manifest.jsonl','validated.json','accepted.json',
          'selector/asset-check.json','selector/smoke-gpu7.json','independent-audit.json','resolved.json'}
    evidence=[dict(uri=URI+'/'+e['path'],retention='key',state='available',
                   sha256=e['sha256'],size_bytes=e['size_bytes']) for e in raw if e['path'] in keys]
    assert len(evidence)==len(keys)
    record=dict(experiment_id='E009',run_id=ROOT.name,kind='evaluation',status='passed',parent_run_ids=[],
                artifact_uri=URI,git_commit=cfg['base'],config_hash=sha(CFG),working_tree_hash=sha(ROOT/'source.sha256'),
                snapshot_uri=URI+'/source',model_revision=cfg['revisions'],dataset_revision=cfg['dataset_revision'],
                evaluator_revision=dict(MMAD=cfg['evaluator'],e001=cfg['e001'],stats_sha256=sha('stats.py')),
                command=['python data.py --run '+str(ROOT), 'python run.py resolve --root '+str(ROOT),
                         'bash evaluate.sh check','bash evaluate.sh smoke --suffix smoke-all --devices 0 1 --fourier 1',
                         'bash evaluate.sh validate smoke-all smoke-all','python estimate.py',
                         'bash evaluate.sh run --devices 0 1 2 3 4 5 6 7 --fourier 3','bash evaluate.sh score','python formats.py'],
                attempts=[dict(stage='initial Fourier preflight',status='passed',log='smoke-f1.log'),
                          dict(stage='combined CPU test discovery',status='failed',log='cpu-final.log',
                               cause='Legacy module import priority. No effect on accepted predictions.'),
                          dict(stage='corrected CPU test discovery',status='passed',log='cpu-recheck.log'),
                          dict(stage='official 3B selector parity',status='passed',log='selector/smoke-gpu7.json'),
                          dict(stage='all configurations',status='passed',log='validation.log'),
                          dict(stage='full evaluation',status='passed',log='evaluate.log')],
                hardware='gpu41, RTX 3090 24 GiB, BF16 SDPA B1 TF32 off',
                environment=dict(inference='pip-freeze.txt',analysis='analysis-freeze.txt',
                                 s2prune='de3e6d497bc03e286c29fd79a3e443d76864a140 + S2Prune.diff'),
                split='MMAD, all original questions in three tasks',samples='manifest.jsonl',
                gpu_hours=use['host_worker_gpu_h'],resources=use,
                evidence=evidence,inventory_sha256=sha(OUT/'evidence.csv'),
                evidence_bytes=sum(r['size_bytes'] for r in raw),
                acceptance=dict(images=len(rows),references=len(references),reused_references=sum(n>1 for n in references.values()),
                                max_reuse=max(references.values()),questions_per_arm=17863,
                                tasks=cfg['counts'],smoke_requests=176,arms=11,paired_order=True,
                                requests=196493,valid_bootstrap_draws=2000,**receipt),
                source_records=[(OUT/p).relative_to(WORKTREE).as_posix() for p in
                                ('main_results.csv','task_results.csv','paired_comparison.csv','workers.csv','evidence.csv')],
                metrics=metrics)
    print(json.dumps(use,indent=2),len(raw),record['evidence_bytes'])
    dump(ROOT/'registration.json',record)


if __name__=='__main__':
    publish()
